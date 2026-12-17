"""Validate W4A8 MX M128xN64 prefill kernels and multi-CTA Triton route planner."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe
from b12x.moe.fused_moe._impl import _heuristic_moe_decode_config
from b12x.moe.fused_moe._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    validate_moe_decode_config,
)
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import FrozenMapping
from b12x.quantization import mxfp8
from tests.experimental.b12x.conftest import require_b12x


_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _dequant_fp4_e8m0(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize [E, rows, cols // 2] packed E2M1 weights with UE8M0 block-32 scales."""
    lut = _E2M1_LUT.to(packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        packed.shape[0], packed.shape[1], packed.shape[2] * 2
    )
    sf = torch.pow(2.0, scales.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return vals * sf


def _dequant_mxfp8_rows(vals: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    sf = torch.pow(
        2.0, scales.reshape(vals.shape[0], -1).to(torch.float32) - 127.0
    ).repeat_interleave(32, dim=-1)
    return vals.to(torch.float32) * sf


def _fp32_dequant_moe_reference(
    a_vals: torch.Tensor,
    a_scales: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13_layout: str = "w13",
) -> torch.Tensor:
    """FP32 dequantized reference for w4a8_mx SiLU MoE (w13=[gate; up] or w31=[up; gate])."""
    M, K = a_vals.shape
    E, two_n, _ = w13.shape
    N = two_n // 2
    x = _dequant_mxfp8_rows(a_vals, a_scales)
    w13_f32 = _dequant_fp4_e8m0(w13, s13)
    w2_f32 = _dequant_fp4_e8m0(w2, s2)
    out = torch.zeros((M, K), dtype=torch.float32, device=a_vals.device)
    ids_cpu = topk_ids.cpu()
    for e in range(E):
        tok_idx, slot_idx = torch.where(ids_cpu == e)
        if tok_idx.numel() == 0:
            continue
        tok_idx = tok_idx.to(a_vals.device)
        slot_idx = slot_idx.to(a_vals.device)
        xe = x[tok_idx]
        if w13_layout == "w13":
            w_up, w_gate = w13_f32[e, :N], w13_f32[e, N:]
        else:
            w_gate, w_up = w13_f32[e, :N], w13_f32[e, N:]
        gate = xe @ w_gate.t()
        up = xe @ w_up.t()
        act = (F.silu(gate) * up).to(torch.bfloat16).to(torch.float32)
        down = act @ w2_f32[e].t()
        weights = topk_weights[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, down * weights)
    return out.to(torch.bfloat16)


def _quantize_mxfp8(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x_bf16.shape
    device = x_bf16.device
    shapes = mxfp8.dense_rows_storage_shapes(M, K)
    vals = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
    srows = torch.empty(shapes[1], dtype=torch.uint8, device=device)
    smma = torch.empty(shapes[2], dtype=torch.uint8, device=device)
    enc = mxfp8.dense_rows_from_bases(vals, srows, smma)
    q_plan = mxfp8.plan(
        mxfp8.query_from_call(
            x_bf16, enc.values, enc.scale_rows, enc.scale_mma, min_amax=0.0
        )
    )
    q_session = PreparationSession(compile_workers=0, autotune=False)
    q_session.prepare(
        (
            q_plan.request(
                name="quant_mxfp8",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(
                        x_bf16, enc.values, enc.scale_rows, enc.scale_mma
                    )
                ),
            ),
        )
    )
    mxfp8.quantize_dense_rows(x_bf16, vals, srows, smma, plan=q_plan)
    return vals, srows


def _make_csf_planes(
    num_experts: int, rows: int, cols: int, seed: int
) -> tuple[fused_moe.CsfBlockPlanes, torch.Tensor]:
    rng = np.random.default_rng(seed)
    planes = []
    grids = []
    for _ in range(num_experts):
        bases = rng.integers(121, 126, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        logical = bases[:, None] + bits
        positions = np.arange(0, rows * cols, 97, dtype=np.uint32)
        values = rng.integers(119, 127, len(positions), dtype=np.uint32)
        logical.ravel()[positions] = values
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed = torch.from_numpy(
            np.concatenate(
                (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
            )
        )
        exc = torch.from_numpy(positions | (values << 24))
        planes.append(
            export_csf_blocks(
                fixed,
                exc,
                rows=rows,
                columns=cols,
                quantization="mxfp4",
            )
        )
        grids.append(logical)
    return fused_moe.CsfBlockPlanes(tuple(planes)), torch.from_numpy(np.stack(grids))


def _build_experts(
    E: int,
    K: int,
    N: int,
    device: torch.device,
    *,
    csf: bool = False,
    seed: int = 42,
    w13_layout: str = "w13",
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    ones = torch.ones(E, dtype=torch.float32, device=device)
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout=w13_layout),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=N
        ),
    )
    if csf:
        w13_csf, s13_cpu = _make_csf_planes(E, 2 * N, K // 32, seed + 101)
        w2_csf, s2_cpu = _make_csf_planes(E, K, N // 32, seed + 202)
        s13 = s13_cpu.to(device)
        s2 = s2_cpu.to(device)
        experts = fused_moe.prepare_weights(
            plan=wplan,
            weights=fused_moe.Mxfp4CsfWeights(
                w13=w13.clone(),
                w2=w2.clone(),
                w13_scales=w13_csf,
                w2_scales=w2_csf,
                w13_scale_scratch=torch.empty_like(s13),
                w2_scale_scratch=torch.empty_like(s2),
            ),
        )
    else:
        s13 = torch.randint(
            122, 127, (E, 2 * N, K // 32), generator=gen, dtype=torch.uint8
        ).to(device)
        s2 = torch.randint(
            122, 127, (E, K, N // 32), generator=gen, dtype=torch.uint8
        ).to(device)
        experts = fused_moe.prepare_weights(
            plan=wplan,
            weights=fused_moe.PackedWeights(
                w13=w13.clone(),
                w2=w2.clone(),
                w13_block_scales=s13.clone(),
                w2_block_scales=s2.clone(),
                w13_global_scales=ones,
                w2_global_scales=ones.clone(),
            ),
        )
    return experts, w13, s13, w2, s2


def _make_skewed_routes(
    M: int,
    top_k: int,
    E: int,
    *,
    counts: tuple[int, ...] = (0, 1, 17, 32, 33, 64, 65, 128, 129, 400),
    inactive_routes: int = 0,
    dtype: torch.dtype = torch.int32,
    seed: int = 77,
    device: torch.device,
) -> torch.Tensor:
    """Build routes with exact per-expert token counts covering all M128/M64/M32 boundaries."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = M * top_k
    flat: list[int] = []
    for eid, cnt in enumerate(counts):
        if eid < E and len(flat) + cnt <= total - inactive_routes:
            flat.extend([eid] * cnt)
    if inactive_routes > 0:
        flat.extend([-1] * inactive_routes)
    rem = total - len(flat)
    if rem > 0:
        start_e = min(len(counts), max(E - 1, 0))
        flat.extend(torch.randint(start_e, E, (rem,), generator=gen).tolist())
    flat = flat[:total]
    perm = torch.randperm(total, generator=gen)
    return torch.tensor(flat, dtype=dtype)[perm].view(M, top_k).to(device).contiguous()


def _make_uniform_routes(
    M: int, top_k: int, E: int, *, seed: int = 33, device: torch.device
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.rand((M, E), generator=gen, dtype=torch.float32)
    return (
        torch.topk(scores, k=top_k, dim=-1)
        .indices.to(device=device, dtype=torch.int32)
        .contiguous()
    )


def _run_moe(
    experts,
    *,
    x_bf16: torch.Tensor | None = None,
    a_vals: torch.Tensor | None = None,
    a_scales: torch.Tensor | None = None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    tile_m: int,
    route_planner: str,
    csf_inline: bool = False,
    deterministic: bool = True,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    prequant = a_vals is not None
    M = a_vals.shape[0] if prequant else x_bf16.shape[0]
    K = a_vals.shape[1] if prequant else x_bf16.shape[1]
    top_k = topk_ids.shape[1]
    device = topk_ids.device
    out = (
        output
        if output is not None
        else torch.full((M, K), -99.0, dtype=torch.bfloat16, device=device)
    )

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=M,
            top_k=top_k,
            input_format="mxfp8" if prequant else "bf16",
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=deterministic),
        override=MoeDecodeConfig(
            backend="dynamic",
            route_planner=route_planner,
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            csf_inline_scales=csf_inline,
        ),
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    box = {}

    def _prep(state):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        if prequant:
            b = state.bind(
                a=a_vals,
                a_scales=a_scales,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
        else:
            b = state.bind(
                a=x_bf16,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
        box["state"] = state
        box["b"] = b
        return PreparedCall(run=lambda: state.run(b))

    session.prepare(
        (
            plan.request(
                name=f"m{tile_m}_{route_planner}_{int(deterministic)}",
                prepare_call=_prep,
            ),
        )
    )
    out.fill_(-99.0)
    box["state"].run(box["b"])
    torch.cuda.synchronize()
    return out


def test_w4a8_m128_validation_and_heuristics():
    """Config validation and heuristic selection for M128 compact-N64 and Triton planner."""
    base_kwargs = dict(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        w13_layout="w13",
        weight_layouts=("w13",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping({}),
    )
    for num_tokens, expected_tile, expected_planner in (
        (2048, 64, "triton"),
        (4096, 128, "internal"),
        (8192, 128, "internal"),
    ):
        q = MoeDecodeQuery(
            **base_kwargs,
            num_tokens=num_tokens,
            routed_rows=num_tokens * 6,
            prequantized_input=True,
        )
        cfg = _heuristic_moe_decode_config(q, None)
        assert cfg.backend == "dynamic"
        assert cfg.dynamic_route_mode == "grouped"
        assert cfg.dynamic_tile_m == expected_tile
        assert cfg.route_planner == expected_planner
        validate_moe_decode_config(q, cfg, None)

    # Compact N64 M128 with inline CSF scales validates cleanly.
    q_csf = MoeDecodeQuery(
        **base_kwargs,
        num_tokens=4096,
        routed_rows=24576,
        prequantized_input=True,
        csf_inline_scales=True,
    )
    cfg_csf = MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        csf_inline_scales=True,
    )
    validate_moe_decode_config(q_csf, cfg_csf, None)

    # Non-prequantized M128 validates with internal route planner.
    q_bf16 = MoeDecodeQuery(
        **base_kwargs,
        num_tokens=4096,
        routed_rows=24576,
        prequantized_input=False,
    )
    cfg_bf16 = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
    )
    validate_moe_decode_config(q_bf16, cfg_bf16, None)

    # Triton route planner supports up to 131072 routed rows (M=16384, k=8) and rejects >131072.
    q_max = MoeDecodeQuery(
        **{**base_kwargs, "intermediate_size": 1024, "top_k": 8},
        num_tokens=16384,
        routed_rows=131072,
        prequantized_input=True,
    )
    validate_moe_decode_config(
        q_max,
        MoeDecodeConfig(
            backend="dynamic",
            route_planner="triton",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
        ),
        None,
    )
    q_over = MoeDecodeQuery(
        **{**base_kwargs, "intermediate_size": 1024, "top_k": 8},
        num_tokens=16385,
        routed_rows=131080,
        prequantized_input=True,
    )
    with pytest.raises(ValueError, match="Triton route planner"):
        validate_moe_decode_config(
            q_over,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="triton",
                max_active_clusters=None,
                dynamic_tile_m=128,
                dynamic_route_mode="grouped",
            ),
            None,
        )


@pytest.mark.parametrize(
    ("N", "csf_inline"),
    [(576, False), (576, True), (768, False), (1024, False)],
)
@pytest.mark.parametrize("routing", ["uniform", "skewed"])
@pytest.mark.parametrize("prequant", [True, False])
def test_w4a8_m128_exact_0ulp_parity_vs_m64(
    N: int, csf_inline: bool, routing: str, prequant: bool
):
    """Strict 0-ULP BF16 bitwise parity between M128 and baseline M64 across N, CSF, and skew."""
    device = require_b12x()
    E, K, M, top_k = 32, 5120, 512, 6
    experts, *_ = _build_experts(E, K, N, device, csf=csf_inline, seed=42 + N)
    gen = torch.Generator(device="cpu").manual_seed(101 + N)
    x_bf16 = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    a_vals, a_scales = _quantize_mxfp8(x_bf16) if prequant else (None, None)

    if routing == "uniform":
        topk_ids = _make_uniform_routes(M, top_k, E, seed=19 + N, device=device)
    else:
        topk_ids = _make_skewed_routes(
            M,
            top_k,
            E,
            counts=(0, 1, 17, 32, 33, 64, 65, 128, 129, 400),
            inactive_routes=24,
            dtype=torch.int64 if prequant else torch.int32,
            seed=77 + N,
            device=device,
        )
    topk_w = torch.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_w = torch.where(topk_ids >= 0, topk_w, torch.zeros_like(topk_w))

    ref = _run_moe(
        experts,
        x_bf16=None if prequant else x_bf16,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=64,
        route_planner="internal",
        csf_inline=csf_inline,
        deterministic=True,
    )
    got = _run_moe(
        experts,
        x_bf16=None if prequant else x_bf16,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=128,
        route_planner="internal",
        csf_inline=csf_inline,
        deterministic=True,
    )
    assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0
    assert torch.equal(ref.view(torch.uint16), got.view(torch.uint16))

    if prequant:
        got_tri = _run_moe(
            experts,
            a_vals=a_vals,
            a_scales=a_scales,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            tile_m=128,
            route_planner="triton",
            csf_inline=csf_inline,
            deterministic=False,
        )
        ref_nondet = _run_moe(
            experts,
            a_vals=a_vals,
            a_scales=a_scales,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            tile_m=64,
            route_planner="internal",
            csf_inline=csf_inline,
            deterministic=False,
        )
        denom = ref.float().abs().max().clamp(min=1.0)
        rel_tri = (ref.float() - got_tri.float()).abs().max() / denom
        rel_base = (ref.float() - ref_nondet.float()).abs().max() / denom
        assert rel_tri.item() <= max(rel_base.item() * 2.0, 0.02)

    del experts, x_bf16, a_vals, a_scales, topk_ids, topk_w, ref, got
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("N", [576, 768, 1024])
def test_w4a8_m128_matches_fp32_dequant_reference(N: int):
    """Verify M128 exact 0-ULP vs M64 AND close agreement with FP32 dequantized MoE math."""
    device = require_b12x()
    E, K, M, top_k = 16, 512, 256, 4
    experts, w13, s13, w2, s2 = _build_experts(E, K, N, device, csf=False, seed=300 + N)
    gen = torch.Generator(device="cpu").manual_seed(400 + N)
    x_bf16 = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    a_vals, a_scales = _quantize_mxfp8(x_bf16)
    topk_ids = _make_skewed_routes(
        M,
        top_k,
        E,
        counts=(0, 1, 17, 32, 33, 64, 65, 128, 129, 200),
        inactive_routes=12,
        seed=500 + N,
        device=device,
    )
    topk_w = torch.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    topk_w = torch.where(topk_ids >= 0, topk_w, torch.zeros_like(topk_w))

    ref_fp32 = _fp32_dequant_moe_reference(
        a_vals, a_scales, w13, s13, w2, s2, topk_ids, topk_w
    )
    out_m64 = _run_moe(
        experts,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=64,
        route_planner="internal",
        deterministic=True,
    )
    out_m128 = _run_moe(
        experts,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=128,
        route_planner="internal",
        deterministic=True,
    )
    out_triton = _run_moe(
        experts,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=128,
        route_planner="triton",
        deterministic=False,
    )

    assert torch.equal(out_m64.view(torch.uint16), out_m128.view(torch.uint16))
    cos = F.cosine_similarity(
        out_m128.float().flatten(), ref_fp32.float().flatten(), dim=0
    )
    cos_tri = F.cosine_similarity(
        out_triton.float().flatten(), ref_fp32.float().flatten(), dim=0
    )
    assert cos.item() > 0.999
    assert cos_tri.item() > 0.999
    rel_err = (out_m128.float() - ref_fp32.float()).norm() / ref_fp32.float().norm()
    assert rel_err.item() < 0.03


@pytest.mark.parametrize("M", [128, 1024, 4096, 8192])
def test_w4a8_m128_dsv41_large_m_parity(M: int):
    """Verify real DeepSeek-V4.1-Flash TP4 geometry (E=384, k=6, N=576, H=5120) up to M=8192."""
    device = require_b12x()
    E, K, N, top_k = 384, 5120, 576, 6
    experts, *_ = _build_experts(E, K, N, device, csf=False, seed=888)
    gen = torch.Generator(device="cpu").manual_seed(900 + M)
    x_bf16 = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    a_vals, a_scales = _quantize_mxfp8(x_bf16)
    del x_bf16
    topk_ids = _make_skewed_routes(
        M,
        top_k,
        E,
        counts=(0, 1, 17, 32, 33, 64, 65, 128, 129, 400),
        seed=950 + M,
        device=device,
    )
    topk_w = torch.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    ref = _run_moe(
        experts,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=64,
        route_planner="internal",
        deterministic=True,
    )
    got_det = _run_moe(
        experts,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=128,
        route_planner="internal",
        deterministic=True,
    )
    assert torch.equal(ref.view(torch.uint16), got_det.view(torch.uint16))

    got_tri = _run_moe(
        experts,
        a_vals=a_vals,
        a_scales=a_scales,
        topk_ids=topk_ids,
        topk_weights=topk_w,
        tile_m=128,
        route_planner="triton",
        deterministic=False,
    )
    cos = F.cosine_similarity(got_tri.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() > 0.9999

    del experts, a_vals, a_scales, topk_ids, topk_w, ref, got_det, got_tri
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("csf_inline", [False, True])
def test_w4a8_m128_triton_cuda_graph_capture_and_live_route_mutation(csf_inline: bool):
    """Zero-allocation CUDA-graph capture and replay with live route/input mutation."""
    device = require_b12x()
    E, K, N, M, top_k = 64, 5120, 576, 512, 6
    experts, *_ = _build_experts(E, K, N, device, csf=csf_inline, seed=600)
    gen = torch.Generator(device="cpu").manual_seed(601)
    x1 = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    a1, s1 = _quantize_mxfp8(x1)
    ids1 = _make_uniform_routes(M, top_k, E, seed=602, device=device)
    w1 = torch.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    out = torch.full((M, K), -99.0, dtype=torch.bfloat16, device=device)

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=M, top_k=top_k, input_format="mxfp8"
        ),
        override=MoeDecodeConfig(
            backend="dynamic",
            route_planner="triton",
            max_active_clusters=None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            csf_inline_scales=csf_inline,
        ),
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    box = {}

    def _prep(state):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        b = state.bind(
            a=a1,
            a_scales=s1,
            topk_ids=ids1,
            topk_weights=w1,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        box["state"] = state
        box["b"] = b
        return PreparedCall(run=lambda: state.run(b))

    session.prepare((plan.request(name="graph_m128", prepare_call=_prep),))
    st, b = box["state"], box["b"]

    # Warmup then capture in a CUDA graph.
    st.run(b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        st.run(b)
    torch.cuda.synchronize()

    # Mutate inputs, routes (skew + inactive), and poison output buffer before replay.
    x2 = (torch.randn((M, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    a2, s2 = _quantize_mxfp8(x2)
    ids2 = _make_skewed_routes(
        M,
        top_k,
        E,
        counts=(0, 1, 17, 32, 33, 64, 65, 128, 129, 300),
        inactive_routes=18,
        seed=603,
        device=device,
    )
    w2 = torch.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    w2 = torch.where(ids2 >= 0, w2, torch.zeros_like(w2))
    a1.copy_(a2)
    s1.copy_(s2)
    ids1.copy_(ids2)
    w1.copy_(w2)
    out.fill_(-99.0)

    alloc_before = torch.cuda.memory_allocated(device)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(device) == alloc_before
    replayed = out.clone()

    ref = _run_moe(
        experts,
        a_vals=a2,
        a_scales=s2,
        topk_ids=ids2,
        topk_weights=w2,
        tile_m=64,
        route_planner="internal",
        csf_inline=csf_inline,
        deterministic=True,
    )
    assert torch.isfinite(replayed).all()
    assert (replayed != -99.0).any()
    cos = F.cosine_similarity(replayed.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() > 0.9999

    graph.reset()
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("live_rows", [65, 96, 97])
def test_w4a8_m128_atomic_epilogue_preserves_each_sector(live_rows):
    device = require_b12x()
    m, k, n = 128, 512, 576
    experts, *_ = _build_experts(4, k, n, device, seed=430)
    gen = torch.Generator(device=device).manual_seed(431)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device=device)
    a, scales = _quantize_mxfp8(x * 0.25)
    # A single route per live row makes the atomic result order-independent.
    routes = torch.full((m, 1), -1, dtype=torch.int64, device=device)
    routes[:live_rows] = 0
    weights = routes.ge(0).to(torch.float32)
    kwargs = dict(
        a_vals=a,
        a_scales=scales,
        topk_ids=routes,
        topk_weights=weights,
        route_planner="internal",
        deterministic=False,
    )
    # M64 retains the barrier at two stages. M128 has three stages and
    # switches dispatch buckets at 64 and 96 rows.
    ref = _run_moe(experts, tile_m=64, **kwargs)
    got = _run_moe(experts, tile_m=128, **kwargs)
    assert torch.isfinite(ref).all()
    sectors = ref[:live_rows].reshape(live_rows, -1, 8)
    assert sectors.ne(0).any(dim=-1).all()
    assert sectors[:, 1:].ne(sectors[:, :-1]).any(dim=-1).all()
    torch.testing.assert_close(got, ref, rtol=0, atol=0)

    dropped = got.clone()
    dropped[live_rows - 1, -8:] = 0
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dropped, ref, rtol=0, atol=0)
    swapped = got.clone()
    swapped[live_rows - 1, -8:] = got[live_rows - 1, -16:-8]
    with pytest.raises(AssertionError):
        torch.testing.assert_close(swapped, ref, rtol=0, atol=0)


def test_w4a8_m128_compute_m96_and_no_tail_barrier_invariants():
    """CPU-only verification of compute_m=96 bounds, SMEM sizing, and 3-stage pipeline safety."""
    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel

    for n64_repacked in (False, True):
        p1 = W4A8MaterializedPhase1Kernel(
            source_tile_m=128, n64_repacked=n64_repacked, num_topk=1
        )
        p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=n64_repacked)
        assert p1.tile_m == 128 and p1.tile_n == 64 and p1.stages == 3
        assert p2.tile_m == 128 and p2.tile_n == 128 and p2.stages == 3
        assert p2.tile_n % 8 == 0

        for compute_m in (32, 64, 96, 128):
            assert compute_m % 16 == 0
            assert compute_m % 8 == 0
            # Phase 1 M128xN64 epilogue covers all compute_m rows cleanly.
            rows_per_iter = p1.threads_per_cta // 4
            assert compute_m % rows_per_iter == 0
            covered_p1 = {
                (tid >> 2) + r * rows_per_iter
                for r in range(compute_m // rows_per_iter)
                for tid in range(p1.threads_per_cta)
            }
            assert covered_p1 == set(range(compute_m))
            # Phase 2 M128xN128 epilogue covers all compute_m rows and fits in SMEM.
            rows_per_warp = compute_m // 4
            assert rows_per_warp % 2 == 0
            covered_p2 = {
                w * rows_per_warp + rp * 2 + (lane >> 4)
                for w in range(p2.num_warps)
                for rp in range(rows_per_warp // 2)
                for lane in range(32)
            }
            assert covered_p2 == set(range(compute_m))
            assert compute_m * (272 + 4 + 4) <= p2.shared_bytes

    # Verify no_tail_barrier = (stages >= 3) with preload_slices = stages - 2 has
    # zero WAR hazards: in every iteration t, the stage being written (next_stage)
    # is disjoint from both the previous iteration's compute stage (still read by
    # slower warps before sync_threads) and all in-flight preloaded stages.
    for stages in (3, 4, 5):
        preload_slices = stages - 2
        for total_k64 in range(1, 16):
            stage = 0
            next_stage = preload_slices
            in_flight = set(range(min(preload_slices, total_k64)))
            prev_compute_stage = None
            for k64_slice in range(total_k64):
                next_slice = k64_slice + preload_slices
                if next_slice < total_k64:
                    assert next_stage != prev_compute_stage
                    assert next_stage not in in_flight
                    in_flight.add(next_stage)
                assert stage in in_flight
                in_flight.remove(stage)
                prev_compute_stage = stage
                stage = (stage + 1) % stages
                next_stage = (next_stage + 1) % stages
            assert not in_flight


@pytest.mark.parametrize("deterministic", [False, True])
def test_w4a8_m128_phase2_alignment_fallback_and_compute_m96_direct(
    deterministic: bool,
):
    """Direct SM120 Phase-2 check across compute_m buckets and 16B/4B/odd-stride alignment."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel

    device = require_b12x()
    E, M, N, K = 2, 128, 512, 512
    inter_tiles = N // 128
    packed_out_tiles = K // 256
    words_per_row = inter_tiles * 32
    gen = torch.Generator(device="cpu").manual_seed(437 + int(deterministic))
    inter_vals = torch.randint(
        0x30, 0x48, (M * words_per_row * 4,), generator=gen, dtype=torch.uint8
    ).view(torch.uint32)
    inter_scales = torch.full((inter_tiles * M,), 0x7F7F7F7F, dtype=torch.int32).view(
        torch.uint32
    )
    inter = torch.cat([inter_vals, inter_scales]).to(device=device)
    down_rp_words = E * K * (N // 32) * 4
    down_rp = torch.randint(
        0, 1 << 30, (down_rp_words,), generator=gen, dtype=torch.int32
    ).to(device=device, dtype=torch.uint32)
    down_sfb = torch.full(
        (E * (K // 128) * inter_tiles * 128,),
        0x7F7F7F7F,
        dtype=torch.int32,
        device=device,
    ).to(torch.uint32)
    tok_map = torch.arange(M, dtype=torch.int32, device=device)
    tok_w = torch.full((M,), 0.5, dtype=torch.float32, device=device)
    task_expert = torch.zeros((inter_tiles,), dtype=torch.int32, device=device)
    task_valid = torch.full((inter_tiles,), 96, dtype=torch.int32, device=device)
    expert_base = torch.tensor([0, 1, 1], dtype=torch.int32, device=device)
    alpha = torch.ones((E,), dtype=torch.float32, device=device)
    gs = torch.ones((E,), dtype=torch.float32, device=device)
    lut = torch.zeros((1,), dtype=torch.uint8, device=device)

    p2 = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n64_repacked=True,
        deterministic_output=deterministic,
    )

    def _p(dtype, t, align=16):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    @cute.jit
    def _wrap(
        inter_p,
        drp_p,
        dsfb_p,
        sc_p,
        tm_p,
        tw_p,
        te_p,
        tv_p,
        eb_p,
        al_p,
        gs_p,
        lut_p,
        sc_n,
        stream,
    ):
        inter_t = cute.make_tensor(
            inter_p, cute.make_layout((inter.numel(),), stride=(1,))
        )
        drp_t = cute.make_tensor(
            drp_p, cute.make_layout((down_rp.numel(),), stride=(1,))
        )
        dsfb_t = cute.make_tensor(
            dsfb_p, cute.make_layout((down_sfb.numel(),), stride=(1,))
        )
        sc_t = cute.make_tensor(sc_p, cute.make_layout((M, sc_n), stride=(sc_n, 1)))
        tm_t = cute.make_tensor(tm_p, cute.make_layout((M,), stride=(1,)))
        tw_t = cute.make_tensor(tw_p, cute.make_layout((M,), stride=(1,)))
        te_t = cute.make_tensor(te_p, cute.make_layout((inter_tiles,), stride=(1,)))
        tv_t = cute.make_tensor(tv_p, cute.make_layout((inter_tiles,), stride=(1,)))
        eb_t = cute.make_tensor(eb_p, cute.make_layout((E + 1,), stride=(1,)))
        al_t = cute.make_tensor(al_p, cute.make_layout((E,), stride=(1,)))
        gs_t = cute.make_tensor(gs_p, cute.make_layout((E,), stride=(1,)))
        lut_t = cute.make_tensor(lut_p, cute.make_layout((1,), stride=(1,)))
        p2(
            inter_t,
            drp_t,
            dsfb_t,
            sc_t,
            tm_t,
            tw_t,
            te_t,
            tv_t,
            eb_t,
            al_t,
            gs_t,
            lut_t,
            cutlass.Int32(inter_tiles),
            cutlass.Int32(packed_out_tiles),
            cutlass.Int32(4),
            cutlass.Int32(0),
            stream,
        )

    out_16 = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    compiled = cute.compile(
        _wrap,
        _p(cutlass.Uint32, inter),
        _p(cutlass.Uint32, down_rp),
        _p(cutlass.Uint32, down_sfb),
        _p(cutlass.BFloat16, out_16, 4),
        _p(cutlass.Int32, tok_map, 4),
        _p(cutlass.Float32, tok_w, 4),
        _p(cutlass.Int32, task_expert, 4),
        _p(cutlass.Int32, task_valid, 4),
        _p(cutlass.Int32, expert_base, 4),
        _p(cutlass.Float32, alpha, 4),
        _p(cutlass.Float32, gs, 4),
        _p(cutlass.Uint8, lut, 4),
        cutlass.Int32(K),
        current_cuda_stream(),
    )

    backing4 = torch.zeros((M * K + 8,), dtype=torch.bfloat16, device=device)
    out_4 = backing4[2 : 2 + M * K].view(M, K)
    assert out_4.is_contiguous() and out_4.data_ptr() % 16 == 4
    out_odd = torch.zeros((M, K + 4), dtype=torch.bfloat16, device=device)
    assert out_odd.data_ptr() % 16 == 0 and out_odd.shape[1] % 8 == 4

    def _run(buf: torch.Tensor, stride_n: int):
        buf.zero_()
        compiled(
            _p(cutlass.Uint32, inter),
            _p(cutlass.Uint32, down_rp),
            _p(cutlass.Uint32, down_sfb),
            _p(cutlass.BFloat16, buf, 4),
            _p(cutlass.Int32, tok_map, 4),
            _p(cutlass.Float32, tok_w, 4),
            _p(cutlass.Int32, task_expert, 4),
            _p(cutlass.Int32, task_valid, 4),
            _p(cutlass.Int32, expert_base, 4),
            _p(cutlass.Float32, alpha, 4),
            _p(cutlass.Float32, gs, 4),
            _p(cutlass.Uint8, lut, 4),
            cutlass.Int32(stride_n),
            current_cuda_stream(),
        )
        torch.cuda.synchronize()

    for live_rows in (32, 64, 65, 96, 97, 128):
        task_valid.fill_(live_rows)
        _run(out_16, K)
        _run(out_4, K)
        _run(out_odd, K + 4)
        assert torch.isfinite(out_16).all()
        assert out_16[:live_rows].ne(0).any()
        if live_rows < M:
            assert out_16[live_rows:].eq(0).all()
        assert out_odd[:, K:].eq(0).all()
        assert torch.equal(out_16.view(torch.uint16), out_4.view(torch.uint16))
        assert torch.equal(
            out_16.view(torch.uint16), out_odd[:, :K].contiguous().view(torch.uint16)
        )


def test_w4a8_m128_output_2byte_alignment_rejected():
    """2-byte dynamic output and 4-byte micro output fail closed before launch."""
    device = require_b12x()
    m, k, n = 128, 512, 576
    experts, *_ = _build_experts(4, k, n, device, seed=438)
    gen = torch.Generator(device=device).manual_seed(439)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device=device)
    a, scales = _quantize_mxfp8(x * 0.25)
    routes = torch.full((m, 1), -1, dtype=torch.int64, device=device)
    routes[:96] = 0
    weights = routes.ge(0).to(torch.float32)

    backing2 = torch.empty((m * k + 8,), dtype=torch.bfloat16, device=device)
    out2 = backing2[1 : 1 + m * k].view(m, k)
    assert out2.is_contiguous()
    assert out2.data_ptr() % 4 == 2
    with pytest.raises(ValueError, match="4-byte aligned"):
        _run_moe(
            experts,
            a_vals=a,
            a_scales=scales,
            topk_ids=routes,
            topk_weights=weights,
            tile_m=128,
            route_planner="internal",
            deterministic=False,
            output=out2,
        )

    # Micro backend retains 16-byte pointer assumptions and must fail closed at 4B.
    m_micro = 4
    x_micro = x[:m_micro].contiguous()
    routes_micro = torch.zeros((m_micro, 1), dtype=torch.int64, device=device)
    weights_micro = torch.ones((m_micro, 1), dtype=torch.float32, device=device)
    plan_micro = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=m_micro, top_k=1, input_format="bf16"
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=False),
        override=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
        ),
    )
    backing4 = torch.empty((m_micro * k + 8,), dtype=torch.bfloat16, device=device)
    out4_micro = backing4[2 : 2 + m_micro * k].view(m_micro, k)
    assert out4_micro.is_contiguous()
    assert out4_micro.data_ptr() % 16 == 4
    session_micro = PreparationSession(compile_workers=0, autotune=False)
    box_micro = {}

    def _prep_micro(state):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        b = state.bind(
            a=x_micro,
            topk_ids=routes_micro,
            topk_weights=weights_micro,
            output=torch.zeros((m_micro, k), dtype=torch.bfloat16, device=device),
            scratch=sc,
            input_scales_static=True,
        )
        box_micro["state"] = state
        box_micro["sc"] = sc
        return PreparedCall(run=lambda: state.run(b))

    session_micro.prepare(
        (plan_micro.request(name="micro_align_check", prepare_call=_prep_micro),)
    )
    b_bad = box_micro["state"].bind(
        a=x_micro,
        topk_ids=routes_micro,
        topk_weights=weights_micro,
        output=out4_micro,
        scratch=box_micro["sc"],
        input_scales_static=True,
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        box_micro["state"].run(b_bad)


@pytest.mark.parametrize(
    ("intermediate_size", "dynamic_tile_m"),
    [(128, 128), (512, 16)],
)
def test_dynamic_monolithic_nvfp4_output_4byte_alignment_fallback(
    intermediate_size: int,
    dynamic_tile_m: int,
):
    """Monolithic NVFP4 dynamic MoE falls back cleanly on 4B/8B/12B mod-16 outputs."""
    device = require_b12x()
    e, h, n, m, top_k = 8, 256, intermediate_size, 32, 2
    gen = torch.Generator(device="cpu").manual_seed(441)
    w13 = torch.randint(
        0, 256, (e, 2 * n, h // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (e, h, n // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    s13 = (
        torch.empty((e, 2 * n, h // 16), dtype=torch.float32)
        .uniform_(0.5, 2.0, generator=gen)
        .to(device=device, dtype=torch.float8_e4m3fn)
    )
    s2 = (
        torch.empty((e, h, n // 16), dtype=torch.float32)
        .uniform_(0.5, 2.0, generator=gen)
        .to(device=device, dtype=torch.float8_e4m3fn)
    )
    one = torch.ones((e,), dtype=torch.float32, device=device)
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=e, hidden_size=h, intermediate_size=n
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=one,
            w2_global_scales=one.clone(),
            input_scale=one.clone(),
            intermediate_scale=one.clone(),
            immutable_input_scales=True,
        ),
    )

    x = (
        torch.randn((m, h), generator=gen, dtype=torch.float32)
        .mul(0.25)
        .to(device=device, dtype=torch.bfloat16)
    )
    # First half: single active route per token (order-independent when n == 128).
    # Second half: two distinct active routes per token (multi-CTA atomic accumulation).
    topk_ids = torch.empty((m, top_k), dtype=torch.int32)
    for tok in range(m):
        if tok < m // 2:
            topk_ids[tok, 0] = tok % e
            topk_ids[tok, 1] = -1
        else:
            topk_ids[tok, 0] = tok % e
            topk_ids[tok, 1] = (tok + 3) % e
    topk_ids = topk_ids.to(device=device)
    topk_weights = torch.where(
        topk_ids >= 0,
        torch.full((m, top_k), 0.5, dtype=torch.float32, device=device),
        torch.zeros((m, top_k), dtype=torch.float32, device=device),
    )

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=m,
            top_k=top_k,
            input_format="bf16",
            output_layout="token",
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=False),
        override=MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=dynamic_tile_m,
            dynamic_route_mode="grouped",
            nvfp4_materialize_intermediate=False,
        ),
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    box = {}

    def _prep(state):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        b = state.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=torch.zeros((m, h), dtype=torch.bfloat16, device=device),
            scratch=sc,
            input_scales_static=True,
        )
        box["state"] = state
        box["sc"] = sc
        return PreparedCall(run=lambda: state.run(b))

    session.prepare(
        (
            plan.request(
                name=f"nvfp4_monolithic_4b_align_n{n}_m{dynamic_tile_m}",
                prepare_call=_prep,
            ),
        )
    )
    assert box["state"].config.backend == "dynamic"
    assert not box["state"].config.nvfp4_materialize_intermediate

    def _run_with_output(out_buf: torch.Tensor) -> torch.Tensor:
        out_buf.fill_(-99.0)
        b = box["state"].bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_buf,
            scratch=box["sc"],
            input_scales_static=True,
        )
        box["state"].run(b)
        torch.cuda.synchronize()
        return out_buf

    ref = _run_with_output(torch.empty((m, h), dtype=torch.bfloat16, device=device))
    assert ref.data_ptr() % 16 == 0
    assert torch.isfinite(ref).all()
    assert ref.ne(-99.0).all()
    sectors = ref.reshape(m, -1, 8)
    assert sectors.ne(0).any(dim=-1).all()
    assert sectors[:, 1:].ne(sectors[:, :-1]).any(dim=-1).all()

    backing4 = torch.full((m * h + 16,), -99.0, dtype=torch.bfloat16, device=device)
    for elem_offset in (2, 4, 6):
        out4 = backing4[elem_offset : elem_offset + m * h].view(m, h)
        assert out4.is_contiguous()
        assert out4.data_ptr() % 16 == elem_offset * 2
        got4 = _run_with_output(out4)
        assert got4.data_ptr() == out4.data_ptr()
        assert torch.isfinite(got4).all()
        assert got4.ne(0).any()
        if n == 128:
            # Single intermediate slice + single route per token has one atomic add
            # per element, so the 4x bf16x2 fallback must match v4 bit-for-bit.
            assert torch.equal(
                got4[: m // 2].view(torch.uint16), ref[: m // 2].view(torch.uint16)
            )
            cos = F.cosine_similarity(
                got4[m // 2 :].float().flatten(),
                ref[m // 2 :].float().flatten(),
                dim=0,
            )
            assert cos.item() > 0.9999
        else:
            # Multiple intermediate slices accumulate via concurrent BF16 atomics.
            cos = F.cosine_similarity(
                got4.float().flatten(), ref.float().flatten(), dim=0
            )
            assert cos.item() > 0.9999

    # Confirm the CUDA context remains healthy after all 4B/8B/12B launches.
    probe = torch.ones((16,), dtype=torch.float32, device=device)
    assert float(probe.sum().item()) == 16.0


@pytest.mark.parametrize("deterministic", [False, True])
def test_w4a8_m128_output_alignment_fallback_and_rejection(deterministic: bool):
    """4-byte aligned output falls back cleanly; 2-byte aligned output fails closed."""
    device = require_b12x()
    m, k, n, live_rows = 128, 512, 576, 96
    experts, *_ = _build_experts(4, k, n, device, seed=435)
    gen = torch.Generator(device=device).manual_seed(436)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device=device)
    a, scales = _quantize_mxfp8(x * 0.25)
    routes = torch.full((m, 1), -1, dtype=torch.int64, device=device)
    routes[:live_rows] = 0
    weights = routes.ge(0).to(torch.float32)

    ref = _run_moe(
        experts,
        a_vals=a,
        a_scales=scales,
        topk_ids=routes,
        topk_weights=weights,
        tile_m=128,
        route_planner="internal",
        deterministic=deterministic,
    )

    # Exercise all non-16B 4-byte aligned BF16 offsets (4B, 8B, 12B mod 16).
    backing4 = torch.full((m * k + 16,), -99.0, dtype=torch.bfloat16, device=device)
    for elem_offset in (2, 4, 6):
        out4 = backing4[elem_offset : elem_offset + m * k].view(m, k)
        assert out4.is_contiguous()
        assert out4.data_ptr() % 16 == elem_offset * 2
        got4 = _run_moe(
            experts,
            a_vals=a,
            a_scales=scales,
            topk_ids=routes,
            topk_weights=weights,
            tile_m=128,
            route_planner="internal",
            deterministic=deterministic,
            output=out4,
        )
        assert got4.data_ptr() == out4.data_ptr()
        torch.testing.assert_close(got4, ref, rtol=0, atol=0)

    # 2-byte aligned BF16 output view must fail closed with ValueError.
    backing2 = torch.empty((m * k + 8,), dtype=torch.bfloat16, device=device)
    out2 = backing2[1 : 1 + m * k].view(m, k)
    assert out2.is_contiguous()
    assert out2.data_ptr() % 4 == 2
    with pytest.raises(ValueError, match="4-byte aligned"):
        _run_moe(
            experts,
            a_vals=a,
            a_scales=scales,
            topk_ids=routes,
            topk_weights=weights,
            tile_m=128,
            route_planner="internal",
            deterministic=deterministic,
            output=out2,
        )


@pytest.mark.parametrize("max_active_clusters", [2, 64])
def test_w4a8_m128_internal_replay_covers_short_strip_and_empty_routes(
    max_active_clusters,
):
    device = require_b12x()
    m, k, n, expert_count = 160, 512, 704, 4
    experts, *_ = _build_experts(expert_count, k, n, device, seed=700)
    gen = torch.Generator(device=device).manual_seed(701)
    # Four expert tiles yield 44 up-projection tasks across N64 strips of
    # three, with a two-tile final strip. The grid limits straddle 44.
    counts = (16, 17, 48, 49)
    nonempty = torch.repeat_interleave(
        torch.arange(expert_count, device=device),
        torch.tensor(counts, device=device),
    )
    assert (max_active_clusters > expert_count * (n // 64)) == (
        max_active_clusters == 64
    )
    ids = torch.full((m, 1), -1, dtype=torch.int64, device=device)
    ids[: nonempty.numel(), 0] = nonempty
    weights = ids.ge(0).to(torch.float32)
    a, scales = _quantize_mxfp8(
        torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
    )
    out = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=m, top_k=1, input_format="mxfp8"
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=True),
        override=MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=max_active_clusters,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
        ),
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    prepared = {}

    def prepare(state):
        scratch = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        binding = state.bind(
            a=a,
            a_scales=scales,
            topk_ids=ids,
            topk_weights=weights,
            output=out,
            scratch=scratch,
            input_scales_static=True,
        )
        call = PreparedCall(run=lambda: state.run(binding))
        prepared["run"] = call.run
        return call

    session.prepare((plan.request(name="internal_m128", prepare_call=prepare),))
    run = prepared["run"]
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with session.capture(), torch.cuda.graph(graph):
        run()
    try:
        for step in range(5):
            x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device=device)
            next_a, next_scales = _quantize_mxfp8(x * 0.25)
            a.copy_(next_a)
            scales.copy_(next_scales)
            ids.fill_(-1)
            if step % 2 == 0:
                ids[: nonempty.numel(), 0] = (nonempty + step) % expert_count
            weights.copy_(ids.ge(0))
            out.fill_(float("nan"))
            ref = _run_moe(
                experts,
                a_vals=a,
                a_scales=scales,
                topk_ids=ids,
                topk_weights=weights,
                tile_m=64,
                route_planner="internal",
                deterministic=True,
            )
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            if step % 2:
                assert torch.count_nonzero(ref).item() == 0
            else:
                last_rows = slice(nonempty.numel() - counts[-1], nonempty.numel())
                assert ref[last_rows, -128:].ne(0).any()
                dropped = out.clone()
                dropped[last_rows, -128:] = 0
                with pytest.raises(AssertionError):
                    torch.testing.assert_close(dropped, ref, rtol=0, atol=0)
    finally:
        graph.reset()
        session.close()


def test_w4a8_m128_worksteal_swizzle_buckets_and_reset_contracts():
    """CPU-only verification of N3/N8 strip swizzles, compute_m buckets, and reset contracts."""
    import inspect

    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
    from b12x.moe.fused_moe import _impl

    def _strip_swizzle(
        task_slot: int, total_source_halves: int, output_tiles: int, group_n: int
    ):
        full_strips = output_tiles // group_n
        strip_tasks = total_source_halves * group_n
        full_strip_tasks = full_strips * strip_tasks
        if task_slot < full_strip_tasks:
            strip_idx = task_slot // strip_tasks
            rem = task_slot % strip_tasks
            return strip_idx * group_n + (rem % group_n), rem // group_n
        rem_n = max(output_tiles - full_strips * group_n, 1)
        rem = task_slot - full_strip_tasks
        return full_strips * group_n + (rem % rem_n), rem // rem_n

    # Include exact strips, partial strips and a split between scale halves.
    for group_n, tile_counts in (
        (3, (1, 2, 3, 4, 5, 9, 11, 12)),
        (9, (1, 8, 9, 10, 11, 12, 18, 19)),
        (4, (3, 4, 5, 40)),
        (8, (1, 2, 7, 8, 9, 16, 17)),
        (10, (9, 10, 11, 40)),
        (20, (19, 20, 21, 40)),
    ):
        for output_tiles in tile_counts:
            for total_source_halves in (1, 2, 5):
                expected = {
                    (ot, sh)
                    for ot in range(output_tiles)
                    for sh in range(total_source_halves)
                }
                got = [
                    _strip_swizzle(slot, total_source_halves, output_tiles, group_n)
                    for slot in range(total_source_halves * output_tiles)
                ]
                assert len(got) == len(expected)
                assert set(got) == expected

    # Verify all six M128 compute_m buckets in Phase 1 and Phase 2 plus SMEM/fused_groups invariants.
    for n64_repacked in (False, True):
        p1 = W4A8MaterializedPhase1Kernel(
            source_tile_m=128, n64_repacked=n64_repacked, num_topk=1
        )
        p2 = W4A8MaterializedPhase2Kernel(source_tile_m=128, n64_repacked=n64_repacked)
        assert p1.fast_m128_src and p1.tile_m == 128 and p1.tile_n == 64
        assert p1.slot_smem_offset >= p1.mbar_offset + (
            p1.stages * 8 if p1.use_tma_b else 0
        )
        assert p1.shared_words * 4 >= p1.slot_smem_offset + 16
        assert p2.tile_m == 128 and p2.tile_n == 128 and p2.fused_groups == 1

        rows_per_iter = p1.threads_per_cta // 4
        for compute_m in (16, 32, 48, 64, 96, 128):
            assert compute_m % 16 == 0 and compute_m % 8 == 0
            row_iters = (compute_m + rows_per_iter - 1) // rows_per_iter
            covered_p1 = {
                (tid >> 2) + r * rows_per_iter
                for r in range(row_iters)
                for tid in range(p1.threads_per_cta)
                if (tid >> 2) + r * rows_per_iter < compute_m
            }
            assert covered_p1 == set(range(compute_m))
            rows_per_warp = compute_m // 4
            assert rows_per_warp % 2 == 0
            covered_p2 = {
                w * rows_per_warp + rp * 2 + (lane >> 4)
                for w in range(p2.num_warps)
                for rp in range(rows_per_warp // 2)
                for lane in range(32)
            }
            assert covered_p2 == set(range(compute_m))
            assert compute_m * (272 + 4 + 4) <= p2.shared_bytes

    # Verify counter-reset parameter contracts across route planners and phase kernels.
    assert "task_head" in _impl._dynamic_route_plan_kernel.arg_names
    assert "p2_task_head" in _impl._dynamic_route_plan_kernel.arg_names
    assert "task_head" in _impl._prequant_route_init_zero_kernel.arg_names
    assert "p2_task_head" in _impl._prequant_route_init_zero_kernel.arg_names
    p1_params = inspect.signature(W4A8MaterializedPhase1Kernel.__call__).parameters
    p2_params = inspect.signature(W4A8MaterializedPhase2Kernel.__call__).parameters
    assert "task_head" in p1_params and "p2_task_head" in p1_params
    assert "task_head" in p2_params and "p1_task_head" in p2_params


def test_w4a8_m128_triton_route_plan_kernels_zero_worksteal_counters():
    """Verify both external Triton route-plan kernels zero poisoned task_head and p2_task_head."""
    from b12x.moe.fused_moe import _impl, _preparation

    device = require_b12x()
    num_experts = 8
    block_e = 8
    tile_m = 128

    # Warmup paths in _preparation.py must match both Triton kernel signatures.
    _preparation.compile_dynamic_route_plan(
        {
            "num_experts": num_experts,
            "tile_m": tile_m,
            "ids_dtype": "int32",
            "prequantized_input": False,
        },
        device.index or 0,
    )
    _preparation.compile_dynamic_route_plan(
        {
            "num_experts": num_experts,
            "tile_m": tile_m,
            "ids_dtype": "int32",
            "prequantized_input": True,
            "num_topk": 2,
            "full_route_plan": True,
            "store_pair_idx": True,
        },
        device.index or 0,
    )

    topk_ids = torch.tensor([0, 0, 3, -1, 7, 3], dtype=torch.int32, device=device)
    row_counts = torch.full((num_experts,), 99, dtype=torch.int32, device=device)
    expert_write_rows = torch.full((num_experts,), 88, dtype=torch.int32, device=device)
    expert_tile_base = torch.full(
        (num_experts + 1,), -1, dtype=torch.int32, device=device
    )
    barrier_count = torch.tensor([55], dtype=torch.int32, device=device)
    barrier_epoch = torch.tensor([44], dtype=torch.int32, device=device)
    task_head = torch.tensor([999], dtype=torch.int32, device=device)
    p2_task_head = torch.tensor([777], dtype=torch.int32, device=device)

    _impl._dynamic_route_plan_kernel[(1,)](
        topk_ids,
        row_counts,
        expert_tile_base,
        barrier_count,
        barrier_epoch,
        task_head,
        p2_task_head,
        topk_ids.numel(),
        NUM_EXPERTS=num_experts,
        TILE_M=tile_m,
        BLOCK_E=block_e,
        BLOCK_ROUTES=_impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_BLOCK_ROUTES,
        num_warps=8,
    )
    torch.cuda.synchronize()
    assert barrier_count.item() == 0
    assert barrier_epoch.item() == 0
    assert task_head.item() == 0
    assert p2_task_head.item() == 0
    assert expert_tile_base[-1].item() == 3  # experts 0, 3, 7 each get 1 tile

    for reset_barrier in (False, True):
        barrier_count.fill_(55)
        barrier_epoch.fill_(44)
        task_head.fill_(999)
        p2_task_head.fill_(777)
        _impl._prequant_route_init_zero_kernel[(1,)](
            row_counts,
            expert_write_rows,
            barrier_count,
            barrier_epoch,
            task_head,
            p2_task_head,
            NUM_EXPERTS=num_experts,
            BLOCK_E=block_e,
            RESET_BARRIER=reset_barrier,
            num_warps=4,
        )
        torch.cuda.synchronize()
        assert task_head.item() == 0
        assert p2_task_head.item() == 0
        if reset_barrier:
            assert barrier_count.item() == 0
            assert barrier_epoch.item() == 0


@pytest.mark.parametrize(
    ("inter_tiles", "n64_tail", "group_n"), [(1, False, 12), (6, True, 12), (6, True, 9)]
)
def test_w4a8_m128_phase1_worksteal_n3_swizzle_and_empty_direct(
    inter_tiles: int, n64_tail: bool, group_n: int
):
    """Direct SM120 Phase-1 work-stealing across output_tiles < 3 and = 11, all 6 buckets, and empty."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel

    device = require_b12x()
    E = 6
    counts = (16, 17, 48, 64, 96, 128)
    input_k128_tiles = 2
    packed_w13_tiles = inter_tiles
    rows_capacity = E * 128
    words_per_row = inter_tiles * 32
    inter_total_words = rows_capacity * words_per_row + inter_tiles * rows_capacity

    gen = torch.Generator(device="cpu").manual_seed(710 + inter_tiles)
    packed_a = (
        torch.randint(
            0x30,
            0x48,
            (rows_capacity * input_k128_tiles * 32 * 4,),
            generator=gen,
            dtype=torch.uint8,
        )
        .view(torch.uint32)
        .to(device)
    )
    scale_storage = torch.full(
        (rows_capacity * input_k128_tiles * 4,),
        0x7F,
        dtype=torch.uint8,
        device=device,
    )
    w13_rp = torch.randint(
        0,
        1 << 30,
        (E * packed_w13_tiles * input_k128_tiles * 4096,),
        generator=gen,
        dtype=torch.int32,
    ).to(device=device, dtype=torch.uint32)
    w13_sfb_rp = torch.full(
        (E * packed_w13_tiles * input_k128_tiles * 256,),
        0x7F7F7F7F,
        dtype=torch.int32,
        device=device,
    ).to(torch.uint32)
    token_map = torch.arange(rows_capacity, dtype=torch.int32, device=device)
    token_weights = torch.ones((rows_capacity,), dtype=torch.float32, device=device)
    task_expert = torch.repeat_interleave(
        torch.arange(E, dtype=torch.int32, device=device), inter_tiles
    )
    task_valid = torch.repeat_interleave(
        torch.tensor(counts, dtype=torch.int32, device=device), inter_tiles
    )
    expert_base = torch.arange(E + 1, dtype=torch.int32, device=device)
    alpha = torch.ones((E,), dtype=torch.float32, device=device)
    input_gs = torch.ones((E,), dtype=torch.float32, device=device)
    lut = torch.zeros((1,), dtype=torch.uint8, device=device)
    rot = torch.zeros((1,), dtype=torch.float16, device=device)
    task_head = torch.zeros((1,), dtype=torch.int32, device=device)
    p2_task_head = torch.zeros((1,), dtype=torch.int32, device=device)

    def _p(dtype, t, align=16):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    def _compile(use_dyn: bool):
        p1 = W4A8MaterializedPhase1Kernel(
            source_tile_m=128,
            n64_repacked=False,
            n64_tail=n64_tail,
            num_topk=1,
            p1_group_n=group_n if use_dyn else 12,
        )

        @cute.jit
        def _wrap(
            pa_p,
            sc_p,
            w13_p,
            sfb_p,
            inter_p,
            tm_p,
            tw_p,
            te_p,
            tv_p,
            eb_p,
            al_p,
            gs_p,
            lut_p,
            rot_p,
            th_p,
            p2h_p,
            stream,
        ):
            pa_t = cute.make_tensor(
                pa_p, cute.make_layout((packed_a.numel(),), stride=(1,))
            )
            sc_t = cute.make_tensor(
                sc_p, cute.make_layout((scale_storage.numel(),), stride=(1,))
            )
            w13_t = cute.make_tensor(
                w13_p, cute.make_layout((w13_rp.numel(),), stride=(1,))
            )
            sfb_t = cute.make_tensor(
                sfb_p, cute.make_layout((w13_sfb_rp.numel(),), stride=(1,))
            )
            inter_t = cute.make_tensor(
                inter_p, cute.make_layout((inter_total_words,), stride=(1,))
            )
            tm_t = cute.make_tensor(
                tm_p, cute.make_layout((rows_capacity,), stride=(1,))
            )
            tw_t = cute.make_tensor(
                tw_p, cute.make_layout((rows_capacity,), stride=(1,))
            )
            te_t = cute.make_tensor(
                te_p, cute.make_layout((task_expert.numel(),), stride=(1,))
            )
            tv_t = cute.make_tensor(
                tv_p, cute.make_layout((task_valid.numel(),), stride=(1,))
            )
            eb_t = cute.make_tensor(eb_p, cute.make_layout((E + 1,), stride=(1,)))
            al_t = cute.make_tensor(al_p, cute.make_layout((E,), stride=(1,)))
            gs_t = cute.make_tensor(gs_p, cute.make_layout((E,), stride=(1,)))
            lut_t = cute.make_tensor(lut_p, cute.make_layout((1,), stride=(1,)))
            rot_t = cute.make_tensor(rot_p, cute.make_layout((1,), stride=(1,)))
            th_t = cute.make_tensor(th_p, cute.make_layout((1,), stride=(1,)))
            p2h_t = cute.make_tensor(p2h_p, cute.make_layout((1,), stride=(1,)))
            p1(
                pa_t,
                sc_t,
                w13_t,
                sfb_t,
                inter_t,
                tm_t,
                tw_t,
                te_t,
                tv_t,
                eb_t,
                al_t,
                gs_t,
                lut_t,
                rot_t,
                cutlass.Int32(input_k128_tiles),
                cutlass.Int32(inter_tiles),
                cutlass.Int32(packed_w13_tiles),
                cutlass.Int32(4),
                stream,
                task_head=th_t if use_dyn else None,
                p2_task_head=p2h_t if use_dyn else None,
            )

        out_tmp = torch.zeros((inter_total_words,), dtype=torch.uint32, device=device)
        return cute.compile(
            _wrap,
            _p(cutlass.Uint32, packed_a),
            _p(cutlass.Uint8, scale_storage),
            _p(cutlass.Uint32, w13_rp),
            _p(cutlass.Uint32, w13_sfb_rp),
            _p(cutlass.Uint32, out_tmp),
            _p(cutlass.Int32, token_map, 4),
            _p(cutlass.Float32, token_weights, 4),
            _p(cutlass.Int32, task_expert, 4),
            _p(cutlass.Int32, task_valid, 4),
            _p(cutlass.Int32, expert_base, 4),
            _p(cutlass.Float32, alpha, 4),
            _p(cutlass.Float32, input_gs, 4),
            _p(cutlass.Uint8, lut, 4),
            _p(cutlass.Float16, rot, 4),
            _p(cutlass.Int32, task_head, 4),
            _p(cutlass.Int32, p2_task_head, 4),
            current_cuda_stream(),
        )

    fn_static = _compile(False)
    fn_dyn = _compile(True)
    out_static = torch.zeros((inter_total_words,), dtype=torch.uint32, device=device)
    out_dyn = torch.zeros((inter_total_words,), dtype=torch.uint32, device=device)

    def _run(fn, out_buf, eb_buf):
        fn(
            _p(cutlass.Uint32, packed_a),
            _p(cutlass.Uint8, scale_storage),
            _p(cutlass.Uint32, w13_rp),
            _p(cutlass.Uint32, w13_sfb_rp),
            _p(cutlass.Uint32, out_buf),
            _p(cutlass.Int32, token_map, 4),
            _p(cutlass.Float32, token_weights, 4),
            _p(cutlass.Int32, task_expert, 4),
            _p(cutlass.Int32, task_valid, 4),
            _p(cutlass.Int32, eb_buf, 4),
            _p(cutlass.Float32, alpha, 4),
            _p(cutlass.Float32, input_gs, 4),
            _p(cutlass.Uint8, lut, 4),
            _p(cutlass.Float16, rot, 4),
            _p(cutlass.Int32, task_head, 4),
            _p(cutlass.Int32, p2_task_head, 4),
            current_cuda_stream(),
        )
        torch.cuda.synchronize()

    _run(fn_static, out_static, expert_base)
    task_head.zero_()
    p2_task_head.fill_(12345)
    _run(fn_dyn, out_dyn, expert_base)
    assert p2_task_head.item() == 0
    assert out_static.ne(0).any()
    assert torch.equal(out_static, out_dyn)

    # Empty launch (task_tail == 0): p2_task_head must still reset and task_head stays 0.
    empty_base = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    out_empty = torch.zeros((inter_total_words,), dtype=torch.uint32, device=device)
    task_head.zero_()
    p2_task_head.fill_(9876)
    _run(fn_dyn, out_empty, empty_base)
    assert p2_task_head.item() == 0
    assert task_head.item() == 0
    assert out_empty.eq(0).all()


def test_w4a8_m128_phase2_worksteal_counter_reset_and_empty_direct():
    """Direct SM120 Phase-2 work-stealing across all 6 buckets, p1_task_head reset, and task_tail==0."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel

    device = require_b12x()
    E = 6
    counts = (16, 32, 48, 64, 96, 128)
    M, N, K = E * 128, 512, 512
    inter_tiles = N // 128
    packed_out_tiles = K // 256
    words_per_row = inter_tiles * 32
    gen = torch.Generator(device="cpu").manual_seed(720)
    inter_vals = torch.randint(
        0x30, 0x48, (M * words_per_row * 4,), generator=gen, dtype=torch.uint8
    ).view(torch.uint32)
    inter_scales = torch.full((inter_tiles * M,), 0x7F7F7F7F, dtype=torch.int32).view(
        torch.uint32
    )
    inter = torch.cat([inter_vals, inter_scales]).to(device)
    down_rp = torch.randint(
        0, 1 << 30, (E * K * (N // 32) * 4,), generator=gen, dtype=torch.int32
    ).to(device=device, dtype=torch.uint32)
    down_sfb = torch.full(
        (E * (K // 128) * inter_tiles * 128,),
        0x7F7F7F7F,
        dtype=torch.int32,
        device=device,
    ).to(torch.uint32)
    tok_map = torch.arange(M, dtype=torch.int32, device=device)
    tok_w = torch.full((M,), 0.5, dtype=torch.float32, device=device)
    task_expert = torch.repeat_interleave(
        torch.arange(E, dtype=torch.int32, device=device), inter_tiles
    )
    task_valid = torch.repeat_interleave(
        torch.tensor(counts, dtype=torch.int32, device=device), inter_tiles
    )
    expert_base = torch.arange(E + 1, dtype=torch.int32, device=device)
    alpha = torch.ones((E,), dtype=torch.float32, device=device)
    gs = torch.ones((E,), dtype=torch.float32, device=device)
    lut = torch.zeros((1,), dtype=torch.uint8, device=device)
    p2_head = torch.zeros((1,), dtype=torch.int32, device=device)
    p1_head = torch.zeros((1,), dtype=torch.int32, device=device)

    p2 = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        n64_repacked=True,
        deterministic_output=True,
    )

    def _p(dtype, t, align=16):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    def _compile(use_dyn: bool):
        @cute.jit
        def _wrap(
            inter_p,
            drp_p,
            dsfb_p,
            sc_p,
            tm_p,
            tw_p,
            te_p,
            tv_p,
            eb_p,
            al_p,
            gs_p,
            lut_p,
            p2h_p,
            p1h_p,
            stream,
        ):
            inter_t = cute.make_tensor(
                inter_p, cute.make_layout((inter.numel(),), stride=(1,))
            )
            drp_t = cute.make_tensor(
                drp_p, cute.make_layout((down_rp.numel(),), stride=(1,))
            )
            dsfb_t = cute.make_tensor(
                dsfb_p, cute.make_layout((down_sfb.numel(),), stride=(1,))
            )
            sc_t = cute.make_tensor(sc_p, cute.make_layout((M, K), stride=(K, 1)))
            tm_t = cute.make_tensor(tm_p, cute.make_layout((M,), stride=(1,)))
            tw_t = cute.make_tensor(tw_p, cute.make_layout((M,), stride=(1,)))
            te_t = cute.make_tensor(
                te_p, cute.make_layout((task_expert.numel(),), stride=(1,))
            )
            tv_t = cute.make_tensor(
                tv_p, cute.make_layout((task_valid.numel(),), stride=(1,))
            )
            eb_t = cute.make_tensor(eb_p, cute.make_layout((E + 1,), stride=(1,)))
            al_t = cute.make_tensor(al_p, cute.make_layout((E,), stride=(1,)))
            gs_t = cute.make_tensor(gs_p, cute.make_layout((E,), stride=(1,)))
            lut_t = cute.make_tensor(lut_p, cute.make_layout((1,), stride=(1,)))
            p2h_t = cute.make_tensor(p2h_p, cute.make_layout((1,), stride=(1,)))
            p1h_t = cute.make_tensor(p1h_p, cute.make_layout((1,), stride=(1,)))
            p2(
                inter_t,
                drp_t,
                dsfb_t,
                sc_t,
                tm_t,
                tw_t,
                te_t,
                tv_t,
                eb_t,
                al_t,
                gs_t,
                lut_t,
                cutlass.Int32(inter_tiles),
                cutlass.Int32(packed_out_tiles),
                cutlass.Int32(4),
                cutlass.Int32(0),
                stream,
                task_head=p2h_t if use_dyn else None,
                p1_task_head=p1h_t if use_dyn else None,
            )

        out_tmp = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
        return cute.compile(
            _wrap,
            _p(cutlass.Uint32, inter),
            _p(cutlass.Uint32, down_rp),
            _p(cutlass.Uint32, down_sfb),
            _p(cutlass.BFloat16, out_tmp, 4),
            _p(cutlass.Int32, tok_map, 4),
            _p(cutlass.Float32, tok_w, 4),
            _p(cutlass.Int32, task_expert, 4),
            _p(cutlass.Int32, task_valid, 4),
            _p(cutlass.Int32, expert_base, 4),
            _p(cutlass.Float32, alpha, 4),
            _p(cutlass.Float32, gs, 4),
            _p(cutlass.Uint8, lut, 4),
            _p(cutlass.Int32, p2_head, 4),
            _p(cutlass.Int32, p1_head, 4),
            current_cuda_stream(),
        )

    fn_static = _compile(False)
    fn_dyn = _compile(True)
    out_static = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
    out_dyn = torch.zeros((M, K), dtype=torch.bfloat16, device=device)

    def _run(fn, out_buf, eb_buf):
        out_buf.zero_()
        fn(
            _p(cutlass.Uint32, inter),
            _p(cutlass.Uint32, down_rp),
            _p(cutlass.Uint32, down_sfb),
            _p(cutlass.BFloat16, out_buf, 4),
            _p(cutlass.Int32, tok_map, 4),
            _p(cutlass.Float32, tok_w, 4),
            _p(cutlass.Int32, task_expert, 4),
            _p(cutlass.Int32, task_valid, 4),
            _p(cutlass.Int32, eb_buf, 4),
            _p(cutlass.Float32, alpha, 4),
            _p(cutlass.Float32, gs, 4),
            _p(cutlass.Uint8, lut, 4),
            _p(cutlass.Int32, p2_head, 4),
            _p(cutlass.Int32, p1_head, 4),
            current_cuda_stream(),
        )
        torch.cuda.synchronize()

    _run(fn_static, out_static, expert_base)
    assert torch.isfinite(out_static).all()
    for tile_idx, live_rows in enumerate(counts):
        row_start = tile_idx * 128
        assert out_static[row_start : row_start + live_rows].ne(0).any()
        if live_rows < 128:
            assert out_static[row_start + live_rows : row_start + 128].eq(0).all()

    # Multi-replay work stealing with poisoned p1_task_head reset each launch.
    for _ in range(3):
        p2_head.zero_()
        p1_head.fill_(54321)
        _run(fn_dyn, out_dyn, expert_base)
        assert p1_head.item() == 0
        assert torch.equal(out_static.view(torch.uint16), out_dyn.view(torch.uint16))

    # Empty launch (task_tail == 0): p1_task_head resets to 0 and p2_head stays 0.
    empty_base = torch.zeros((E + 1,), dtype=torch.int32, device=device)
    p2_head.zero_()
    p1_head.fill_(8765)
    _run(fn_dyn, out_dyn, empty_base)
    assert p1_head.item() == 0
    assert p2_head.item() == 0
    assert out_dyn.eq(0).all()


@pytest.mark.parametrize(
    "input_format,route_planner,deterministic,tile_m,m,top_k,expert_count,counts,inactive_routes",
    [
        pytest.param(
            "mxfp8",
            "triton",
            False,
            128,
            384,
            1,
            6,
            (16, 32, 48, 64, 96, 110),
            12,
            id="mxfp8-triton-m128",
        ),
        pytest.param(
            "bf16",
            "triton",
            False,
            16,
            64,
            1,
            4,
            (1, 15, 16, 17),
            6,
            id="bf16-triton-m16",
        ),
        pytest.param(
            "bf16",
            "internal",
            True,
            128,
            160,
            2,
            4,
            (16, 48, 65, 96),
            12,
            id="bf16-internal-m128",
        ),
    ],
)
def test_w4a8_m128_poisoned_scratch_replay(
    input_format: str,
    route_planner: str,
    deterministic: bool,
    tile_m: int,
    m: int,
    top_k: int,
    expert_count: int,
    counts: tuple[int, ...],
    inactive_routes: int,
):
    """Supported route-planner paths reset poisoned scratch counters across replays."""
    device = require_b12x()
    k, n = 512, 576
    experts, *_ = _build_experts(expert_count, k, n, device, seed=730)
    gen = torch.Generator(device=device).manual_seed(731)
    x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16, device=device) * 0.25
    prequant = input_format == "mxfp8"
    a_vals, a_scales = _quantize_mxfp8(x) if prequant else (None, None)

    def _sample_weights(route_ids: torch.Tensor) -> torch.Tensor:
        if top_k == 1:
            raw = torch.rand((m, 1), generator=gen, device=device) * 0.8 + 0.1
        else:
            raw = torch.softmax(
                torch.randn((m, top_k), generator=gen, device=device), dim=-1
            )
        return torch.where(route_ids >= 0, raw, torch.zeros_like(raw))

    ids = _make_skewed_routes(
        m,
        top_k,
        expert_count,
        counts=counts,
        inactive_routes=inactive_routes,
        seed=732,
        device=device,
    )
    weights = _sample_weights(ids)
    out = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=m, top_k=top_k, input_format=input_format
        ),
        routing=fused_moe.RoutingSpec(deterministic_output=deterministic),
        override=MoeDecodeConfig(
            backend="dynamic",
            route_planner=route_planner,
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
        ),
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    box = {}

    def _prep(state):
        scratch = [
            torch.full((spec.nbytes,), 0x55, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        bind_kwargs = dict(a=a_vals, a_scales=a_scales) if prequant else dict(a=x)
        binding = state.bind(
            **bind_kwargs,
            topk_ids=ids,
            topk_weights=weights,
            output=out,
            scratch=scratch,
            input_scales_static=True,
        )
        box["scratch"] = scratch
        box["run"] = lambda: state.run(binding)
        return PreparedCall(run=box["run"])

    session.prepare(
        (
            plan.request(
                name=f"{input_format}_{route_planner}_m{tile_m}", prepare_call=_prep
            ),
        )
    )
    try:
        for step in range(3):
            for buf in box["scratch"]:
                buf.fill_(0x55)
            out.fill_(float("nan"))
            if step == 1:
                ids.fill_(-1)
                weights.zero_()
            else:
                ids.copy_(
                    _make_skewed_routes(
                        m,
                        top_k,
                        expert_count,
                        counts=counts,
                        inactive_routes=inactive_routes,
                        seed=732 + step,
                        device=device,
                    )
                )
                weights.copy_(_sample_weights(ids))
            ref = _run_moe(
                experts,
                x_bf16=None if prequant else x,
                a_vals=a_vals if prequant else None,
                a_scales=a_scales if prequant else None,
                topk_ids=ids,
                topk_weights=weights,
                tile_m=64,
                route_planner="internal",
                deterministic=True,
            )
            box["run"]()
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
    finally:
        session.close()
