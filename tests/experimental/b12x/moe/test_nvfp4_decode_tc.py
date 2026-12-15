"""Accuracy, chunking, autotune, graph-replay, and direct-pool tests for NVFP4 decode TC MoE."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x._lib.compiler import compile_cache_info
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    compile_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_nbytes,
    nvfp4_decode_tc_supported,
)
from b12x.moe.fused_moe import MoeDecodeConfig
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
from ..conftest import require_b12x


@contextmanager
def _prepare_nvfp4_binding(
    *,
    a: torch.Tensor,
    experts: object,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    decode_config: MoeDecodeConfig | None = None,
    autotune: bool = False,
    fast_math: bool = True,
):
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=int(a.shape[0]),
            top_k=int(topk_ids.shape[1]),
        ),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=None,
        ),
        invocation=FrozenMapping({"fast_math": bool(fast_math)}),
    )

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            fast_math=bool(fast_math),
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(
        name="nvfp4-tc-test",
        prepare_call=prepare_call,
        benchmark_call=prepare_call if autotune else None,
    )
    selected = None
    if decode_config is not None:
        scalar_plans = getattr(declaration, "children", None) or (declaration,)
        selected = {p: decode_config for p in scalar_plans}
    session = PreparationSession(device=a.device, autotune=autotune, compile_workers=2)
    result = session.prepare((request,), selected_configs=selected)
    prepared_state = require_prepared(request.plan, "moe.decode")
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in prepared_state.scratch.scratch_specs()
    )
    try:
        yield (
            fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                fast_math=bool(fast_math),
            ),
            prepared_state,
        )
    finally:
        torch.cuda.synchronize(a.device)
        result.close()
        session.close()


def _make_nvfp4_weights(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    *,
    seed: int = 17,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w1_s = swizzle_block_scale(
        (
            torch.empty(
                (num_experts, 2 * intermediate_size, hidden_size // 16),
                dtype=torch.float32,
                device=device,
            ).uniform_(0.25, 1.5, generator=gen)
        ).to(torch.float8_e4m3fn)
    )
    w2_s = swizzle_block_scale(
        (
            torch.empty(
                (num_experts, hidden_size, intermediate_size // 16),
                dtype=torch.float32,
                device=device,
            ).uniform_(0.25, 1.5, generator=gen)
        ).to(torch.float8_e4m3fn)
    )
    a1_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    a2_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    w1_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    w2_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    return w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@pytest.mark.parametrize("m", [1, 2, 6, 12, 24])
@pytest.mark.parametrize("w13_layout", ["w13", "w31"])
def test_fused_moe_nvfp4_decode_tc_parity_and_inactive_rows(
    m: int, w13_layout: str
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 32, 2560, 640, 10
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
        w13_layout=w13_layout,
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=101 + m
    )
    torch.manual_seed(202 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
        w13_layout=w13_layout,
    )

    if m >= 12:
        topk_ids = (
            torch.arange(top_k, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(m, top_k)
            .contiguous()
        )
    else:
        topk_ids = torch.randint(
            0, num_experts, (m, top_k), dtype=torch.int32, device=device
        )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    live_m = m - 1 if m > 1 else m
    if live_m < m:
        topk_ids[live_m:] = -1
        topk_weights[live_m:] = 0.0

    out_ref = torch.full((m, hidden_size), 7.0, dtype=torch.bfloat16, device=device)
    out_tc = torch.full((m, hidden_size), 7.0, dtype=torch.bfloat16, device=device)

    with (
        _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=(
                MoeDecodeConfig(
                    backend="micro",
                    route_planner="internal",
                    max_active_clusters=None,
                    nvfp4_decode_tc=False,
                )
                if m <= 8
                else MoeDecodeConfig(
                    backend="dynamic",
                    route_planner="internal",
                    max_active_clusters=None,
                    dynamic_tile_m=16,
                    dynamic_route_mode="grouped",
                    nvfp4_decode_tc=False,
                )
            ),
        ) as (b_ref, ref_state),
        _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_tc,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
            ),
        ) as (b_tc, tc_state),
    ):
        assert ref_state.config.nvfp4_decode_tc is False
        assert tc_state.config.nvfp4_decode_tc is True
        fused_moe.run(binding=b_ref)
        fused_moe.run(binding=b_tc)
        torch.cuda.synchronize()

        assert _cos(out_tc[:live_m], out_ref[:live_m]) >= 0.9999
        if live_m < m:
            assert float(out_tc[live_m:].abs().max().item()) == 0.0

        # Verify CUDA graph replay with frozen kernel resolution.
        misses_before = compile_cache_info()["compile_misses"]
        with kernel_resolution_guard("nvfp4_decode_tc graph replay"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = fused_moe.run(binding=b_tc)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
        assert compile_cache_info()["compile_misses"] == misses_before
        assert _cos(captured[:live_m], out_ref[:live_m]) >= 0.9999
        del graph


def test_nvfp4_decode_tc_direct_pool_and_zero_active_experts() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 24, 2560, 640, 10, 6
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=303
    )
    torch.manual_seed(404)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    with _prepare_nvfp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            nvfp4_decode_tc=True,
        ),
    ) as (b_ref, _):
        fused_moe.run(binding=b_ref)

    compile_nvfp4_decode_tc(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        fast_math=True,
        use_slot_map=True,
        device_ordinal=0,
    )
    scratch_bytes = nvfp4_decode_tc_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    out_pool = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        topk_ids,
        topk_weights,
        pool,
        active_count,
        active_global,
        perm,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_pool,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
    )
    torch.cuda.synchronize()
    assert _cos(out_pool, out_ref) >= 0.99998

    # Dry-run with active_count == 0 and negative sentinel slots (capture safety).
    out_zero = torch.full((m, hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    zero_count = torch.tensor([0], dtype=torch.int32, device=device)
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        torch.zeros_like(topk_ids),
        torch.zeros_like(topk_weights),
        pool,
        zero_count,
        bad_slots,
        bad_slots,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_zero,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
    )
    torch.cuda.synchronize()
    assert float(out_zero.abs().max().item()) == 0.0


def test_nvfp4_decode_tc_direct_pool_m1_fast_path_and_fast_math_flag() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 24, 2560, 640, 10, 1
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=313
    )
    torch.manual_seed(414)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1, off_w2 = 0, b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    # Distinct experts per slot for m == 1, with two masked trailing routes.
    chosen = torch.randperm(num_experts, device=device)[:top_k].to(torch.int32)
    topk_ids = chosen.unsqueeze(0).clone()
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    topk_ids[0, -2:] = -1
    topk_weights[0, -2:] = 0.0

    scratch_bytes = nvfp4_decode_tc_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)

    for fast_math in (True, False):
        out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        with _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
            ),
            fast_math=fast_math,
        ) as (b_ref, _):
            fused_moe.run(binding=b_ref)

        out_pool = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        torch.ops.b12x.nvfp4_decode_tc_direct_pool(
            x,
            topk_ids,
            topk_weights,
            pool,
            active_count,
            active_global,
            perm,
            a1_gs,
            w1_alpha,
            a2_gs,
            w2_alpha,
            scratch,
            out_pool,
            num_experts,
            intermediate_size,
            slab_bytes,
            off_w1,
            off_w2,
            off_w1s,
            off_w2s,
            "w13",
            1.0e38,
            False,
            fast_math,
        )
        torch.cuda.synchronize()
        assert _cos(out_pool, out_ref) >= 0.99998

    # Dry-run with active_count == 0 and negative sentinel slots on m == 1.
    out_zero = torch.full((m, hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    zero_count = torch.tensor([0], dtype=torch.int32, device=device)
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        torch.zeros_like(topk_ids),
        torch.zeros_like(topk_weights),
        pool,
        zero_count,
        bad_slots,
        bad_slots,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_zero,
        num_experts,
        intermediate_size,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert float(out_zero.abs().max().item()) == 0.0


@pytest.mark.parametrize("m", [1, 6])
def test_nvfp4_decode_tc_selected_by_autotune(m: int) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 64, 2560, 640, 10
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=505 + m
    )
    torch.manual_seed(606 + m)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_nvfp4_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out,
        autotune=True,
    ) as (binding, state):
        assert state.config.nvfp4_decode_tc is True
        fused_moe.run(binding=binding)
        torch.cuda.synchronize()
        assert int(torch.count_nonzero(out).item()) > 0


def test_nvfp4_decode_tc_csf_inline_scales_gating() -> None:
    from dataclasses import replace

    from b12x.moe.fused_moe._tuning import (
        TUNING,
        _nvfp4_decode_tc_query_supported,
    )
    from tests.experimental.b12x.preparation.test_precision_choices import (
        DEVICE,
        _nvfp4_query,
    )

    base_query = replace(
        _nvfp4_query(),
        num_tokens=4,
        routed_rows=16,
        hidden_size=2560,
        intermediate_size=640,
        csf_inline_scales=False,
    )
    csf_query = replace(base_query, csf_inline_scales=True)

    assert _nvfp4_decode_tc_query_supported(base_query, DEVICE) is True
    assert _nvfp4_decode_tc_query_supported(csf_query, DEVICE) is True

    tc_expanded = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=False,
    )
    tc_inline = replace(tc_expanded, csf_inline_scales=True)

    # Both expanded and inline CSF nvfp4_decode_tc configs are eligible when
    # compressed CSF planes are prepared.
    assert (
        TUNING.configure(csf_query, device=DEVICE, override=tc_expanded).pinned
        == tc_expanded
    )
    assert (
        TUNING.configure(csf_query, device=DEVICE, override=tc_inline).pinned
        == tc_inline
    )
    assert any(
        cfg.nvfp4_decode_tc and cfg.csf_inline_scales
        for _, cfg in TUNING.eligible_plan(csf_query, DEVICE).candidates
    )
    # Inline CSF is rejected when compressed planes are not prepared.
    with pytest.raises(ValueError, match="prepared compressed planes"):
        TUNING.configure(base_query, device=DEVICE, override=tc_inline)
    assert not any(
        cfg.nvfp4_decode_tc and cfg.csf_inline_scales
        for _, cfg in TUNING.eligible_plan(base_query, DEVICE).candidates
    )
    # Unversioned (inference_mode) CSF storage excludes nvfp4_decode_tc inline CSF
    # so autotune/torch.compile never selects a candidate that fails graph capture.
    unver_query = replace(csf_query, csf_inline_scales_versioned=False)
    assert not any(
        cfg.nvfp4_decode_tc and cfg.csf_inline_scales
        for _, cfg in TUNING.eligible_plan(unver_query, DEVICE).candidates
    )
    assert any(
        cfg.nvfp4_decode_tc and not cfg.csf_inline_scales
        for _, cfg in TUNING.eligible_plan(unver_query, DEVICE).candidates
    )
    with pytest.raises(ValueError, match="prepared compressed planes"):
        TUNING.configure(unver_query, device=DEVICE, override=tc_inline)
    # Legacy micro (nvfp4_decode_tc=False) still rejects inline CSF scales.
    legacy_inline = replace(tc_inline, nvfp4_decode_tc=False)
    with pytest.raises(ValueError, match="prepared compressed planes"):
        TUNING.configure(csf_query, device=DEVICE, override=legacy_inline)
    # SM100 rejects nvfp4_decode_tc with or without inline CSF scales.
    sm100 = replace(DEVICE, compute_capability=(10, 0))
    assert _nvfp4_decode_tc_query_supported(csf_query, sm100) is False
    with pytest.raises(ValueError, match="nvfp4_decode_tc"):
        TUNING.configure(csf_query, device=sm100, override=tc_inline)
    # Direct-pool slot-map mode accepts inline CSF scales with dedicated scale planes.
    dp_csf_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
            max_tokens=4,
            hidden_size=2560,
            intermediate_size=640,
            top_k=4,
            num_experts=8,
            csf_inline_scales=True,
        ),
        device=torch.device("cpu"),
    )
    assert dp_csf_plan.query.csf_inline_scales is True


def test_nvfp4_decode_tc_direct_pool_plan_contract_registers_jobs_and_scratch() -> None:
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs

    invocation = fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=8,
        hidden_size=2560,
        intermediate_size=640,
        top_k=10,
        num_experts=32,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        w13_layout="w13",
        fast_math=True,
    )
    plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        invocation, device=torch.device("cpu")
    )
    assert isinstance(plan, Plan)
    assert plan.component_id == "moe.nvfp4_decode_tc_direct_pool"

    jobs = plan_compile_jobs(plan, {}, None)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == CompileJob.DEVICE_ORDINAL

    specs = plan.scratch_specs()
    assert len(specs) == 1
    assert specs[0].name == "nvfp4_decode_tc_direct_pool"
    assert specs[0].dtype == torch.uint8
    assert specs[0].nbytes == nvfp4_decode_tc_scratch_nbytes(8, 2560, 640, 10)

    limited_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
            max_tokens=8,
            hidden_size=2560,
            intermediate_size=640,
            top_k=10,
            num_experts=32,
            swiglu_limit=7.0,
        ),
        device=torch.device("cpu"),
    )
    assert limited_plan.query.swiglu_limit == 7.0
    with pytest.raises(ValueError, match="swiglu_limit"):
        fused_moe.plan_nvfp4_decode_tc_direct_pool(
            fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
                max_tokens=8,
                hidden_size=2560,
                intermediate_size=640,
                top_k=10,
                num_experts=32,
                swiglu_limit=float("nan"),
            ),
            device=torch.device("cpu"),
        )


def test_nvfp4_decode_tc_validates_rank_bf16_dtype_and_contiguity() -> None:
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _Nvfp4DecodeTcBundle,
        launch_nvfp4_decode_tc,
    )
    from b12x.moe.fused_moe._preparation import _Nvfp4DecodeTcDirectPoolState

    m, k, inter, top_k, num_experts = 2, 256, 128, 4, 8
    a_ok = torch.zeros((m, k), dtype=torch.bfloat16)
    ids_ok = torch.zeros((m, top_k), dtype=torch.int32)
    wts_ok = torch.ones((m, top_k), dtype=torch.float32)
    out_ok = torch.zeros((m, k), dtype=torch.bfloat16)
    dummy = torch.zeros((16,), dtype=torch.uint8)
    gscale = torch.ones((num_experts,), dtype=torch.float32)
    scratch = torch.empty(
        (nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),), dtype=torch.uint8
    )
    bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
    )

    def _call_launch(*, a=a_ok, ids=ids_ok, wts=wts_ok, out=out_ok):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=dummy,
            w1s_base=dummy,
            w2_base=dummy,
            w2s_base=dummy,
            w1_alphas=gscale,
            w2_alphas=gscale,
            a1_gscale=gscale,
            a2_gscale=gscale,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            compiled=bundle,
        )

    # 1D inputs raise ValueError (not IndexError), both directly and via direct-pool state.
    with pytest.raises(ValueError, match="2D tensors"):
        _call_launch(a=torch.zeros((k,), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="2D tensors"):
        _call_launch(ids=torch.zeros((top_k,), dtype=torch.int32))

    # Non-BF16 a or output raises TypeError instead of writing OOB / corrupting bytes.
    for bad_dtype in (torch.float16, torch.float32, torch.uint8):
        with pytest.raises(TypeError, match="bfloat16"):
            _call_launch(a=torch.zeros((m, k), dtype=bad_dtype))
        with pytest.raises(TypeError, match="bfloat16"):
            _call_launch(out=torch.zeros((m, k), dtype=bad_dtype))

    # Non-contiguous inputs/outputs raise ValueError.
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(a=torch.zeros((k, m), dtype=torch.bfloat16).t())
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(ids=torch.zeros((top_k, m), dtype=torch.int32).t())
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(wts=torch.ones((top_k, m), dtype=torch.float32).t())
    with pytest.raises(ValueError, match="contiguous"):
        _call_launch(out=torch.zeros((k, m), dtype=torch.bfloat16).t())

    # Direct-pool state forwards 1D/dtype/contiguity validation without pre-ndim IndexError.
    query = fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=m,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
    ).query()
    state = _Nvfp4DecodeTcDirectPoolState(
        query=query, compiled=bundle, device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="2D tensors"):
        state.run(
            a=torch.zeros((k,), dtype=torch.bfloat16),
            local_ids=ids_ok,
            local_weights=wts_ok,
            device_pool=dummy,
            active_count=torch.tensor([num_experts], dtype=torch.int32),
            active_expert_ids=torch.arange(num_experts, dtype=torch.int32),
            gather_src_slots=torch.arange(num_experts, dtype=torch.int32),
            a1_gscale=gscale,
            w1_alphas=gscale,
            a2_gscale=gscale,
            w2_alphas=gscale,
            scratch=scratch,
            output=out_ok,
            slab_bytes=4096,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
        )
    with pytest.raises(TypeError, match="bfloat16"):
        state.run(
            a=a_ok,
            local_ids=ids_ok,
            local_weights=wts_ok,
            device_pool=dummy,
            active_count=torch.tensor([num_experts], dtype=torch.int32),
            active_expert_ids=torch.arange(num_experts, dtype=torch.int32),
            gather_src_slots=torch.arange(num_experts, dtype=torch.int32),
            a1_gscale=gscale,
            w1_alphas=gscale,
            a2_gscale=gscale,
            w2_alphas=gscale,
            scratch=scratch,
            output=torch.zeros((m, k), dtype=torch.float32),
            slab_bytes=4096,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
        )


def test_fused_moe_nvfp4_decode_tc_sub_capacity_canary() -> None:
    """Plan at M=8 and execute at m=1..4, 8 without OOB zeroing, OOB reads, or scratch overflow."""
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 32, 2560, 640, 10
    plan_m = 8
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=plan_m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=707
    )
    torch.manual_seed(808)
    x_full = (
        torch.randn((plan_m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    )
    experts = prepare_tp_moe_fp4_experts(
        a=x_full,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )
    topk_ids_full = torch.randint(
        0, num_experts, (plan_m, top_k), dtype=torch.int32, device=device
    )
    topk_weights_full = torch.softmax(
        torch.randn((plan_m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    runtime_counts = (1, 2, 3, 4, plan_m)
    # Precompute non-TC reference outputs before freezing the TC session.
    sub_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    ref_outputs: dict[int, torch.Tensor] = {}
    for runtime_m in runtime_counts:
        x_sub = x_full[:runtime_m].contiguous().clone()
        ids_sub = topk_ids_full[:runtime_m].contiguous().clone()
        wts_sub = topk_weights_full[:runtime_m].contiguous().clone()
        sub_inputs[runtime_m] = (x_sub, ids_sub, wts_sub)
        out_ref = torch.empty(
            (runtime_m, hidden_size), dtype=torch.bfloat16, device=device
        )
        with _prepare_nvfp4_binding(
            a=x_sub,
            experts=experts,
            topk_weights=wts_sub,
            topk_ids=ids_sub,
            output=out_ref,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=False,
            ),
        ) as (b_ref, ref_state):
            assert ref_state.config.nvfp4_decode_tc is False
            fused_moe.run(binding=b_ref)
            torch.cuda.synchronize(device)
        ref_outputs[runtime_m] = out_ref

    tc_cfg = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        nvfp4_decode_tc=True,
    )
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=plan_m, top_k=top_k),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=None,
        ),
        invocation=FrozenMapping({"fast_math": True}),
    )
    out_prime = torch.empty((plan_m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        binding = state.bind(
            scratch=scratch,
            a=x_full,
            experts=experts,
            topk_weights=topk_weights_full,
            topk_ids=topk_ids_full,
            output=out_prime,
            fast_math=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(name="nvfp4-tc-subcap", prepare_call=prepare_call)
    scalar_plans = getattr(declaration, "children", None) or (declaration,)
    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (request,), selected_configs={p: tc_cfg for p in scalar_plans}
    )
    try:
        prepared_state = require_prepared(request.plan, "moe.decode")
        assert prepared_state.config.nvfp4_decode_tc is True
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in prepared_state.scratch.scratch_specs()
        )
        session.freeze()

        for runtime_m in runtime_counts:
            x_sub, ids_sub, wts_sub = sub_inputs[runtime_m]
            out_ref = ref_outputs[runtime_m]

            # 1) Sentinel-tail buffer proves zero writes beyond runtime_m rows.
            guard_out = torch.full(
                (plan_m + 4, hidden_size), 42.0, dtype=torch.bfloat16, device=device
            )
            binding_guard = fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=x_sub,
                experts=experts,
                topk_weights=wts_sub,
                topk_ids=ids_sub,
                output=guard_out[:runtime_m],
                fast_math=True,
            )
            # 2) Exact-size output buffer so memcheck catches any OOB write past runtime_m.
            tight_out = torch.full(
                (runtime_m, hidden_size), 42.0, dtype=torch.bfloat16, device=device
            )
            binding_tight = fused_moe.bind(
                request.plan,
                scratch=scratch,
                a=x_sub,
                experts=experts,
                topk_weights=wts_sub,
                topk_ids=ids_sub,
                output=tight_out,
                fast_math=True,
            )
            with kernel_resolution_guard("nvfp4_decode_tc sub-capacity"):
                fused_moe.run(binding=binding_guard)
                fused_moe.run(binding=binding_tight)
            torch.cuda.synchronize(device)

            assert torch.equal(
                guard_out[runtime_m:],
                torch.full_like(guard_out[runtime_m:], 42.0),
            ), f"OOB write detected past runtime_m={runtime_m} (plan_m={plan_m})"
            assert _cos(guard_out[:runtime_m], out_ref) >= 0.9999
            assert _cos(tight_out, out_ref) >= 0.9999
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


def test_nvfp4_decode_tc_direct_pool_plan_session_sub_capacity_and_graph_replay() -> (
    None
):
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, plan_m = 24, 2560, 640, 10, 8
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=plan_m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=909
    )
    torch.manual_seed(1010)
    x_full = (
        torch.randn((plan_m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    )
    experts = prepare_tp_moe_fp4_experts(
        a=x_full,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
    )

    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1, off_w2 = 0, b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool[s, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool[s, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )

    topk_ids_full = torch.randint(
        0, num_experts, (plan_m, top_k), dtype=torch.int32, device=device
    )
    topk_weights_full = torch.softmax(
        torch.randn((plan_m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)

    runtime_counts = (1, 3, plan_m)
    sub_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    ref_outputs: dict[int, torch.Tensor] = {}
    for runtime_m in runtime_counts:
        x_sub = x_full[:runtime_m].contiguous().clone()
        ids_sub = topk_ids_full[:runtime_m].contiguous().clone()
        wts_sub = topk_weights_full[:runtime_m].contiguous().clone()
        sub_inputs[runtime_m] = (x_sub, ids_sub, wts_sub)
        out_ref = torch.empty(
            (runtime_m, hidden_size), dtype=torch.bfloat16, device=device
        )
        with _prepare_nvfp4_binding(
            a=x_sub,
            experts=experts,
            topk_weights=wts_sub,
            topk_ids=ids_sub,
            output=out_ref,
            decode_config=None,
        ) as (b_ref, _):
            fused_moe.run(binding=b_ref)
            torch.cuda.synchronize(device)
        ref_outputs[runtime_m] = out_ref

    invocation = fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=plan_m,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        w13_layout="w13",
        fast_math=True,
    )
    dp_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(invocation, device=device)

    out_prime = torch.empty((plan_m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        return PreparedCall(
            run=lambda: state.run(
                a=x_full,
                local_ids=topk_ids_full,
                local_weights=topk_weights_full,
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_prime,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=off_w1s,
                off_w2s=off_w2s,
            ),
            owners=(scratch,),
        )

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (dp_plan.request(name="nvfp4-direct-pool", prepare_call=prepare_call),)
    )
    try:
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        session.freeze()

        misses_before = compile_cache_info()["compile_misses"]
        for runtime_m in runtime_counts:
            x_sub, ids_sub, wts_sub = sub_inputs[runtime_m]
            out_ref = ref_outputs[runtime_m]

            guard_out = torch.full(
                (plan_m + 2, hidden_size), 42.0, dtype=torch.bfloat16, device=device
            )
            with kernel_resolution_guard("nvfp4_decode_tc direct_pool prepared"):
                fused_moe.run_nvfp4_decode_tc_direct_pool(
                    dp_plan,
                    a=x_sub,
                    local_ids=ids_sub,
                    local_weights=wts_sub,
                    device_pool=pool,
                    active_count=active_count,
                    active_expert_ids=active_global,
                    gather_src_slots=perm,
                    a1_gscale=a1_gs,
                    w1_alphas=w1_alpha,
                    a2_gscale=a2_gs,
                    w2_alphas=w2_alpha,
                    scratch=scratch,
                    output=guard_out[:runtime_m],
                    slab_bytes=slab_bytes,
                    off_w1=off_w1,
                    off_w2=off_w2,
                    off_w1s=off_w1s,
                    off_w2s=off_w2s,
                )
            torch.cuda.synchronize(device)
            assert torch.equal(
                guard_out[runtime_m:],
                torch.full_like(guard_out[runtime_m:], 42.0),
            )
            assert _cos(guard_out[:runtime_m], out_ref) >= 0.9999

        # Reject runtime tokens exceeding planned capacity.
        with pytest.raises(ValueError, match="exceeds planned capacity"):
            fused_moe.run_nvfp4_decode_tc_direct_pool(
                dp_plan,
                a=torch.zeros(
                    (plan_m + 1, hidden_size), dtype=torch.bfloat16, device=device
                ),
                local_ids=torch.zeros(
                    (plan_m + 1, top_k), dtype=torch.int32, device=device
                ),
                local_weights=torch.zeros(
                    (plan_m + 1, top_k), dtype=torch.float32, device=device
                ),
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=torch.empty(
                    (plan_m + 1, hidden_size), dtype=torch.bfloat16, device=device
                ),
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=off_w1s,
                off_w2s=off_w2s,
            )

        # Capture and replay custom op at sub-capacity m=3 with frozen kernel resolution.
        m_cap = 3
        x_cap, ids_cap, wts_cap = sub_inputs[m_cap]
        out_cap = torch.full(
            (m_cap, hidden_size), 42.0, dtype=torch.bfloat16, device=device
        )
        out_cap_ref = ref_outputs[m_cap]

        with kernel_resolution_guard("nvfp4_decode_tc direct_pool graph replay"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.ops.b12x.prepared_nvfp4_decode_tc_direct_pool(
                    x_cap,
                    ids_cap,
                    wts_cap,
                    pool,
                    active_count,
                    active_global,
                    perm,
                    a1_gs,
                    w1_alpha,
                    a2_gs,
                    w2_alpha,
                    scratch,
                    out_cap,
                    slab_bytes,
                    off_w1,
                    off_w2,
                    off_w1s,
                    off_w2s,
                    dp_plan.handle,
                )
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize(device)
        assert compile_cache_info()["compile_misses"] == misses_before
        assert _cos(out_cap, out_cap_ref) >= 0.9999
        del graph
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


def test_nvfp4_decode_tc_direct_pool_plan_csf_inline_scales_and_graph_replay() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, plan_m = 16, 2560, 640, 8, 8
    if not fused_moe.nvfp4_decode_tc_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=plan_m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip(
            "SM120+ NVFP4 decode TC direct-pool not supported for this geometry"
        )

    from .test_nvfp4_csf import compress_fixture

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=1919
    )
    w1_s = _inject_csf_exception_regimes(w1_s, 2 * intermediate_size, hidden_size // 16)
    w2_s = _inject_csf_exception_regimes(w2_s, hidden_size, intermediate_size // 16)

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    packed = fused_moe.PackedWeights(
        w13=w1_fp4.clone(),
        w2=w2_fp4.clone(),
        w13_block_scales=w1_s.clone(),
        w2_block_scales=w2_s.clone(),
        w13_global_scales=w1_alpha.clone(),
        w2_global_scales=w2_alpha.clone(),
        input_scale=a1_gs.clone(),
        intermediate_scale=a2_gs.clone(),
        immutable_input_scales=True,
    )
    exp_native = fused_moe.prepare_weights(plan=weight_plan, weights=packed)
    w1s_csf_plane = compress_fixture(w1_s, 2 * intermediate_size, hidden_size // 16)
    w2s_csf_plane = compress_fixture(w2_s, hidden_size, intermediate_size // 16)
    compressed = fused_moe.Nvfp4CsfWeights(
        packed=fused_moe.PackedWeights(
            w13=w1_fp4.clone(),
            w2=w2_fp4.clone(),
            w13_block_scales=torch.empty_like(w1_s),
            w2_block_scales=torch.empty_like(w2_s),
            w13_global_scales=w1_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
            input_scale=a1_gs.clone(),
            intermediate_scale=a2_gs.clone(),
            immutable_input_scales=True,
        ),
        w13_scales=w1s_csf_plane,
        w2_scales=w2s_csf_plane,
    )
    exp_csf = fused_moe.prepare_weights(plan=weight_plan, weights=compressed)
    w1s_csf_storage = exp_csf._impl.nvfp4_csf.first.scales.storage
    w2s_csf_storage = exp_csf._impl.nvfp4_csf.second.scales.storage

    # Weight-only direct-pool slabs (no uncompressed block scales in pool slabs).
    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + 4095) // 4096) * 4096
    pool_slots = num_experts + 4
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    off_w1, off_w2 = 0, b_w1
    for e in range(num_experts):
        s = int(perm[e].item())
        pool[s, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool[s, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))

    torch.manual_seed(2020)
    x_full = (
        torch.randn((plan_m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    )
    topk_ids_full = torch.randint(
        0, num_experts, (plan_m, top_k), dtype=torch.int32, device=device
    )
    topk_weights_full = torch.softmax(
        torch.randn((plan_m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)

    out_ref = torch.empty((plan_m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_nvfp4_binding(
        a=x_full,
        experts=exp_native,
        topk_weights=topk_weights_full,
        topk_ids=topk_ids_full,
        output=out_ref,
        decode_config=None,
    ) as (b_ref, _):
        fused_moe.run(binding=b_ref)
        torch.cuda.synchronize(device)

    dp_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        fused_moe.Nvfp4DecodeTcDirectPoolInvocation(
            max_tokens=plan_m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            csf_inline_scales=True,
            fast_math=True,
        ),
        device=device,
    )
    out_prime = torch.empty((plan_m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        return PreparedCall(
            run=lambda: state.run(
                a=x_full,
                local_ids=topk_ids_full,
                local_weights=topk_weights_full,
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_prime,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=0,
                off_w2s=0,
                w1s_csf=w1s_csf_storage,
                w2s_csf=w2s_csf_storage,
            ),
            owners=(scratch,),
        )

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (dp_plan.request(name="nvfp4-direct-pool-csf", prepare_call=prepare_call),)
    )
    try:
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        session.freeze()

        # Missing CSF planes must be rejected.
        with pytest.raises(ValueError, match="w1s_csf and w2s_csf"):
            fused_moe.run_nvfp4_decode_tc_direct_pool(
                dp_plan,
                a=x_full,
                local_ids=topk_ids_full,
                local_weights=topk_weights_full,
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_prime,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=0,
                off_w2s=0,
            )

        # Aliasing CSF scale planes to device_pool must be rejected.
        with pytest.raises(ValueError, match="separate from weight slab storage"):
            fused_moe.run_nvfp4_decode_tc_direct_pool(
                dp_plan,
                a=x_full,
                local_ids=topk_ids_full,
                local_weights=topk_weights_full,
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_prime,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=0,
                off_w2s=0,
                w1s_csf=pool,
                w2s_csf=w2s_csf_storage,
            )

        out_eager = torch.full(
            (plan_m, hidden_size), 7.0, dtype=torch.bfloat16, device=device
        )
        misses_before = compile_cache_info()["compile_misses"]
        with kernel_resolution_guard("nvfp4_decode_tc direct_pool csf eager"):
            fused_moe.run_nvfp4_decode_tc_direct_pool(
                dp_plan,
                a=x_full,
                local_ids=topk_ids_full,
                local_weights=topk_weights_full,
                device_pool=pool,
                active_count=active_count,
                active_expert_ids=active_global,
                gather_src_slots=perm,
                a1_gscale=a1_gs,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_eager,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=0,
                off_w2s=0,
                w1s_csf=w1s_csf_storage,
                w2s_csf=w2s_csf_storage,
            )
        torch.cuda.synchronize(device)
        assert _cos(out_eager, out_ref) >= 0.9999

        out_graph = torch.full(
            (plan_m, hidden_size), 11.0, dtype=torch.bfloat16, device=device
        )
        with kernel_resolution_guard("nvfp4_decode_tc direct_pool csf graph"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.ops.b12x.prepared_nvfp4_decode_tc_direct_pool(
                    x_full,
                    topk_ids_full,
                    topk_weights_full,
                    pool,
                    active_count,
                    active_global,
                    perm,
                    a1_gs,
                    w1_alpha,
                    a2_gs,
                    w2_alpha,
                    scratch,
                    out_graph,
                    slab_bytes,
                    off_w1,
                    off_w2,
                    0,
                    0,
                    dp_plan.handle,
                    w1s_csf_storage,
                    w2s_csf_storage,
                    True,
                )
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize(device)
        assert compile_cache_info()["compile_misses"] == misses_before
        assert _cos(out_graph, out_ref) >= 0.9999
        del graph
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


def test_nvfp4_decode_tc_bundle_pickle_and_copy_roundtrip():
    import copy
    import pickle

    from b12x.moe._shared.kernels.nvfp4_decode_tc import _Nvfp4DecodeTcBundle

    bundle = _Nvfp4DecodeTcBundle(
        ("k_route", "k_fc1", "k_fc2", "k_epilogue"),
        max_m=128,
        top_k=8,
        k=2560,
        inter=512,
    )
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(bundle, protocol=protocol))
        assert isinstance(restored, _Nvfp4DecodeTcBundle)
        assert tuple(restored) == ("k_route", "k_fc1", "k_fc2", "k_epilogue")
        assert (restored.max_m, restored.top_k, restored.k, restored.inter) == (
            128,
            8,
            2560,
            512,
        )

    for copied in (copy.copy(bundle), copy.deepcopy(bundle)):
        assert isinstance(copied, _Nvfp4DecodeTcBundle)
        assert tuple(copied) == ("k_route", "k_fc1", "k_fc2", "k_epilogue")
        assert (copied.max_m, copied.top_k, copied.k, copied.inter) == (
            128,
            8,
            2560,
            512,
        )

    # Full 16-field metadata round-trip with alternating booleans (catching field swaps)
    # and backwards-compatible legacy 5-arg restore defaults.
    from b12x.moe._shared.kernels.nvfp4_decode_tc import _restore_nvfp4_decode_tc_bundle

    def _attrs(b):
        return (
            b.max_m,
            b.top_k,
            b.k,
            b.inter,
            b.num_experts,
            b.ids_dtype,
            b.weights_dtype,
            b.w13_layout,
            b.per_expert_a1,
            b.per_expert_a2,
            b.swiglu_limit,
            b.swiglu_clamp_after_silu,
            b.fast_math,
            b.use_slot_map,
            b.csf_inline_scales,
            b.device_ordinal,
        )

    variants = [
        (
            _Nvfp4DecodeTcBundle(
                ("k_route", "k_fc1", "k_fc2", "k_epilogue"),
                max_m=25,
                top_k=8,
                k=2048,
                inter=512,
                num_experts=64,
                ids_dtype=torch.int32,
                weights_dtype=torch.bfloat16,
                w13_layout="w31",
                per_expert_a1=False,
                per_expert_a2=True,
                swiglu_limit=7.0,
                swiglu_clamp_after_silu=True,
                fast_math=False,
                use_slot_map=False,
                csf_inline_scales=True,
                device_ordinal=1,
            ),
            (
                25,
                8,
                2048,
                512,
                64,
                torch.int32,
                torch.bfloat16,
                "w31",
                False,
                True,
                7.0,
                True,
                False,
                False,
                True,
                1,
            ),
        ),
        (
            _Nvfp4DecodeTcBundle(
                ("k_route", "k_fc1", "k_fc2", "k_epilogue"),
                max_m=16,
                top_k=10,
                k=2560,
                inter=640,
                num_experts=512,
                ids_dtype=torch.int64,
                weights_dtype=torch.float32,
                w13_layout="w13",
                per_expert_a1=True,
                per_expert_a2=False,
                swiglu_limit=None,
                swiglu_clamp_after_silu=False,
                fast_math=True,
                use_slot_map=True,
                csf_inline_scales=False,
                device_ordinal=0,
            ),
            (
                16,
                10,
                2560,
                640,
                512,
                torch.int64,
                torch.float32,
                "w13",
                True,
                False,
                None,
                False,
                True,
                True,
                False,
                0,
            ),
        ),
    ]
    for variant, expected_attrs in variants:
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(variant, protocol=protocol))
            assert isinstance(restored, _Nvfp4DecodeTcBundle)
            assert tuple(restored) == ("k_route", "k_fc1", "k_fc2", "k_epilogue")
            assert _attrs(restored) == expected_attrs

        for copied in (copy.copy(variant), copy.deepcopy(variant)):
            assert isinstance(copied, _Nvfp4DecodeTcBundle)
            assert _attrs(copied) == expected_attrs

    legacy = _restore_nvfp4_decode_tc_bundle(
        ("k_route", "k_fc1", "k_fc2", "k_epilogue"), 128, 8, 2560, 512
    )
    assert _attrs(legacy) == (
        128,
        8,
        2560,
        512,
        1,
        None,
        None,
        "w13",
        True,
        True,
        None,
        False,
        False,
        False,
        False,
        None,
    )


def _make_csf_inline_cpu_fixture():
    from types import SimpleNamespace

    from b12x._lib.quant.csf_blocks import BlockStorageLayout
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _Nvfp4DecodeTcBundle,
        nvfp4_decode_tc_scratch_nbytes,
    )

    m, k, inter, top_k, num_experts = 2, 256, 128, 2, 4
    layout13 = BlockStorageLayout(
        2 * inter, k // 16, num_experts, "nvfp4", group_records=True
    )
    layout2 = BlockStorageLayout(
        k, inter // 16, num_experts, "nvfp4", group_records=True
    )
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    ids = torch.zeros((m, top_k), dtype=torch.int32)
    wts = torch.ones((m, top_k), dtype=torch.float32)
    w1 = torch.zeros((num_experts, 2 * inter, k // 2), dtype=torch.uint8)
    w2 = torch.zeros((num_experts, k, inter // 2), dtype=torch.uint8)
    ones = torch.ones((num_experts,), dtype=torch.float32)
    scratch = torch.zeros(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k), dtype=torch.uint8
    )
    out = torch.zeros((m, k), dtype=torch.bfloat16)
    tiny_buf = torch.zeros(16, dtype=torch.uint8)
    valid_zero_13 = torch.zeros(layout13.source_records, dtype=torch.uint8)
    valid_zero_13[:8].view(torch.int64).fill_(layout13.source_records)
    valid_zero_2 = torch.zeros(layout2.source_records, dtype=torch.uint8)
    valid_zero_2[:8].view(torch.int64).fill_(layout2.source_records)
    good_plane = SimpleNamespace(
        destination=0,
        native_codes=True,
        group_record_bytes=3,
        sections=1,
        quantization="nvfp4",
        rows=2 * inter,
        columns=k // 16,
        num_experts=num_experts,
        storage=valid_zero_13,
    )
    good_plane_2 = SimpleNamespace(
        destination=0,
        native_codes=True,
        group_record_bytes=3,
        sections=1,
        quantization="nvfp4",
        rows=k,
        columns=inter // 16,
        num_experts=num_experts,
        storage=valid_zero_2,
    )
    expanded_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout="w13",
        csf_inline_scales=False,
    )
    csf_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout="w13",
        csf_inline_scales=True,
    )
    return SimpleNamespace(
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        layout13=layout13,
        layout2=layout2,
        a=a,
        ids=ids,
        wts=wts,
        w1=w1,
        w2=w2,
        ones=ones,
        scratch=scratch,
        out=out,
        tiny_buf=tiny_buf,
        valid_zero_13=valid_zero_13,
        valid_zero_2=valid_zero_2,
        good_plane=good_plane,
        good_plane_2=good_plane_2,
        expanded_bundle=expanded_bundle,
        csf_bundle=csf_bundle,
    )


def test_nvfp4_decode_tc_csf_storage_and_header_bounds() -> None:
    from b12x._lib.quant.csf_blocks import BlockStorageLayout
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        validate_nvfp4_decode_tc_csf_storage,
    )

    fx = _make_csf_inline_cpu_fixture()
    k, inter, num_experts = fx.k, fx.inter, fx.num_experts
    layout13, layout2 = fx.layout13, fx.layout2
    # Valid 0-exception and 1-exception CSF buffers pass header + extent validation.
    valid_zero_13 = fx.valid_zero_13
    validate_nvfp4_decode_tc_csf_storage(
        valid_zero_13,
        rows=2 * inter,
        columns=k // 16,
        num_experts=num_experts,
        device=torch.device("cpu"),
        name="w1s_base",
    )
    valid_one_13 = torch.zeros(layout13.source_records + 3, dtype=torch.uint8)
    valid_one_13[:8].view(torch.int64).fill_(layout13.source_records + 2)
    validate_nvfp4_decode_tc_csf_storage(
        valid_one_13,
        rows=2 * inter,
        columns=k // 16,
        num_experts=num_experts,
        device=torch.device("cpu"),
        name="w1s_base",
    )
    valid_zero_2 = torch.zeros(layout2.source_records, dtype=torch.uint8)
    valid_zero_2[:8].view(torch.int64).fill_(layout2.source_records)

    # Truncating a 1-exception plane right at source_records or at value_offset
    # (full position array present, missing only the 1-byte value) must fail closed.
    for trunc_len in (layout13.source_records, layout13.source_records + 2):
        truncated_13 = valid_one_13[:trunc_len].clone()
        with pytest.raises(ValueError, match="truncated"):
            validate_nvfp4_decode_tc_csf_storage(
                truncated_13,
                rows=2 * inter,
                columns=k // 16,
                num_experts=num_experts,
                device=torch.device("cpu"),
                name="w1s_base",
            )

    # Invalid value_offset (< source_records or odd delta) must fail closed.
    for bad_val_off in (layout13.source_records - 2, layout13.source_records + 1):
        bad_hdr_13 = valid_zero_13.clone()
        bad_hdr_13[:8].view(torch.int64).fill_(bad_val_off)
        with pytest.raises(ValueError, match="invalid value_offset"):
            validate_nvfp4_decode_tc_csf_storage(
                bad_hdr_13,
                rows=2 * inter,
                columns=k // 16,
                num_experts=num_experts,
                device=torch.device("cpu"),
                name="w1s_base",
            )

    # Declared record_count >= 2^31 must fail closed to keep Uint32 index math wrap-free.
    huge_hdr_13 = valid_zero_13.clone()
    huge_hdr_13[:8].view(torch.int64).fill_(layout13.source_records + 2 * (1 << 31))
    with pytest.raises(ValueError, match=r"exceeding 2\^31 - 1"):
        validate_nvfp4_decode_tc_csf_storage(
            huge_hdr_13,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )

    # Forged 0-record plane with a nonempty group interval must fail closed.
    forged_empty_13 = valid_zero_13.clone()
    forged_empty_13[layout13.offsets + 2 : layout13.offsets + 4].view(
        torch.int16
    ).fill_(1)
    with pytest.raises(ValueError, match="out-of-bounds or non-monotonic"):
        validate_nvfp4_decode_tc_csf_storage(
            forged_empty_13,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )

    # Non-monotonic group bounds (first_rel > end_rel) must fail closed.
    non_mono_13 = torch.zeros(layout13.source_records + 6, dtype=torch.uint8)
    non_mono_13[:8].view(torch.int64).fill_(layout13.source_records + 4)
    non_mono_13[layout13.offsets : layout13.offsets + 4].view(torch.int16).copy_(
        torch.tensor([2, 1], dtype=torch.int16)
    )
    with pytest.raises(ValueError, match="out-of-bounds or non-monotonic"):
        validate_nvfp4_decode_tc_csf_storage(
            non_mono_13,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )

    # High-bit page_bases (>= 2^31) must fail closed even on empty groups.
    for bad_origin in (0x80000000, 0xFFFFFFFF):
        bad_page_13 = valid_zero_13.clone()
        bad_page_13[layout13.page_bases : layout13.page_bases + 4].view(
            torch.uint32
        ).fill_(bad_origin)
        with pytest.raises(ValueError, match="out-of-bounds or non-monotonic"):
            validate_nvfp4_decode_tc_csf_storage(
                bad_page_13,
                rows=2 * inter,
                columns=k // 16,
                num_experts=num_experts,
                device=torch.device("cpu"),
                name="w1s_base",
            )

    # Out-of-bounds exception position (>= 512) must fail closed ahead of SMEM scatter.
    bad_pos_13 = valid_one_13.clone()
    bad_pos_13[layout13.source_records : layout13.source_records + 2].view(
        torch.uint16
    ).fill_(512)
    with pytest.raises(ValueError, match="out-of-bounds exception position"):
        validate_nvfp4_decode_tc_csf_storage(
            bad_pos_13,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )

    # Multi-page (groups=64, pages=2) bounds check validates page > 0 offsets cleanly.
    mp_layout = BlockStorageLayout(512, 64, 2, "nvfp4", group_records=True)
    assert mp_layout.pages == 2
    mp_buf = torch.zeros(mp_layout.source_records + 6, dtype=torch.uint8)
    mp_buf[:8].view(torch.int64).fill_(mp_layout.source_records + 4)
    # Expert 1, page 1: origin=1, first group on page 1 (prefix slots 33..34) = [0, 1] -> 1+1 <= 2.
    mp_pb = (
        mp_buf[mp_layout.page_bases : mp_layout.page_bases + 2 * mp_layout.pages * 4]
        .view(torch.uint32)
        .reshape(2, mp_layout.pages)
    )
    mp_off = (
        mp_buf[mp_layout.offsets : mp_layout.offsets + 2 * mp_layout.prefixes * 2]
        .view(torch.uint16)
        .reshape(2, mp_layout.prefixes)
    )
    mp_pb[1, 1] = 1
    mp_off[1, 33] = 0
    mp_off[1, 34:] = 1
    validate_nvfp4_decode_tc_csf_storage(
        mp_buf,
        rows=512,
        columns=64,
        num_experts=2,
        device=torch.device("cpu"),
        name="mp",
    )
    # Pushing page-1 suffix to 2 keeps prefixes monotonic while making origin + end_rel = 3 > 2 -> fail closed.
    mp_off[1, 34:] = 2
    with pytest.raises(ValueError, match="out-of-bounds or non-monotonic"):
        validate_nvfp4_decode_tc_csf_storage(
            mp_buf,
            rows=512,
            columns=64,
            num_experts=2,
            device=torch.device("cpu"),
            name="mp",
        )


def test_nvfp4_decode_tc_csf_plane_and_capture_contracts() -> None:
    from types import SimpleNamespace

    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc_mod
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _Nvfp4DecodeTcBundle,
        launch_nvfp4_decode_tc,
        validate_nvfp4_decode_tc_csf_plane,
        validate_nvfp4_decode_tc_csf_storage,
    )
    from b12x.moe.fused_moe._impl import TPMoEFP4Binding

    fx = _make_csf_inline_cpu_fixture()
    m, k, inter, top_k, num_experts = fx.m, fx.k, fx.inter, fx.top_k, fx.num_experts
    layout13 = fx.layout13
    a, ids, wts, w1, w2, ones = fx.a, fx.ids, fx.wts, fx.w1, fx.w2, fx.ones
    scratch, out, tiny_buf = fx.scratch, fx.out, fx.tiny_buf
    valid_zero_13, valid_zero_2 = fx.valid_zero_13, fx.valid_zero_2
    # Plane contract helper enforces metadata + tensor storage and rejects bad descriptors.
    good_plane = fx.good_plane
    assert (
        validate_nvfp4_decode_tc_csf_plane(
            good_plane,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )
        is valid_zero_13
    )
    bad_dest_plane = SimpleNamespace(**{**good_plane.__dict__, "destination": 1})
    with pytest.raises(ValueError, match="destination=0"):
        validate_nvfp4_decode_tc_csf_plane(
            bad_dest_plane,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )
    bad_storage_plane = SimpleNamespace(**{**good_plane.__dict__, "storage": None})
    with pytest.raises(TypeError, match="Tensor storage"):
        validate_nvfp4_decode_tc_csf_plane(
            bad_storage_plane,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )
    assert (
        TPMoEFP4Binding.__dataclass_fields__["csf_inline_scales_validated"].default
        is False
    )

    # Wrong dtype, non-contiguous, and unaligned buffers must fail closed.
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_decode_tc_csf_storage(
            valid_zero_13.view(torch.int8),
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )
    unaligned_parent = torch.zeros(layout13.source_records + 16, dtype=torch.uint8)
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_decode_tc_csf_storage(
            unaligned_parent[1 : 1 + layout13.source_records],
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )
    non_contig = torch.zeros(layout13.source_records * 2, dtype=torch.uint8)[::2]
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_nvfp4_decode_tc_csf_storage(
            non_contig,
            rows=2 * inter,
            columns=k // 16,
            num_experts=num_experts,
            device=torch.device("cpu"),
            name="w1s_base",
        )

    expanded_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout="w13",
        csf_inline_scales=False,
    )
    with pytest.raises(ValueError, match="csf_inline_scales"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=expanded_bundle,
        )

    csf_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout="w13",
        csf_inline_scales=True,
    )
    with pytest.raises(ValueError, match="w13_layout"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            w13_layout="w31",
            csf_inline_scales=True,
            compiled=csf_bundle,
        )

    wrong_experts_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts + 1,
        w13_layout="w13",
        csf_inline_scales=True,
    )
    with pytest.raises(ValueError, match="num_experts"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=wrong_experts_bundle,
        )

    for off_kwargs in ({"off_w1s": 16}, {"off_w2s": 16}):
        with pytest.raises(ValueError, match="zero scale base offsets"):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                csf_inline_scales=True,
                compiled=csf_bundle,
                **off_kwargs,
            )

    with pytest.raises(ValueError, match="at least"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=tiny_buf,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )

    truncated_13 = torch.zeros(layout13.source_records + 2, dtype=torch.uint8)
    truncated_13[:8].view(torch.int64).fill_(layout13.source_records + 2)
    truncated_13[8:16].view(torch.int64).fill_(1)
    with pytest.raises(ValueError, match="truncated"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=truncated_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )

    with pytest.raises(ValueError, match="use_slot_map"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            gather_src_slots=torch.zeros(num_experts, dtype=torch.int32),
            csf_inline_scales=True,
            compiled=csf_bundle,
        )
    # Slot-map mode with separate resident CSF planes passes host validation
    # (reaching the CUDA-device check on this CPU fixture) while still enforcing
    # zero scale offsets, CSF header bounds, and fail-closed graph capture.
    slot_active_count = torch.tensor([num_experts], dtype=torch.int32)
    slot_active_ids = torch.arange(num_experts, dtype=torch.int32)
    slot_gather = torch.arange(num_experts, dtype=torch.int32)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            active_count=slot_active_count,
            active_expert_ids=slot_active_ids,
            gather_src_slots=slot_gather,
            csf_inline_scales=True,
            compiled=None,
        )
    for off_kwargs in ({"off_w1s": 16}, {"off_w2s": 16}):
        with pytest.raises(ValueError, match="zero scale base offsets"):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                active_count=slot_active_count,
                active_expert_ids=slot_active_ids,
                gather_src_slots=slot_gather,
                csf_inline_scales=True,
                compiled=None,
                **off_kwargs,
            )
    with pytest.raises(ValueError, match="truncated"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=truncated_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            active_count=slot_active_count,
            active_expert_ids=slot_active_ids,
            gather_src_slots=slot_gather,
            csf_inline_scales=True,
            compiled=None,
        )

    # b12x::nvfp4_decode_tc_direct_pool must validate CSF pairing and default
    # fail-closed (csf_scales_validated=False) for headers and graph capture.
    b_w1 = 2 * inter * (k // 2)
    b_w2 = k * (inter // 2)
    slab_bytes = ((b_w1 + b_w2 + 4095) // 4096) * 4096
    pool_cpu = torch.zeros((num_experts, slab_bytes), dtype=torch.uint8)
    for bad_pair in ((valid_zero_13, None), (None, valid_zero_2)):
        with pytest.raises(ValueError, match="both be provided or both omitted"):
            torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                a,
                ids,
                wts,
                pool_cpu,
                slot_active_count,
                slot_active_ids,
                slot_gather,
                ones,
                ones,
                ones,
                ones,
                scratch,
                out,
                num_experts,
                inter,
                slab_bytes,
                0,
                b_w1,
                0,
                0,
                "w13",
                1.0e38,
                False,
                True,
                bad_pair[0],
                bad_pair[1],
            )
    with pytest.raises(ValueError, match="truncated"):
        torch.ops.b12x.nvfp4_decode_tc_direct_pool(
            a,
            ids,
            wts,
            pool_cpu,
            slot_active_count,
            slot_active_ids,
            slot_gather,
            ones,
            ones,
            ones,
            ones,
            scratch,
            out,
            num_experts,
            inter,
            slab_bytes,
            0,
            b_w1,
            0,
            0,
            "w13",
            1.0e38,
            False,
            True,
            truncated_13,
            valid_zero_2,
        )
    orig_cap_dp = tc_mod._is_cuda_stream_capturing
    try:
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        with pytest.raises(
            ValueError, match="must be validated before CUDA graph capture"
        ):
            torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                a,
                ids,
                wts,
                pool_cpu,
                slot_active_count,
                slot_active_ids,
                slot_gather,
                ones,
                ones,
                ones,
                ones,
                scratch,
                out,
                num_experts,
                inter,
                slab_bytes,
                0,
                b_w1,
                0,
                0,
                "w13",
                1.0e38,
                False,
                True,
                valid_zero_13,
                valid_zero_2,
            )
    finally:
        tc_mod._is_cuda_stream_capturing = orig_cap_dp

    # Launching unvalidated inline CSF scales during CUDA graph capture must fail closed.
    orig_cap = tc_mod._is_cuda_stream_capturing
    try:
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        with pytest.raises(
            ValueError, match="must be validated before CUDA graph capture"
        ):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                csf_inline_scales=True,
                csf_scales_validated=False,
                compiled=csf_bundle,
            )
    finally:
        tc_mod._is_cuda_stream_capturing = orig_cap

    # Metadata-free compiled tuples must be rejected for both expanded and inline modes.
    for inline_flag in (False, True):
        with pytest.raises(TypeError, match="compile_nvfp4_decode_tc"):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                csf_inline_scales=inline_flag,
                compiled=tuple(csf_bundle),
            )


def test_nvfp4_decode_tc_geometry_scale_and_bundle_validation() -> None:
    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc_mod
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _Nvfp4DecodeTcBundle,
        launch_nvfp4_decode_tc,
        nvfp4_decode_tc_supported,
    )

    fx = _make_csf_inline_cpu_fixture()
    m, k, inter, top_k, num_experts = fx.m, fx.k, fx.inter, fx.top_k, fx.num_experts
    a, ids, wts, w1, w2, ones = fx.a, fx.ids, fx.wts, fx.w1, fx.w2, fx.ones
    scratch, out = fx.scratch, fx.out
    valid_zero_13, valid_zero_2 = fx.valid_zero_13, fx.valid_zero_2
    expanded_bundle, csf_bundle = fx.expanded_bundle, fx.csf_bundle
    assert nvfp4_decode_tc_supported(
        k=2048, inter=512, m=8, top_k=8, csf_inline_scales=True
    )
    assert nvfp4_decode_tc_supported(
        k=2560, inter=640, m=8, top_k=10, csf_inline_scales=True
    )
    assert nvfp4_decode_tc_supported(
        k=2560, inter=640, m=32, top_k=10, csf_inline_scales=True
    )
    assert nvfp4_decode_tc_supported(
        k=2560, inter=640, m=320, top_k=8, csf_inline_scales=True
    )
    assert not nvfp4_decode_tc_supported(
        k=2560, inter=640, m=321, top_k=8, csf_inline_scales=True
    )
    assert not nvfp4_decode_tc_supported(
        k=2560, inter=640, m=8, top_k=10, split_fc1_scales=True, csf_inline_scales=True
    )
    assert not nvfp4_decode_tc_supported(
        k=16640, inter=128, m=1, top_k=1, csf_inline_scales=True
    )
    assert nvfp4_decode_tc_supported(
        k=16384, inter=128, m=1, top_k=1, csf_inline_scales=True
    )

    # Direct inline CSF compile and launch must reject unaligned geometries (e.g., inter=192 or k=128).
    from b12x.moe._shared.kernels.nvfp4_decode_tc import compile_nvfp4_decode_tc

    for bad_k, bad_inter in ((256, 192), (128, 128), (384, 128), (16640, 128)):
        with pytest.raises(ValueError, match="16384|k % 256 == 0"):
            compile_nvfp4_decode_tc(
                m=m,
                k=bad_k,
                inter=bad_inter,
                top_k=top_k,
                num_experts=num_experts,
                csf_inline_scales=True,
                device_ordinal=0,
            )
        bad_a = torch.zeros((m, bad_k), dtype=torch.bfloat16)
        bad_out = torch.zeros((m, bad_k), dtype=torch.bfloat16)
        bad_bundle = _Nvfp4DecodeTcBundle(
            (None, None, None, None),
            max_m=m,
            top_k=top_k,
            k=bad_k,
            inter=bad_inter,
            num_experts=num_experts,
            w13_layout="w13",
            csf_inline_scales=True,
        )
        with pytest.raises(ValueError, match="16384|k % 256 == 0"):
            launch_nvfp4_decode_tc(
                a=bad_a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=bad_out,
                num_experts=num_experts,
                inter=bad_inter,
                csf_inline_scales=True,
                compiled=bad_bundle,
            )

    # Compiled bundle per_expert_a1/per_expert_a2 and scale lengths must be enforced before launch.
    scalar_one = torch.ones((1,), dtype=torch.float32)
    short_scales = torch.ones((num_experts - 1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="per_expert_a1"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=scalar_one,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )
    with pytest.raises(ValueError, match="per_expert_a2"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=scalar_one,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )
    scalar_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout="w13",
        per_expert_a1=False,
        per_expert_a2=False,
        csf_inline_scales=True,
    )
    with pytest.raises(ValueError, match="per_expert_a1"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=scalar_one,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=scalar_bundle,
        )
    with pytest.raises(ValueError, match="a2_gscale"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=short_scales,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )
    with pytest.raises(ValueError, match="w1_alphas/w2_alphas"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=short_scales,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )

    # Zero-stride expanded scalar views and non-FP32 scale tensors must fail closed.
    expanded_scalar = torch.ones((1,), dtype=torch.float32).expand(num_experts)
    for kw in (
        {"a1_gscale": expanded_scalar},
        {"a2_gscale": expanded_scalar},
        {"w1_alphas": expanded_scalar},
        {"w2_alphas": expanded_scalar},
    ):
        params = dict(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )
        params.update(kw)
        with pytest.raises(ValueError, match="contiguous"):
            launch_nvfp4_decode_tc(**params)
    with pytest.raises(TypeError, match="float32"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones.to(torch.bfloat16),
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )

    # Expanded bundles must also enforce num_experts compatibility, and both modes
    # must enforce swiglu_limit, swiglu_clamp_after_silu, and fast_math compatibility.
    wrong_exp_dense = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts + 4,
        w13_layout="w13",
        csf_inline_scales=False,
    )
    with pytest.raises(ValueError, match="num_experts"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=False,
            compiled=wrong_exp_dense,
        )
    for bad_kw, pat in (
        ({"swiglu_limit": 7.0}, "swiglu_limit"),
        ({"swiglu_clamp_after_silu": True}, "swiglu_clamp_after_silu"),
        ({"fast_math": True}, "fast_math"),
    ):
        with pytest.raises(ValueError, match=pat):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                csf_inline_scales=True,
                compiled=csf_bundle,
                **bad_kw,
            )

    # Expanded mode must also reject unaligned/oversized geometry (k=384, k=16640) at compile and launch.
    for bad_exp_k in (384, 16640):
        with pytest.raises(ValueError, match="16384|k % 256 == 0"):
            compile_nvfp4_decode_tc(
                m=m,
                k=bad_exp_k,
                inter=inter,
                top_k=top_k,
                num_experts=num_experts,
                csf_inline_scales=False,
                device_ordinal=0,
            )
        with pytest.raises(ValueError, match="16384|k % 256 == 0"):
            launch_nvfp4_decode_tc(
                a=torch.zeros((m, bad_exp_k), dtype=torch.bfloat16),
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=torch.zeros((m, bad_exp_k), dtype=torch.bfloat16),
                num_experts=num_experts,
                inter=inter,
                csf_inline_scales=False,
            )

    # Oversized routed rows (> 2560) and role-swapped routing dtypes must fail closed.
    with pytest.raises(ValueError, match="<= 2560"):
        compile_nvfp4_decode_tc(
            m=257,
            k=k,
            inter=inter,
            top_k=10,
            num_experts=num_experts,
            csf_inline_scales=True,
            device_ordinal=0,
        )
    with pytest.raises(ValueError, match="<= 2560"):
        launch_nvfp4_decode_tc(
            a=torch.zeros((257, k), dtype=torch.bfloat16),
            topk_ids=torch.zeros((257, 10), dtype=torch.int32),
            topk_weights=torch.ones((257, 10), dtype=torch.float32),
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=torch.zeros((257, k), dtype=torch.bfloat16),
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
        )
    with pytest.raises(TypeError, match="int32 or int64 topk_ids"):
        compile_nvfp4_decode_tc(
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            ids_dtype=torch.float32,
            csf_inline_scales=True,
            device_ordinal=0,
        )
    with pytest.raises(TypeError, match="float32 or bfloat16 topk_weights"):
        compile_nvfp4_decode_tc(
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            weights_dtype=torch.int32,
            csf_inline_scales=True,
            device_ordinal=0,
        )
    with pytest.raises(TypeError, match="int32 or int64 topk_ids"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=torch.zeros((m, top_k), dtype=torch.float32),
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
        )
    with pytest.raises(TypeError, match="float32 or bfloat16 topk_weights"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=torch.ones((m, top_k), dtype=torch.int32),
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
        )

    # _csf_default_config must handle an inline-eligible micro decode-TC config with
    # dynamic_tile_m=None without raising TypeError on dynamic_tile_m * num_experts.
    from b12x.moe.fused_moe._tuning import (
        MoeDecodeConfig,
        MoeDecodeQuery,
        _csf_default_config,
        _csf_inline_eligible,
    )

    q_micro_tc = MoeDecodeQuery(
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=16,
        hidden_size=256,
        intermediate_size=128,
        top_k=1,
        num_tokens=16,
        routed_rows=16,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=None,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("w13",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({"dynamic_tile_mn": (16, 128)}),
        csf_inline_scales=True,
        csf_inline_scales_versioned=True,
    )
    cfg_micro_tc = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=False,
    )
    from dataclasses import replace

    from b12x.moe.fused_moe._tuning import _validate_query
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")
    _validate_query(q_micro_tc, sm120)
    _validate_query(replace(q_micro_tc, csf_inline_scales_versioned=False), sm120)
    for bad_versioned in (1, "true", None):
        with pytest.raises(
            TypeError, match="csf_inline_scales_versioned must be boolean"
        ):
            _validate_query(
                replace(q_micro_tc, csf_inline_scales_versioned=bad_versioned),
                sm120,
            )

    assert _csf_inline_eligible(q_micro_tc, cfg_micro_tc) is True
    res_cfg = _csf_default_config(q_micro_tc, cfg_micro_tc, sm120)
    assert res_cfg.csf_inline_scales is False


def test_nvfp4_decode_tc_buffer_alignment_and_slot_map_validation() -> None:
    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc_mod
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _Nvfp4DecodeTcBundle,
        launch_nvfp4_decode_tc,
    )

    fx = _make_csf_inline_cpu_fixture()
    m, k, inter, top_k, num_experts = fx.m, fx.k, fx.inter, fx.top_k, fx.num_experts
    a, ids, wts, w1, w2, ones = fx.a, fx.ids, fx.wts, fx.w1, fx.w2, fx.ones
    scratch, out = fx.scratch, fx.out
    valid_zero_13, valid_zero_2 = fx.valid_zero_13, fx.valid_zero_2
    csf_bundle = fx.csf_bundle
    # Non-contiguous (zero-stride expanded) and unaligned scratch views must fail closed.
    req_scratch = nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k)
    expanded_scratch = torch.zeros((1,), dtype=torch.uint8).expand(req_scratch)
    unaligned_scratch = torch.zeros((req_scratch + 16,), dtype=torch.uint8)[
        1 : 1 + req_scratch
    ]
    for bad_scratch in (expanded_scratch, unaligned_scratch):
        with pytest.raises(ValueError, match="16-byte aligned and contiguous"):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1,
                w1s_base=valid_zero_13,
                w2_base=w2,
                w2s_base=valid_zero_2,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=bad_scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                csf_inline_scales=True,
                compiled=csf_bundle,
            )

    # Shifted, undersized, unaligned, or non-contiguous weight buffers must fail closed.
    w1_flat_bytes = w1.nbytes
    unaligned_w1 = torch.zeros((w1_flat_bytes + 32,), dtype=torch.uint8)[
        16 : 16 + w1_flat_bytes
    ]
    short_w1 = torch.zeros((w1_flat_bytes - 32,), dtype=torch.uint8)
    noncontig_w1 = torch.zeros((1,), dtype=torch.uint8).expand(w1_flat_bytes)
    for bad_w_kw, pat in (
        ({"w1_base": unaligned_w1}, "32-byte aligned"),
        ({"w1_base": short_w1}, "requires at least"),
        ({"w1_base": noncontig_w1}, "contiguous w1_base"),
        ({"off_w1": 16}, "32-byte aligned"),
        ({"off_w1": 32}, "requires at least"),
        (
            {"w2_base": torch.zeros((w2.nbytes - 32,), dtype=torch.uint8)},
            "requires at least",
        ),
        ({"off_w2": 32}, "requires at least"),
        # Effective address (base+1)+31 is 32-byte aligned, but raw data_ptr is not 16-byte aligned.
        (
            {
                "w1_base": torch.zeros((w1_flat_bytes + 64,), dtype=torch.uint8)[
                    1 : 1 + w1_flat_bytes + 32
                ],
                "off_w1": 31,
            },
            "16-byte aligned w1_base",
        ),
    ):
        params = dict(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )
        params.update(bad_w_kw)
        with pytest.raises(ValueError, match=pat):
            launch_nvfp4_decode_tc(**params)

    # Indirect slot-map mode must NOT perform blocking D2H .item() syncs on eager launches,
    # while still validating zero-sync metadata (dtype, contiguity, alignment, nonempty active_count, slab bounds).
    class _NoHostSyncTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def item(self):
            raise AssertionError(
                "blocking host .item() sync on hot slot-map launch path"
            )

        def tolist(self):
            raise AssertionError(
                "blocking host .tolist() sync on hot slot-map launch path"
            )

        def cpu(self):
            raise AssertionError(
                "blocking host .cpu() sync on hot slot-map launch path"
            )

        def numpy(self, *, force=False):
            raise AssertionError(
                "blocking host .numpy() sync on hot slot-map launch path"
            )

        def __bool__(self):
            raise AssertionError(
                "blocking host bool() sync on hot slot-map launch path"
            )

        def __int__(self):
            raise AssertionError("blocking host int() sync on hot slot-map launch path")

    b_w1 = 2 * inter * (k // 2)
    b_w2 = k * (inter // 2)
    b_w1s = 2 * inter * (k // 16)
    b_w2s = k * (inter // 16)
    slab = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    one_slot_pool = torch.zeros((1, slab), dtype=torch.uint8)
    slot_bundle = _Nvfp4DecodeTcBundle(
        (None, None, None, None),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout="w13",
        use_slot_map=True,
        csf_inline_scales=False,
    )
    # Reaches the CUDA device check without ever reading active_count / slot / expert values on host.
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=one_slot_pool,
            w1s_base=one_slot_pool,
            w2_base=one_slot_pool,
            w2s_base=one_slot_pool,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            off_w1=0,
            off_w2=b_w1,
            off_w1s=b_w1 + b_w2,
            off_w2s=b_w1 + b_w2 + b_w1s,
            w1_expert_stride=slab,
            w2_expert_stride=slab,
            w1s_expert_stride=slab,
            w2s_expert_stride=slab,
            active_count=_NoHostSyncTensor(torch.tensor([2], dtype=torch.int32)),
            active_expert_ids=_NoHostSyncTensor(
                torch.tensor([0, 1], dtype=torch.int32)
            ),
            gather_src_slots=_NoHostSyncTensor(torch.tensor([0, 1], dtype=torch.int32)),
            csf_inline_scales=False,
            compiled=slot_bundle,
        )
    # Slot-map metadata must be contiguous 4-byte aligned int32 with nonempty active_count,
    # even during CUDA graph capture.
    orig_cap_sm = tc_mod._is_cuda_stream_capturing
    try:
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        base_sm = dict(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=one_slot_pool,
            w1s_base=one_slot_pool,
            w2_base=one_slot_pool,
            w2s_base=one_slot_pool,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            off_w1=0,
            off_w2=b_w1,
            off_w1s=b_w1 + b_w2,
            off_w2s=b_w1 + b_w2 + b_w1s,
            w1_expert_stride=slab,
            w2_expert_stride=slab,
            w1s_expert_stride=slab,
            w2s_expert_stride=slab,
            active_count=torch.tensor([1], dtype=torch.int32),
            active_expert_ids=torch.tensor([0], dtype=torch.int32),
            gather_src_slots=torch.tensor([0], dtype=torch.int32),
            csf_inline_scales=False,
            compiled=slot_bundle,
        )
        with pytest.raises(TypeError, match="int32 gather_src_slots"):
            launch_nvfp4_decode_tc(
                **{
                    **base_sm,
                    "gather_src_slots": torch.tensor([1.0], dtype=torch.float32),
                }
            )
        with pytest.raises(ValueError, match="contiguous gather_src_slots"):
            launch_nvfp4_decode_tc(
                **{
                    **base_sm,
                    "gather_src_slots": torch.zeros((4,), dtype=torch.int32)[::2],
                }
            )
        with pytest.raises(ValueError, match="active_count must be nonempty"):
            launch_nvfp4_decode_tc(
                **{**base_sm, "active_count": torch.empty((0,), dtype=torch.int32)}
            )
    finally:
        tc_mod._is_cuda_stream_capturing = orig_cap_sm

    # Valid nonempty CPU operands must fail closed before CUDA submission.
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1,
            w1s_base=valid_zero_13,
            w2_base=w2,
            w2s_base=valid_zero_2,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            csf_inline_scales=True,
            compiled=csf_bundle,
        )

    # m == 0 returns output cleanly without launching kernels.
    out_empty = torch.empty((0, k), dtype=torch.bfloat16)
    res_empty = launch_nvfp4_decode_tc(
        a=torch.empty((0, k), dtype=torch.bfloat16),
        topk_ids=torch.empty((0, top_k), dtype=torch.int32),
        topk_weights=torch.empty((0, top_k), dtype=torch.float32),
        w1_base=w1,
        w1s_base=valid_zero_13,
        w2_base=w2,
        w2s_base=valid_zero_2,
        w1_alphas=ones,
        w2_alphas=ones,
        a1_gscale=ones,
        a2_gscale=ones,
        scratch=scratch,
        output=out_empty,
        num_experts=num_experts,
        inter=inter,
        csf_inline_scales=True,
        compiled=csf_bundle,
    )
    assert res_empty is out_empty


def test_nvfp4_decode_tc_csf_validation_cache_lifecycle() -> None:
    from types import SimpleNamespace

    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc_mod
    from b12x.moe.fused_moe._preparation import (
        _CsfPlaneSnapshot,
        _CsfValidationCacheEntry,
    )

    fx = _make_csf_inline_cpu_fixture()
    k, inter, num_experts = fx.k, fx.inter, fx.num_experts
    layout13 = fx.layout13
    valid_zero_13, valid_zero_2 = fx.valid_zero_13, fx.valid_zero_2
    good_plane, good_plane_2 = fx.good_plane, fx.good_plane_2
    # Full validation-cache lifecycle: hit, mutate -> capture miss -> out-of-capture rebind
    # refreshes snapshot -> subsequent capture succeeds; inference_mode storage never crashes
    # and never populates the version cache.
    from b12x.moe.fused_moe._preparation import _validate_or_reuse_csf_inline_planes

    cache: list[_CsfValidationCacheEntry] = []
    assert _validate_or_reuse_csf_inline_planes(
        cache,
        good_plane,
        good_plane_2,
        k=k,
        n=inter,
        num_experts=num_experts,
        device=torch.device("cpu"),
    )
    assert len(cache) == 1
    orig_cap2 = tc_mod._is_cuda_stream_capturing
    try:
        # Unchanged planes hit the cache even during CUDA graph capture.
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        assert _validate_or_reuse_csf_inline_planes(
            cache,
            good_plane,
            good_plane_2,
            k=k,
            n=inter,
            num_experts=num_experts,
            device=torch.device("cpu"),
        )
        # Version-tracked in-place mutation invalidates the cache -> capture fails closed (False).
        valid_zero_13[layout13.bases] = valid_zero_13[layout13.bases] ^ 1
        assert not _validate_or_reuse_csf_inline_planes(
            cache,
            good_plane,
            good_plane_2,
            k=k,
            n=inter,
            num_experts=num_experts,
            device=torch.device("cpu"),
        )
        # Rebinding outside capture revalidates and refreshes the cached snapshot.
        tc_mod._is_cuda_stream_capturing = lambda _dev: False
        assert _validate_or_reuse_csf_inline_planes(
            cache,
            good_plane,
            good_plane_2,
            k=k,
            n=inter,
            num_experts=num_experts,
            device=torch.device("cpu"),
        )
        # Subsequent capture-time bind hits the refreshed snapshot and succeeds.
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        assert _validate_or_reuse_csf_inline_planes(
            cache,
            good_plane,
            good_plane_2,
            k=k,
            n=inter,
            num_experts=num_experts,
            device=torch.device("cpu"),
        )
        valid_zero_13[layout13.bases] = valid_zero_13[layout13.bases] ^ 1

        # Inference-mode storage has no version counter: validates cleanly outside capture
        # without raising RuntimeError, does not populate the version cache, and fails closed
        # if bound fresh during capture.
        with torch.inference_mode():
            inf_13 = valid_zero_13.clone()
            inf_2 = valid_zero_2.clone()
        assert inf_13.is_inference()
        inf_plane_13 = SimpleNamespace(**{**good_plane.__dict__, "storage": inf_13})
        inf_plane_2 = SimpleNamespace(**{**good_plane_2.__dict__, "storage": inf_2})
        inf_cache: list[object] = []
        tc_mod._is_cuda_stream_capturing = lambda _dev: False
        assert _validate_or_reuse_csf_inline_planes(
            inf_cache,
            inf_plane_13,
            inf_plane_2,
            k=k,
            n=inter,
            num_experts=num_experts,
            device=torch.device("cpu"),
        )
        assert len(inf_cache) == 0
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        assert not _validate_or_reuse_csf_inline_planes(
            inf_cache,
            inf_plane_13,
            inf_plane_2,
            k=k,
            n=inter,
            num_experts=num_experts,
            device=torch.device("cpu"),
        )
    finally:
        tc_mod._is_cuda_stream_capturing = orig_cap2

    assert len(cache) == 1 and isinstance(cache[0], _CsfValidationCacheEntry)
    # eq=False avoids auto-generated dataclass __eq__ invoking multi-element Tensor.__eq__
    # (which raises RuntimeError on distinct same-class instances holding multi-element tensors).
    other_snap = _CsfPlaneSnapshot(
        plane=good_plane,
        storage=valid_zero_13.clone(),
        data_ptr=int(valid_zero_13.data_ptr()),
        version=cache[0].first.version,
    )
    other_entry = _CsfValidationCacheEntry(
        first=other_snap,
        second=cache[0].second,
        k=k,
        n=inter,
        num_experts=num_experts,
        device=torch.device("cpu"),
        w1_rows=2 * inter,
    )
    assert (cache[0].first == other_snap) is False
    assert (cache[0] == other_entry) is False
    # Scale expansion decoder must share the expert weights compressed scale storage.
    from b12x.moe.fused_moe._preparation import _require_matching_csf_inline_storage

    dec_a = SimpleNamespace(
        first=SimpleNamespace(scales=good_plane),
        second=SimpleNamespace(scales=good_plane_2),
    )
    dec_same = SimpleNamespace(
        first=SimpleNamespace(scales=SimpleNamespace(storage=valid_zero_13)),
        second=SimpleNamespace(scales=SimpleNamespace(storage=valid_zero_2)),
    )
    dec_diff = SimpleNamespace(
        first=SimpleNamespace(scales=SimpleNamespace(storage=valid_zero_13.clone())),
        second=SimpleNamespace(scales=SimpleNamespace(storage=valid_zero_2)),
    )
    _require_matching_csf_inline_storage(dec_same, dec_a)
    with pytest.raises(ValueError, match="share the expert weights"):
        _require_matching_csf_inline_storage(dec_diff, dec_a)


def _csf_group_record_count(plane, expert: int, group: int) -> int:
    """Read exact stored exception count for (expert, group) from a prepared CSF plane."""
    layout = plane.geometry
    storage = plane.storage.detach().cpu()
    page = group // 32
    prefix_idx = expert * layout.prefixes + group + page
    off_start = layout.offsets + prefix_idx * 2
    pair = storage[off_start : off_start + 4].view(torch.uint16)
    return int(pair[1].item()) - int(pair[0].item())


def _inject_csf_exception_regimes(
    swizzled: torch.Tensor, rows: int, columns: int
) -> torch.Tensor:
    """Populate 0-exception, sparse, multi-chunk (>32), same-row, multi-page, and tail CSF groups."""
    e = int(swizzled.shape[0])
    logical = (
        swizzled.view(torch.uint8)
        .reshape(e, rows // 128, columns // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, rows, columns)
        .clone()
    )
    # Keep all baseline scales in a tight valid positive E4M3 window [48, 63] so
    # every row base is <= 48 and every injected value >= 96 is guaranteed to emit
    # an explicit CSF exception record.
    logical.clamp_(48, 63)

    # Expert 0: zero exceptions across the entire matrix.
    logical[0] = 52 + (
        torch.arange(rows * columns, device=logical.device, dtype=torch.int32).reshape(
            rows, columns
        )
        % 12
    ).to(torch.uint8)

    # Expert 1: group (rg=0, cg=0) has >32 exceptions (multi-chunk warp ballot)
    # including 4 exceptions in the SAME row (row 4, cols 0..3) and hits across
    # multiple 16-row slices; also populate exceptions in quad slices cg=1,2,3
    # and in the last column group (covering FC2 tail_k64==2 when columns==40).
    if e > 1:
        logical[1, :128, :] = 48
        # 4 exceptions in the same row (row 4, cols 0..3)
        logical[1, 4, 0] = 96
        logical[1, 4, 1] = 100
        logical[1, 4, 2] = 104
        logical[1, 4, 3] = 108
        # 40 loop writes across rows 0..127 (1 overlaps row 4 col 1) -> 43 distinct records (> 32 chunk size)
        for idx in range(40):
            r = (idx * 3 + 1) % 128
            c = idx % 4
            logical[1, r, c] = 98 + (idx % 20)
        # Exceptions in quad slices s=1,2,3 (cols 4..15) and final column group
        for cg in (1, 2, 3, columns // 4 - 1):
            if cg * 4 + 3 < columns:
                logical[1, 19, cg * 4 + (cg % 4)] = 110 + (cg % 10)
        # Exceptions in second row group (rg=1 -> gate/up other half) and page > 0
        if rows >= 256:
            logical[1, 128:, :] = 48
            logical[1, 128 + 21, 1] = 114
            logical[1, rows - 5, columns - 1] = 118

    # Expert 2: single sparse exception in (rg=0, cg=0) + odd-offset group parity.
    if e > 2:
        logical[2] = 54
        logical[2, 17, 3] = 112
        if rows >= 256:
            logical[2, 145, 2] = 116

    reswizzled = (
        logical.reshape(e, rows // 128, 4, 32, columns // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape_as(swizzled.view(torch.uint8))
        .view(swizzled.dtype)
    )
    return reswizzled


@pytest.mark.parametrize(
    "m,k,inter,top_k,w13_layout",
    [
        (1, 256, 128, 2, "w13"),
        (8, 2048, 512, 1, "w13"),
        (8, 2560, 640, 1, "w31"),
        (8, 2048, 512, 8, "w13"),
        (8, 2560, 640, 10, "w31"),
    ],
)
def test_fused_moe_nvfp4_decode_tc_csf_inline_parity_and_graph_replay(
    m: int, k: int, inter: int, top_k: int, w13_layout: str
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts = max(16, top_k + 4)
    if not nvfp4_decode_tc_supported(
        k=k,
        inter=inter,
        m=m,
        top_k=top_k,
        activation="silu",
        w13_layout=w13_layout,
        csf_inline_scales=True,
    ):
        pytest.skip("SM120+ NVFP4 decode TC inline CSF not supported for this geometry")

    from .test_nvfp4_csf import compress_fixture

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, k, inter, device, seed=901 + m + inter
    )
    w1_s = _inject_csf_exception_regimes(w1_s, 2 * inter, k // 16)
    w2_s = _inject_csf_exception_regimes(w2_s, k, inter // 16)

    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout=w13_layout),
        activation=fused_moe.ActivationSpec(
            mode="a4",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=k, intermediate_size=inter
        ),
    )
    packed = fused_moe.PackedWeights(
        w13=w1_fp4.clone(),
        w2=w2_fp4.clone(),
        w13_block_scales=w1_s.clone(),
        w2_block_scales=w2_s.clone(),
        w13_global_scales=w1_alpha.clone(),
        w2_global_scales=w2_alpha.clone(),
        input_scale=a1_gs.clone(),
        intermediate_scale=a2_gs.clone(),
        immutable_input_scales=True,
    )
    scratch_s1 = torch.empty_like(w1_s)
    scratch_s2 = torch.empty_like(w2_s)
    compressed = fused_moe.Nvfp4CsfWeights(
        packed=fused_moe.PackedWeights(
            w13=w1_fp4.clone(),
            w2=w2_fp4.clone(),
            w13_block_scales=scratch_s1,
            w2_block_scales=scratch_s2,
            w13_global_scales=w1_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
            input_scale=a1_gs.clone(),
            intermediate_scale=a2_gs.clone(),
            immutable_input_scales=True,
        ),
        w13_scales=compress_fixture(w1_s, 2 * inter, k // 16),
        w2_scales=compress_fixture(w2_s, k, inter // 16),
    )
    exp_native = fused_moe.prepare_weights(plan=weight_plan, weights=packed)
    exp_csf = fused_moe.prepare_weights(plan=weight_plan, weights=compressed)

    # Confirm scratch buffers alias the prepared expanded-scale storage directly.
    assert scratch_s1.data_ptr() == exp_csf._impl.w1_blockscale.data_ptr()
    assert scratch_s2.data_ptr() == exp_csf._impl.w2_blockscale.data_ptr()

    # Verify exact encoded CSF exception regimes on the prepared compressed planes:
    # expert 0 -> 0 exceptions, expert 1 -> multi-chunk (>32), expert 2 -> 1 sparse.
    p13 = exp_csf._impl.nvfp4_csf.first.scales
    p2 = exp_csf._impl.nvfp4_csf.second.scales
    assert _csf_group_record_count(p2, 0, 0) == 0
    assert _csf_group_record_count(p2, 1, 0) > 32
    assert _csf_group_record_count(p2, 2, 0) == 1
    assert _csf_group_record_count(p13, 0, 0) == 0
    # For w31, row rotation shifts original rg=0 into the second half (rg = inter // 128).
    rg0_rot = 0 if w13_layout == "w13" else (inter // 128)
    cg_stride_13 = (k // 16) // 4
    assert _csf_group_record_count(p13, 1, rg0_rot * cg_stride_13) > 32
    assert _csf_group_record_count(p13, 2, rg0_rot * cg_stride_13) == 1
    if p13.geometry.groups > 32:
        # Confirm at least one exception sits on page > 0 (group >= 32).
        assert any(
            _csf_group_record_count(p13, 1, g) > 0
            for g in range(32, p13.geometry.groups)
        )

    torch.manual_seed(955 + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    # Guarantee experts 0, 1, 2 (zero/multi-chunk/sparse exceptions) are routed.
    if top_k == 1:
        topk_ids = (
            torch.arange(m, dtype=torch.int32, device=device) % num_experts
        ).view(m, 1)
    else:
        topk_ids = torch.randint(
            0, num_experts, (m, top_k), dtype=torch.int32, device=device
        )
        topk_ids[0, 0] = 0
        topk_ids[0, 1] = 1
        if top_k > 2:
            topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    cfg_exp = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=False,
    )
    cfg_inl = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=True,
    )

    out_exp = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_inl = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    with (
        _prepare_nvfp4_binding(
            a=x,
            experts=exp_native,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_exp,
            decode_config=cfg_exp,
        ) as (b_exp, _st_exp),
        _prepare_nvfp4_binding(
            a=x,
            experts=exp_csf,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_inl,
            decode_config=cfg_inl,
        ) as (b_inl, st_inl),
    ):
        assert (
            st_inl.uses_expanded_nvfp4_scales(
                num_tokens=m,
                a4_prefill=False,
                route_ids_dtype=topk_ids.dtype,
                has_route_map=False,
                collect_activation_amax=False,
            )
            is False
        )

        # Poison expanded scale scratch buffers to prove inline CSF never reads them.
        scratch_s1.view(torch.uint8).fill_(0xFF)
        scratch_s2.view(torch.uint8).fill_(0xFF)

        fused_moe.run(binding=b_exp)
        fused_moe.run(binding=b_inl)
        torch.cuda.synchronize()

        assert torch.isfinite(out_inl).all()
        assert int(torch.count_nonzero(out_inl).item()) > 0
        if top_k == 1:
            # With no cross-expert BF16 atomicAdd contention, inline CSF is bit-exact.
            assert torch.equal(out_inl, out_exp)
        else:
            assert _cos(out_inl, out_exp) >= 0.9999

        # Verify CUDA graph capture and replay with frozen kernel resolution,
        # mutated inputs, poisoned expanded scale scratch, and an inactive (-1) row.
        misses_before = compile_cache_info()["compile_misses"]
        with kernel_resolution_guard("nvfp4_decode_tc csf_inline graph replay"):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fused_moe.run(binding=b_inl)
            torch.cuda.synchronize()

            x.mul_(0.5)
            if m > 1:
                topk_ids[-1, :] = -1
            scratch_s1.view(torch.uint8).fill_(0xAA)
            scratch_s2.view(torch.uint8).fill_(0xAA)
            g.replay()
            torch.cuda.synchronize()
        assert compile_cache_info()["compile_misses"] == misses_before
        fused_moe.run(binding=b_exp)
        torch.cuda.synchronize()

        live_m = m - 1 if m > 1 else m
        if top_k == 1:
            assert torch.equal(out_inl[:live_m], out_exp[:live_m])
        else:
            assert _cos(out_inl[:live_m], out_exp[:live_m]) >= 0.9999
        if m > 1:
            assert float(out_inl[-1].abs().max().item()) == 0.0
        del g


def test_nvfp4_decode_tc_direct_launch_csf_inline_w31_parity() -> None:
    """Direct launch_nvfp4_decode_tc with w13_layout='w31' matches expanded w13."""
    require_b12x()
    device = torch.device("cuda:0")
    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x.loader._csf_source import upload_csf_planes
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        launch_nvfp4_decode_tc,
        nvfp4_decode_tc_scratch_nbytes,
    )
    from .test_nvfp4_csf import compress_fixture

    m, k, inter, top_k, num_experts = 4, 256, 128, 1, 8
    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, k, inter, device, seed=1337
    )
    w1_s = _inject_csf_exception_regimes(w1_s, 2 * inter, k // 16)
    w2_s = _inject_csf_exception_regimes(w2_s, k, inter // 16)

    # Construct independent gate-first (w31) weights and scales by swapping halves.
    w1_w31 = torch.cat((w1_fp4[:, inter:, :], w1_fp4[:, :inter, :]), dim=1).contiguous()
    logical_s1 = (
        w1_s.view(torch.uint8)
        .reshape(num_experts, (2 * inter) // 128, (k // 16) // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(num_experts, 2 * inter, k // 16)
    )
    logical_s1_w31 = torch.cat(
        (logical_s1[:, inter:, :], logical_s1[:, :inter, :]), dim=1
    ).contiguous()
    w1_s_w31 = (
        logical_s1_w31.reshape(
            num_experts, (2 * inter) // 128, 4, 32, (k // 16) // 4, 4
        )
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape_as(w1_s.view(torch.uint8))
        .view(w1_s.dtype)
    )

    p13_w31 = prepare_csf_payload(
        upload_csf_planes(
            compress_fixture(w1_s_w31, 2 * inter, k // 16).planes, device
        ),
        destination=0,
        rotation=0,
    )
    p2 = prepare_csf_payload(
        upload_csf_planes(compress_fixture(w2_s, k, inter // 16).planes, device),
        destination=0,
        rotation=0,
    )

    torch.manual_seed(1338)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.arange(m, dtype=torch.int32, device=device).view(m, 1)
    topk_weights = torch.ones((m, 1), dtype=torch.float32, device=device)
    scratch = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )
    out_exp = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_inl = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    launch_nvfp4_decode_tc(
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w1_fp4,
        w1s_base=w1_s,
        w2_base=w2_fp4,
        w2s_base=w2_s,
        w1_alphas=w1_alpha,
        w2_alphas=w2_alpha,
        a1_gscale=a1_gs,
        a2_gscale=a2_gs,
        scratch=scratch,
        output=out_exp,
        num_experts=num_experts,
        inter=inter,
        w13_layout="w13",
        csf_inline_scales=False,
    )
    launch_nvfp4_decode_tc(
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w1_w31,
        w1s_base=p13_w31.storage,
        w2_base=w2_fp4,
        w2s_base=p2.storage,
        w1_alphas=w1_alpha,
        w2_alphas=w2_alpha,
        a1_gscale=a1_gs,
        a2_gscale=a2_gs,
        scratch=scratch,
        output=out_inl,
        num_experts=num_experts,
        inter=inter,
        w13_layout="w31",
        csf_inline_scales=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_inl, out_exp)


_FP4_DEQUANT_LUT = (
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
)


def _torch_nvfp4_moe_ref(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_s: torch.Tensor,
    w1_alpha: torch.Tensor,
    a1_gs: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_s: torch.Tensor,
    w2_alpha: torch.Tensor,
    a2_gs: torch.Tensor,
    *,
    w13_layout: str = "w13",
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    """Independent pure-PyTorch exact-IEEE NVFP4 MoE oracle (FC1 + SwiGLU + FP4 requant + FC2)."""
    from b12x._lib.intrinsics.reference import _fp4_encode_nibbles, _fp4_quantize_values

    device = x.device
    lut = torch.tensor(_FP4_DEQUANT_LUT, dtype=torch.float32, device=device)

    def _unswizzle_sf(s: torch.Tensor) -> torch.Tensor:
        b, r, c = s.shape
        return (
            s.view(b, r // 128, c // 4, 32, 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .view(b, r, c)
        )

    def _dequant(fp4_u8: torch.Tensor, sf_e4m3: torch.Tensor) -> torch.Tensor:
        lo = lut[(fp4_u8 & 0xF).long()]
        hi = lut[((fp4_u8 >> 4) & 0xF).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(*fp4_u8.shape[:-1], -1)
        sf = sf_e4m3.view(torch.float8_e4m3fn).float()
        return (vals.view(*sf.shape, 16) * sf.unsqueeze(-1)).reshape(vals.shape)

    def _quant_exact(t: torch.Tensor, gs: float) -> tuple[torch.Tensor, torch.Tensor]:
        tf = t.float().view(*t.shape[:-1], -1, 16)
        amax = tf.abs().amax(dim=-1, keepdim=True)
        scale = (amax * gs / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        qscale = scale.float()
        valid = (qscale != 0) & (gs != 0.0)
        vscale = torch.where(valid, qscale / gs, torch.ones_like(qscale))
        scaled = torch.where(valid, tf / vscale, torch.zeros_like(tf))
        qvals = _fp4_quantize_values(scaled).view(*t.shape)
        nibs = _fp4_encode_nibbles(qvals).view(*t.shape[:-1], -1, 2)
        packed = (nibs[..., 0] | (nibs[..., 1] << 4)).to(torch.uint8)
        return packed, scale.view(torch.uint8).squeeze(-1)

    m, k = x.shape
    inter = w1_fp4.shape[1] // 2
    w1_dq = _dequant(w1_fp4, _unswizzle_sf(w1_s))
    w2_dq = _dequant(w2_fp4, _unswizzle_sf(w2_s))
    out = torch.zeros((m, k), dtype=torch.float32, device=device)
    for ti in range(m):
        for ki in range(topk_ids.shape[1]):
            eid = int(topk_ids[ti, ki].item())
            if eid < 0:
                continue
            a_fp4, a_sf = _quant_exact(x[ti].float(), float(a1_gs[eid].item()))
            a_dq = _dequant(a_fp4, a_sf)
            y1 = (w1_dq[eid] @ a_dq) * float(w1_alpha[eid].item())
            if w13_layout == "w13":
                up, gt = y1[:inter], y1[inter:]
            else:
                gt, up = y1[:inter], y1[inter:]
            if swiglu_limit is not None:
                gt = gt.clamp(max=swiglu_limit)
                up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
            act = (torch.nn.functional.silu(gt) * up).to(torch.bfloat16).float()
            ifp4, isf = _quant_exact(act, float(a2_gs[eid].item()))
            i_dq = _dequant(ifp4, isf)
            out[ti] += (
                (w2_dq[eid] @ i_dq)
                * float(w2_alpha[eid].item())
                * float(topk_weights[ti, ki].item())
            )
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("m", [1, 6])
@pytest.mark.parametrize("fast_math", [True, False])
@pytest.mark.parametrize("swiglu_limit", [None, 7.0])
def test_nvfp4_decode_tc_qwen4_parallel_epilogue_and_pdl_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    fast_math: bool,
    swiglu_limit: float | None,
) -> None:
    """Verify Qwen4-35B-A3B hidden/intermediate/top_k dimensions (H=2048, I=512, K=8)
    with num_experts=32 exercise the parallel half-warp FC1 epilogue (threads=256 >= 128),
    match independent oracles across fast_math/swiglu_limit modes (non-TC fused_moe for
    fast_math=True and pure-PyTorch exact-IEEE NVFP4 for fast_math=False), and produce
    bit-exact FC1 intermediates across early-PDL (PDL=1) and PDL=0, including odd-cnt
    M=1, inactive rows, and poisoned CUDA-graph replay."""
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _select_fc1_warps,
        launch_nvfp4_decode_tc,
        nvfp4_decode_tc_scratch_layout,
    )

    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 32, 2048, 512, 8
    assert _select_fc1_warps(hidden_size) * 32 >= 128
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=909 + m
    )
    gen = torch.Generator(device=device).manual_seed(910 + m)
    x_scale = 0.5 if swiglu_limit is not None else 0.25
    x = (
        torch.randn(
            (m, hidden_size), dtype=torch.bfloat16, device=device, generator=gen
        )
        * x_scale
    )
    topk_ids = torch.stack(
        [
            torch.randperm(
                num_experts, device=device, dtype=torch.int32, generator=gen
            )[:top_k]
            for _ in range(m)
        ]
    )
    live_m = m - 1 if m > 1 else m
    if live_m < m:
        topk_ids[live_m:, :] = -1  # Inactive row must stay zeroed
    topk_weights = torch.full(
        (m, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )
    if live_m < m:
        topk_weights[live_m:, :] = 0.0

    # Independent reference oracle:
    # - fast_math=False: pure-PyTorch exact-IEEE NVFP4 oracle (micro backend uses fast_math)
    # - fast_math=True: non-TC fused_moe micro backend
    if fast_math:
        experts = prepare_tp_moe_fp4_experts(
            a=x,
            a1_gscale=a1_gs,
            w1_fp4=w1_fp4,
            w1_blockscale=w1_s,
            w1_alphas=w1_alpha,
            a2_gscale=a2_gs,
            w2_fp4=w2_fp4,
            w2_blockscale=w2_s,
            w2_alphas=w2_alpha,
            activation="silu",
            quant_mode="nvfp4",
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
        )
        out_ref = torch.full(
            (m, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        with _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=False,
            ),
            fast_math=fast_math,
        ) as (b_ref, ref_state):
            assert ref_state.config.nvfp4_decode_tc is False
            fused_moe.run(binding=b_ref)
            torch.cuda.synchronize(device)
    else:
        out_ref = _torch_nvfp4_moe_ref(
            x,
            topk_ids,
            topk_weights,
            w1_fp4,
            w1_s,
            w1_alpha,
            a1_gs,
            w2_fp4,
            w2_s,
            w2_alpha,
            a2_gs,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
        )

    slayout, snbytes = nvfp4_decode_tc_scratch_layout(
        m, hidden_size, intermediate_size, top_k
    )
    off_fp4, sz_fp4 = slayout["inter_fp4"]
    off_sf, sz_sf = slayout["inter_sf"]

    def _run_with_pdl(pdl_val: str):
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", pdl_val)
        scratch = torch.zeros((snbytes,), dtype=torch.uint8, device=device)
        out = torch.full(
            (m, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        compiled = compile_nvfp4_decode_tc(
            m=m,
            k=hidden_size,
            inter=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
        )
        launch_nvfp4_decode_tc(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_base=w1_fp4,
            w1s_base=w1_s,
            w2_base=w2_fp4,
            w2s_base=w2_s,
            w1_alphas=w1_alpha,
            w2_alphas=w2_alpha,
            a1_gscale=a1_gs,
            a2_gscale=a2_gs,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=intermediate_size,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
            compiled=compiled,
        )
        torch.cuda.synchronize(device)
        return (
            scratch[off_fp4 : off_fp4 + sz_fp4].clone(),
            scratch[off_sf : off_sf + sz_sf].clone(),
            out.clone(),
            compiled,
        )

    fp4_pdl1, sf_pdl1, out_pdl1, compiled_pdl1 = _run_with_pdl("1")
    fp4_pdl0, sf_pdl0, out_pdl0, _ = _run_with_pdl("0")

    assert torch.equal(fp4_pdl1, fp4_pdl0)
    assert torch.equal(sf_pdl1, sf_pdl0)
    assert torch.isfinite(out_pdl1).all()
    assert torch.isfinite(out_pdl0).all()
    assert _cos(out_pdl1[:live_m], out_pdl0[:live_m]) >= 0.9999
    assert _cos(out_pdl1[:live_m], out_ref[:live_m]) >= 0.9999
    assert _cos(out_pdl0[:live_m], out_ref[:live_m]) >= 0.9999
    if live_m < m:
        assert torch.count_nonzero(out_pdl1[live_m:]) == 0
        assert torch.count_nonzero(out_pdl0[live_m:]) == 0

    # Poisoned CUDA-graph replay with early PDL enabled
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    scratch_g = torch.zeros((snbytes,), dtype=torch.uint8, device=device)
    out_g = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_nvfp4_decode_tc(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_base=w1_fp4,
            w1s_base=w1_s,
            w2_base=w2_fp4,
            w2s_base=w2_s,
            w1_alphas=w1_alpha,
            w2_alphas=w2_alpha,
            a1_gscale=a1_gs,
            a2_gscale=a2_gs,
            scratch=scratch_g,
            output=out_g,
            num_experts=num_experts,
            inter=intermediate_size,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
            compiled=compiled_pdl1,
        )
    for _ in range(2):
        out_g.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_g).all()
        assert _cos(out_g[:live_m], out_ref[:live_m]) >= 0.9999
        if live_m < m:
            assert torch.count_nonzero(out_g[live_m:]) == 0
    del graph


@pytest.mark.parametrize("fast_math", [True, False])
@pytest.mark.parametrize("swiglu_limit", [None, 7.0])
def test_nvfp4_decode_tc_narrow_k_scalar_epilogue_fallback(
    monkeypatch: pytest.MonkeyPatch,
    fast_math: bool,
    swiglu_limit: float | None,
) -> None:
    """Exercise the retained threads < 128 scalar FC1 epilogue fallback (k=512 -> warps=2,
    threads=64) across PDL=1/0, fast_math, and swiglu_limit against independent oracles."""
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _select_fc1_warps,
        launch_nvfp4_decode_tc,
        nvfp4_decode_tc_scratch_layout,
    )

    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 16, 512, 256, 4, 4
    assert _select_fc1_warps(hidden_size) * 32 < 128
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=941
    )
    gen = torch.Generator(device=device).manual_seed(942)
    x_scale = 0.5 if swiglu_limit is not None else 0.25
    x = (
        torch.randn(
            (m, hidden_size), dtype=torch.bfloat16, device=device, generator=gen
        )
        * x_scale
    )
    topk_ids = torch.stack(
        [
            torch.randperm(
                num_experts, device=device, dtype=torch.int32, generator=gen
            )[:top_k]
            for _ in range(m)
        ]
    )
    topk_ids[-1, :] = -1
    topk_weights = torch.full(
        (m, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )
    topk_weights[-1, :] = 0.0

    if fast_math:
        experts = prepare_tp_moe_fp4_experts(
            a=x,
            a1_gscale=a1_gs,
            w1_fp4=w1_fp4,
            w1_blockscale=w1_s,
            w1_alphas=w1_alpha,
            a2_gscale=a2_gs,
            w2_fp4=w2_fp4,
            w2_blockscale=w2_s,
            w2_alphas=w2_alpha,
            activation="silu",
            quant_mode="nvfp4",
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
        )
        out_ref = torch.full(
            (m, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        with _prepare_nvfp4_binding(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_ref,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=False,
            ),
            fast_math=fast_math,
        ) as (b_ref, ref_state):
            assert ref_state.config.nvfp4_decode_tc is False
            fused_moe.run(binding=b_ref)
            torch.cuda.synchronize(device)
    else:
        out_ref = _torch_nvfp4_moe_ref(
            x,
            topk_ids,
            topk_weights,
            w1_fp4,
            w1_s,
            w1_alpha,
            a1_gs,
            w2_fp4,
            w2_s,
            w2_alpha,
            a2_gs,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
        )

    slayout, snbytes = nvfp4_decode_tc_scratch_layout(
        m, hidden_size, intermediate_size, top_k
    )
    off_fp4, sz_fp4 = slayout["inter_fp4"]
    off_sf, sz_sf = slayout["inter_sf"]

    def _run_with_pdl(pdl_val: str):
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", pdl_val)
        scratch = torch.zeros((snbytes,), dtype=torch.uint8, device=device)
        out = torch.full(
            (m, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
        )
        compiled = compile_nvfp4_decode_tc(
            m=m,
            k=hidden_size,
            inter=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
        )
        launch_nvfp4_decode_tc(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_base=w1_fp4,
            w1s_base=w1_s,
            w2_base=w2_fp4,
            w2s_base=w2_s,
            w1_alphas=w1_alpha,
            w2_alphas=w2_alpha,
            a1_gscale=a1_gs,
            a2_gscale=a2_gs,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=intermediate_size,
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
            compiled=compiled,
        )
        torch.cuda.synchronize(device)
        return (
            scratch[off_fp4 : off_fp4 + sz_fp4].clone(),
            scratch[off_sf : off_sf + sz_sf].clone(),
            out.clone(),
        )

    fp4_pdl1, sf_pdl1, out_pdl1 = _run_with_pdl("1")
    fp4_pdl0, sf_pdl0, out_pdl0 = _run_with_pdl("0")

    assert torch.equal(fp4_pdl1, fp4_pdl0)
    assert torch.equal(sf_pdl1, sf_pdl0)
    assert torch.isfinite(out_pdl1).all()
    assert torch.isfinite(out_pdl0).all()
    assert torch.count_nonzero(out_pdl1[-1]) == 0
    assert torch.count_nonzero(out_pdl0[-1]) == 0
    assert _cos(out_pdl1[:-1], out_pdl0[:-1]) >= 0.9999
    assert _cos(out_pdl1[:-1], out_ref[:-1]) >= 0.9999
    assert _cos(out_pdl0[:-1], out_ref[:-1]) >= 0.9999


def test_nvfp4_decode_tc_default_on_sm121(monkeypatch) -> None:
    from dataclasses import replace

    from b12x.moe.fused_moe._tuning import TUNING, MoeDecodeQuery
    from b12x.preparation import DeviceIdentity

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")

    base_query = MoeDecodeQuery(
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=256,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=6,
        routed_rows=48,
        route_num_experts=256,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("w13",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe="nvfp4",
        controls=FrozenMapping({}),
    )

    # Eligible SM121 NVFP4 SiLU decode queries (M <= 32, routed_rows <= 256) default to nvfp4_decode_tc.
    for m in (1, 6, 16, 32):
        q = replace(base_query, num_tokens=m, routed_rows=m * 8)
        cfg_gb10 = TUNING.default_config(q, gb10)
        assert cfg_gb10.backend == "micro"
        assert cfg_gb10.route_planner == "internal"
        assert cfg_gb10.nvfp4_decode_tc is True
        assert cfg_gb10.csf_inline_scales is False
        assert cfg_gb10 in {c for _, c in TUNING.choices(q, gb10)}
        TUNING.validate_config(q, cfg_gb10, gb10)
        assert TUNING.lower(q, gb10, TUNING.config_payload(cfg_gb10)) == cfg_gb10

        # SM120 also defaults to nvfp4_decode_tc with chunk_groups=1 for routed_rows <= 256.
        cfg_rtx = TUNING.default_config(q, rtx)
        assert cfg_rtx.nvfp4_decode_tc is True
        assert cfg_rtx.nvfp4_decode_tc_chunk_groups == 1
        TUNING.validate_config(q, cfg_rtx, rtx)
        assert cfg_rtx in {c for _, c in TUNING.choices(q, rtx)}

    # CSF-capable checkpoints on SM121 keep expanded scales and also select nvfp4_decode_tc.
    q_csf = replace(base_query, csf_inline_scales=True)
    cfg_csf = TUNING.default_config(q_csf, gb10)
    assert cfg_csf.nvfp4_decode_tc is True
    assert cfg_csf.csf_inline_scales is False
    assert cfg_csf in {c for _, c in TUNING.choices(q_csf, gb10)}
    TUNING.validate_config(q_csf, cfg_csf, gb10)

    # Prefill-sized M > 32 (even with routed_rows <= 256) stays on dynamic.
    q_prefill = replace(base_query, num_tokens=40, top_k=2, routed_rows=80)
    cfg_prefill = TUNING.default_config(q_prefill, gb10)
    assert cfg_prefill.backend == "dynamic"
    assert cfg_prefill.nvfp4_decode_tc is False

    # Ineligible queries (deterministic_output, apply_router_weight_on_input, routed_rows > 256,
    # dynamic_down_scale, dynamic_tile_mn, prequantized_input, or cutover=0) fall back cleanly.
    from b12x.moe.fused_moe._tuning import _nvfp4_decode_tc_query_supported

    assert (
        _nvfp4_decode_tc_query_supported(
            replace(base_query, prequantized_input=True), gb10
        )
        is False
    )
    for ineligible in (
        replace(base_query, deterministic_output=True),
        replace(base_query, apply_router_weight_on_input=True),
        replace(base_query, num_tokens=64, routed_rows=512),
        replace(base_query, controls=FrozenMapping({"dynamic_down_scale": True})),
        replace(base_query, controls=FrozenMapping({"dynamic_tile_mn": (16, 128)})),
    ):
        cfg = TUNING.default_config(ineligible, gb10)
        assert cfg.nvfp4_decode_tc is False
        TUNING.validate_config(ineligible, cfg, gb10)

    from b12x.moe.fused_moe import _impl as fused_moe_impl

    monkeypatch.setattr(fused_moe_impl, "_MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE", {})
    monkeypatch.setenv("B12X_MICRO_DYNAMIC_CUTOVER_PAIRS", "0")
    cfg_cutover = TUNING.default_config(base_query, gb10)
    assert cfg_cutover.backend == "dynamic"
    assert cfg_cutover.nvfp4_decode_tc is False


@pytest.mark.parametrize("w13_layout", ["w13", "w31"])
def test_nvfp4_decode_tc_direct_pool_csf_inline_parity_and_capture(
    w13_layout: str,
) -> None:
    """Verify slot-map direct-pool decode over 2-tensor [w1|w2] slabs + resident CSF planes."""
    require_b12x()
    from b12x._lib.compiler import compile_cache_info
    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.loader._csf_source import upload_csf_planes
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        compile_nvfp4_decode_tc,
        launch_nvfp4_decode_tc,
        validate_nvfp4_csf_inline_pair,
    )
    from .test_nvfp4_csf import compress_fixture

    device = torch.device("cuda", torch.cuda.current_device())
    num_experts, hidden_size, intermediate_size, top_k, m = 16, 2560, 640, 8, 6
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        activation="silu",
        w13_layout=w13_layout,
        csf_inline_scales=True,
    ):
        pytest.skip("SM120+ NVFP4 decode TC inline CSF not supported for this geometry")

    compiled_slot_csf = compile_nvfp4_decode_tc(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout=w13_layout,
        fast_math=True,
        use_slot_map=True,
        csf_inline_scales=True,
        device_ordinal=device.index,
    )
    assert compiled_slot_csf.use_slot_map is True
    assert compiled_slot_csf.csf_inline_scales is True

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts,
        hidden_size,
        intermediate_size,
        device,
        seed=517 + (11 if w13_layout == "w31" else 0),
    )
    w1_s = _inject_csf_exception_regimes(w1_s, 2 * intermediate_size, hidden_size // 16)
    w2_s = _inject_csf_exception_regimes(w2_s, hidden_size, intermediate_size // 16)

    p13 = prepare_csf_payload(
        upload_csf_planes(
            compress_fixture(w1_s, 2 * intermediate_size, hidden_size // 16).planes,
            device,
        ),
        destination=0,
        rotation=0,
    )
    p2 = prepare_csf_payload(
        upload_csf_planes(
            compress_fixture(w2_s, hidden_size, intermediate_size // 16).planes,
            device,
        ),
        destination=0,
        rotation=0,
    )
    assert _csf_group_record_count(p13, 0, 0) == 0
    assert _csf_group_record_count(p13, 1, 0) > 32
    assert _csf_group_record_count(p13, 2, 0) == 1
    assert any(
        _csf_group_record_count(p13, 1, g) > 0 for g in range(32, p13.geometry.groups)
    )
    assert _csf_group_record_count(p2, 0, 0) == 0
    assert _csf_group_record_count(p2, 1, 0) > 32
    assert _csf_group_record_count(p2, 2, 0) == 1

    # 4-tensor expanded direct-pool reference slabs.
    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab4_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    off4_w1, off4_w2 = 0, b_w1
    off4_w1s = off4_w2 + b_w2
    off4_w2s = off4_w1s + b_w1s

    # 2-tensor [w1 | w2] offload slabs without any scale bytes.
    slab2_bytes = ((b_w1 + b_w2 + 4095) // 4096) * 4096
    off2_w1, off2_w2 = 0, b_w1

    pool_slots = num_experts + 4
    pool4 = torch.zeros((pool_slots, slab4_bytes), dtype=torch.uint8, device=device)
    pool2 = torch.zeros((pool_slots, slab2_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    for e in range(num_experts):
        s = int(perm[e].item())
        pool4[s, off4_w1 : off4_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool4[s, off4_w2 : off4_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        pool4[s, off4_w1s : off4_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool4[s, off4_w2s : off4_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )
        pool2[s, off2_w1 : off2_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        pool2[s, off2_w2 : off2_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))

    torch.manual_seed(619)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    # Guarantee experts 0, 1, 2 (zero/multi-chunk/sparse exceptions) are routed.
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    scratch = torch.empty(
        (nvfp4_decode_tc_scratch_nbytes(m, hidden_size, intermediate_size, top_k),),
        dtype=torch.uint8,
        device=device,
    )
    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_global = torch.arange(num_experts, dtype=torch.int32, device=device)

    out_exp = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        topk_ids,
        topk_weights,
        pool4,
        active_count,
        active_global,
        perm,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_exp,
        num_experts,
        intermediate_size,
        slab4_bytes,
        off4_w1,
        off4_w2,
        off4_w1s,
        off4_w2s,
        w13_layout,
        1.0e38,
        False,
        True,
    )

    # 1. Direct launch_nvfp4_decode_tc with use_slot_map=True + resident CSF planes.
    out_launch = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    launch_nvfp4_decode_tc(
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=pool2,
        w1s_base=p13.storage,
        w2_base=pool2,
        w2s_base=p2.storage,
        w1_alphas=w1_alpha,
        w2_alphas=w2_alpha,
        a1_gscale=a1_gs,
        a2_gscale=a2_gs,
        scratch=scratch,
        output=out_launch,
        num_experts=num_experts,
        inter=intermediate_size,
        w13_layout=w13_layout,
        fast_math=True,
        off_w1=off2_w1,
        off_w1s=0,
        off_w2=off2_w2,
        off_w2s=0,
        w1_expert_stride=slab2_bytes,
        w1s_expert_stride=0,
        w2_expert_stride=slab2_bytes,
        w2s_expert_stride=0,
        active_count=active_count,
        active_expert_ids=active_global,
        gather_src_slots=perm,
        csf_inline_scales=True,
        csf_scales_validated=False,
        compiled=compiled_slot_csf,
    )

    # 2. Custom op b12x::nvfp4_decode_tc_direct_pool with 2-tensor slabs + CSF planes
    # (passing nonzero dummy off_w1s/off_w2s confirms they are ignored in CSF mode).
    out_op = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        topk_ids,
        topk_weights,
        pool2,
        active_count,
        active_global,
        perm,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_op,
        num_experts,
        intermediate_size,
        slab2_bytes,
        off2_w1,
        off2_w2,
        123456,
        654321,
        w13_layout,
        1.0e38,
        False,
        True,
        p13.storage,
        p2.storage,
    )
    torch.cuda.synchronize(device)
    assert _cos(out_launch, out_exp) >= 0.99998
    assert _cos(out_op, out_exp) >= 0.99998

    # 3. Zero-active dry-run with sentinel slots produces exact zeros.
    out_zero = torch.full((m, hidden_size), 3.0, dtype=torch.bfloat16, device=device)
    zero_count = torch.tensor([0], dtype=torch.int32, device=device)
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_decode_tc_direct_pool(
        x,
        torch.zeros_like(topk_ids),
        torch.zeros_like(topk_weights),
        pool2,
        zero_count,
        bad_slots,
        bad_slots,
        a1_gs,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_zero,
        num_experts,
        intermediate_size,
        slab2_bytes,
        off2_w1,
        off2_w2,
        0,
        0,
        w13_layout,
        1.0e38,
        False,
        True,
        p13.storage,
        p2.storage,
    )
    torch.cuda.synchronize(device)
    assert float(out_zero.abs().max().item()) == 0.0

    # 4. CUDA graph capture: unvalidated fails closed; pre-validated replays cleanly.
    out_graph = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="must be validated before CUDA graph capture"):
        bad_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(bad_graph):
            torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                x,
                topk_ids,
                topk_weights,
                pool2,
                active_count,
                active_global,
                perm,
                a1_gs,
                w1_alpha,
                a2_gs,
                w2_alpha,
                scratch,
                out_graph,
                num_experts,
                intermediate_size,
                slab2_bytes,
                off2_w1,
                off2_w2,
                0,
                0,
                w13_layout,
                1.0e38,
                False,
                True,
                p13.storage,
                p2.storage,
            )

    assert validate_nvfp4_csf_inline_pair(
        p13.storage,
        p2.storage,
        k=hidden_size,
        inter=intermediate_size,
        num_experts=num_experts,
        device=device,
        csf_scales_validated=False,
    )
    misses_before = compile_cache_info()["compile_misses"]
    with kernel_resolution_guard("nvfp4_decode_tc_direct_pool csf graph replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                x,
                topk_ids,
                topk_weights,
                pool2,
                active_count,
                active_global,
                perm,
                a1_gs,
                w1_alpha,
                a2_gs,
                w2_alpha,
                scratch,
                out_graph,
                num_experts,
                intermediate_size,
                slab2_bytes,
                off2_w1,
                off2_w2,
                0,
                0,
                w13_layout,
                1.0e38,
                False,
                True,
                p13.storage,
                p2.storage,
                True,
            )
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize(device)
    assert compile_cache_info()["compile_misses"] == misses_before
    assert _cos(out_graph, out_exp) >= 0.99998
    del graph


def test_sm120_nvfp4_decode_tc_2560_rows_chunk_groups_and_cold_plan_guard(monkeypatch):
    from dataclasses import replace

    from b12x._lib.compile_plan import DeferredCuTeKernel, plan_compilations
    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc
    from b12x.moe.fused_moe._tuning import TUNING, MoeDecodeQuery
    from b12x.preparation import DeviceIdentity, FrozenMapping

    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")
    base_query = MoeDecodeQuery(
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        source_format="modelopt_nvfp4",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=256,
        route_num_experts=256,
        route_logits_dtype="float32",
        hidden_size=4096,
        intermediate_size=1536,
        top_k=8,
        num_tokens=1,
        routed_rows=8,
        output_layout="token",
        deterministic_output=False,
        prequantized_input=False,
        shared_input_scales=True,
        csf_inline_scales=True,
        csf_inline_scales_versioned=True,
        split_fc1_scales=False,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("w13",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe="nvfp4",
        controls=FrozenMapping({}),
    )

    native_query = replace(
        base_query, csf_inline_scales=False, csf_inline_scales_versioned=False
    )
    for tokens, expected_cg in (
        (16, 1),
        (32, 1),
        (33, 2),
        (64, 2),
        (128, 2),
    ):
        q = replace(native_query, num_tokens=tokens, routed_rows=tokens * 8)
        cfg = TUNING.default_config(q, rtx)
        assert cfg.backend == "micro"
        assert cfg.nvfp4_decode_tc is True
        assert cfg.nvfp4_decode_tc_chunk_groups == expected_cg
        assert cfg.csf_inline_scales is False
        TUNING.validate_config(q, cfg, rtx)
        choices = {c for _, c in TUNING.choices(q, rtx)}
        assert cfg in choices
        assert {
            c.nvfp4_decode_tc_chunk_groups for c in choices if c.nvfp4_decode_tc
        } == {
            1,
            2,
            4,
        }

    # Above 1024 routed rows the default keeps grouped dynamic, while every
    # chunk_groups value stays a tuning candidate through 2560 routed rows.
    for tokens in (129, 320):
        q_over = replace(base_query, num_tokens=tokens, routed_rows=tokens * 8)
        cfg_over = TUNING.default_config(q_over, rtx)
        assert cfg_over.backend == "dynamic"
        assert cfg_over.nvfp4_decode_tc is False
        assert {
            c.nvfp4_decode_tc_chunk_groups
            for _, c in TUNING.choices(q_over, rtx)
            if c.nvfp4_decode_tc
        } == {1, 2, 4}
    q_over = replace(base_query, num_tokens=321, routed_rows=321 * 8)
    assert not any(c.nvfp4_decode_tc for _, c in TUNING.choices(q_over, rtx))

    # More than 16 routed rows per expert keeps the prior default.
    q_e40 = replace(native_query, num_experts=40, route_num_experts=40)
    for tokens, use_tc in ((80, True), (81, False)):
        q = replace(q_e40, num_tokens=tokens, routed_rows=tokens * 8)
        assert TUNING.default_config(q, rtx).nvfp4_decode_tc is use_tc

    # CSF scales keep the prior default at hidden_size >= 2048 and select
    # nvfp4_decode_tc with expanded scales below it.
    for hidden_size, use_tc in ((2048, False), (1536, True)):
        q = replace(base_query, hidden_size=hidden_size, num_tokens=16, routed_rows=128)
        cfg = TUNING.default_config(q, rtx)
        assert cfg.nvfp4_decode_tc is use_tc
        if use_tc:
            assert cfg.csf_inline_scales is False

    # SM103 never selects nvfp4_decode_tc.
    cfg_103 = TUNING.default_config(
        replace(base_query, num_tokens=16, routed_rows=128), sm103
    )
    assert cfg_103.nvfp4_decode_tc is False

    # Chunk capacity and scratch sizing invariants.
    assert (
        tc.nvfp4_decode_tc_max_chunks(320, 8, num_experts=256, chunk_groups=1) == 2560
    )
    assert tc.nvfp4_decode_tc_max_chunks(320, 8, num_experts=256, chunk_groups=2) == 400
    assert tc.nvfp4_decode_tc_max_chunks(320, 8, num_experts=256, chunk_groups=4) == 328
    s1_bytes = tc.nvfp4_decode_tc_scratch_nbytes(
        320, 7168, 2048, 8, chunk_groups=1, num_experts=256
    )
    s4_bytes = tc.nvfp4_decode_tc_scratch_nbytes(
        320, 7168, 2048, 8, chunk_groups=4, num_experts=256
    )
    assert s4_bytes < s1_bytes

    # Cold plan_compilations() must never poison _COMPILED_CACHE with DeferredCuTeKernel.
    from b12x._lib.compile_plan import ProgramKey

    tc._COMPILED_CACHE.clear()
    monkeypatch.setattr(tc, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: True)
    monkeypatch.setattr(tc, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(tc.torch.cuda, "device", lambda *_a, **_kw: tc.nullcontext())
    monkeypatch.setattr(
        tc,
        "b12x_compile",
        lambda *_a, compile_spec=None, **_kw: DeferredCuTeKernel(
            ProgramKey("cute", getattr(compile_spec, "hash_key", "k")), "mem"
        ),
    )
    with plan_compilations():
        bundle = tc.compile_nvfp4_decode_tc(
            m=16,
            k=512,
            inter=256,
            top_k=4,
            num_experts=16,
            chunk_groups=2,
            device_ordinal=0,
        )
    assert bundle.chunk_groups == 2
    assert any(isinstance(k, DeferredCuTeKernel) for k in bundle)
    assert len(tc._COMPILED_CACHE) == 0


def test_nvfp4_decode_tc_compile_spec_distinct_warm_plan_and_num_experts_validation(
    monkeypatch,
) -> None:
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, plan_compilations
    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc
    from b12x.moe.fused_moe import _tuning
    from b12x.preparation import DeviceIdentity

    tc._COMPILED_CACHE.clear()
    monkeypatch.setattr(tc, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: True)
    monkeypatch.setattr(tc, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(tc.torch.cuda, "device", lambda *_a, **_kw: tc.nullcontext())

    recorded: list[tuple[str, str]] = []

    def _fake_compile(*_a, compile_spec=None, **_kw):
        recorded.append((compile_spec.kernel_id, compile_spec.hash_key))
        return DeferredCuTeKernel(ProgramKey("cute", compile_spec.hash_key), "mem")

    monkeypatch.setattr(tc, "b12x_compile", _fake_compile)

    # 1. All 4 kernel compile_spec.hash_keys must be distinct across chunk_groups (1, 2, 4)
    # and across num_experts when cg > 1 changes u_max.
    per_cfg: dict[tuple[int, int], tuple[str, ...]] = {}
    for cg, experts in ((1, 256), (2, 256), (4, 256), (2, 128)):
        recorded.clear()
        with plan_compilations():
            tc.compile_nvfp4_decode_tc(
                m=320,
                k=7168,
                inter=2048,
                top_k=8,
                num_experts=experts,
                chunk_groups=cg,
                device_ordinal=0,
            )
        assert len(recorded) == 4
        per_cfg[(cg, experts)] = tuple(h for _, h in recorded)

    for kernel_idx in range(4):
        cg_keys = {per_cfg[(cg, 256)][kernel_idx] for cg in (1, 2, 4)}
        assert len(cg_keys) == 3, (
            f"collision across chunk_groups for kernel {kernel_idx}"
        )
        assert per_cfg[(2, 256)][kernel_idx] != per_cfg[(2, 128)][kernel_idx], (
            f"collision across num_experts for kernel {kernel_idx}"
        )

    # 2. Warm _COMPILED_CACHE must NOT bypass plan_compilations() program recording.
    live_calls: list[str] = []

    def _fake_live_compile(*_a, compile_spec=None, **_kw):
        live_calls.append(compile_spec.hash_key)
        return ("live", compile_spec.hash_key)

    monkeypatch.setattr(tc, "b12x_compile", _fake_live_compile)
    warm_bundle = tc.compile_nvfp4_decode_tc(
        m=16,
        k=512,
        inter=256,
        top_k=4,
        num_experts=16,
        chunk_groups=2,
        device_ordinal=0,
    )
    assert len(live_calls) == 4
    assert len(tc._COMPILED_CACHE) == 1

    # Calling again outside planning hits cache (0 new compiles).
    live_calls.clear()
    cached_bundle = tc.compile_nvfp4_decode_tc(
        m=16,
        k=512,
        inter=256,
        top_k=4,
        num_experts=16,
        chunk_groups=2,
        device_ordinal=0,
    )
    assert cached_bundle is warm_bundle
    assert len(live_calls) == 0

    # Calling inside plan_compilations() with warm cache MUST still compile/record
    # without clobbering the live cached bundle.
    recorded.clear()
    monkeypatch.setattr(tc, "b12x_compile", _fake_compile)
    with plan_compilations():
        planned_bundle = tc.compile_nvfp4_decode_tc(
            m=16,
            k=512,
            inter=256,
            top_k=4,
            num_experts=16,
            chunk_groups=2,
            device_ordinal=0,
        )
    assert len(recorded) == 4
    assert any(isinstance(k, DeferredCuTeKernel) for k in planned_bundle)
    assert next(iter(tc._COMPILED_CACHE.values())) is warm_bundle

    # 3. Direct-pool query validation must reject num_experts > 8192.
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=188,
        product_name="RTX PRO 6000",
    )
    bad_query = _tuning.MoeNvfp4DecodeTcDirectPoolQuery(
        max_tokens=8,
        hidden_size=2560,
        intermediate_size=640,
        num_experts=tc.NVFP4_DECODE_TC_MAX_EXPERTS + 1,
        top_k=8,
        ids_dtype="int32",
        weights_dtype="float32",
        activation="silu",
        w13_layout="gate_up",
        csf_inline_scales=False,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
    )
    with pytest.raises(ValueError, match="unsupported NVFP4 decode TC direct-pool"):
        _tuning._validate_nvfp4_decode_tc_direct_pool_query(bad_query, sm120)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120+ CUDA GPU")
def test_nvfp4_decode_tc_multi_chunk_groups_large_experts_and_int64_overflow() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 288, 512, 256, 8
    m_max = 320  # R_max = 2560 across E = 288 (> 256 multi-tile SMEM scan)
    if not nvfp4_decode_tc_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m_max,
        top_k=top_k,
        num_experts=num_experts,
    ):
        pytest.skip("SM120+ NVFP4 decode TC MoE not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=2026
    )
    torch.manual_seed(2026)
    a = (
        torch.randn(m_max, hidden_size, device=device, dtype=torch.bfloat16) * 0.25
    ).contiguous()
    experts = prepare_tp_moe_fp4_experts(
        a=a,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
        w13_layout="w13",
    )
    # Mix hot experts (>32 rows -> multi-chunk), partial tails (1..31), and invalid int64 > 2^32.
    topk_ids = torch.randint(
        0, num_experts, (m_max, top_k), device=device, dtype=torch.int64
    )
    topk_ids[:40, 0] = 7
    topk_ids[0, 1] = -1
    topk_ids[1, 1] = (1 << 32) + 1  # must NOT wrap to expert 1 under int32 narrowing
    topk_ids[2, 1] = num_experts
    topk_weights = torch.softmax(
        torch.randn(m_max, top_k, device=device, dtype=torch.float32), dim=-1
    ).contiguous()
    topk_weights[3, 0] = 0.0

    # Dynamic reference uses sanitized -1 for out-of-range int64 to prove decode_tc ignores (1<<32)+1.
    ref_ids = topk_ids.clone()
    ref_ids[1, 1] = -1
    ref_ids[2, 1] = -1
    ref_out = torch.empty(m_max, hidden_size, device=device, dtype=torch.bfloat16)
    with _prepare_nvfp4_binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=ref_ids,
        output=ref_out,
        decode_config=MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=16,
            dynamic_route_mode="grouped",
            nvfp4_decode_tc=False,
        ),
    ) as (ref_binding, _):
        fused_moe.run(binding=ref_binding)
    torch.cuda.synchronize(device)

    # Exercise chunk_groups in (1, 2, 4) sequentially in one process + CUDA graph replay.
    for cg in (1, 2, 4):
        tc_out = torch.empty_like(ref_out)
        with _prepare_nvfp4_binding(
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=tc_out,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
                nvfp4_decode_tc_chunk_groups=cg,
            ),
        ) as (tc_binding, tc_state):
            assert tc_state.config.nvfp4_decode_tc is True
            assert tc_state.config.nvfp4_decode_tc_chunk_groups == cg
            fused_moe.run(binding=tc_binding)
            torch.cuda.synchronize(device)
            assert _cos(tc_out, ref_out) >= 0.999

            tc_out.zero_()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_moe.run(binding=tc_binding)
            tc_out.zero_()
            with kernel_resolution_guard(f"nvfp4_decode_tc cg={cg} graph replay"):
                graph.replay()
            torch.cuda.synchronize(device)
            assert _cos(tc_out, ref_out) >= 0.999


def test_nvfp4_decode_tc_workspace_pool_growth_never_shrinks_scratch(
    monkeypatch,
) -> None:
    from b12x.moe.fused_moe import _impl

    monkeypatch.setattr(_impl.torch.cuda, "is_current_stream_capturing", lambda: False)
    # hidden_size >> intermediate_size keeps the decode TC scratch above the
    # routed_rows * intermediate_size floor of micro_intermediate.
    num_experts, hidden_size, intermediate_size, top_k = 64, 2048, 256, 8
    weight_plan = _impl.plan_b12x_fp4_moe_weights(
        quant_modes="nvfp4",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    gscale = torch.ones(num_experts, dtype=torch.float32)

    def _plan(tokens: int, chunk_groups: int):
        return _impl.plan_tp_moe_execution(
            num_tokens=tokens,
            num_topk=top_k,
            device=torch.device("cpu"),
            weight_plan=weight_plan,
            quant_mode="nvfp4",
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
                nvfp4_decode_tc_chunk_groups=chunk_groups,
            ),
        )

    def _resolve(pool, plan):
        return _impl._resolve_workspace(
            pool,
            plan=plan,
            a1_gscale=gscale,
            a2_gscale=gscale,
            input_scales_static=True,
        )

    def _required(tokens: int, chunk_groups: int) -> int:
        return nvfp4_decode_tc_scratch_nbytes(
            tokens,
            hidden_size,
            intermediate_size,
            top_k,
            chunk_groups=chunk_groups,
            num_experts=num_experts,
        )

    # SM120 default chunk_groups at E=64: M=32 (cg=1, 2048 slots) needs more
    # scratch than M=128 (cg=2, 1984 slots).
    plan_small, plan_large = _plan(32, 1), _plan(128, 2)
    assert _required(32, 1) > _required(128, 2)

    pool = _impl.TPMoEWorkspacePool()
    warmed_small = _resolve(pool, plan_small).micro_intermediate.nbytes
    grown = _resolve(pool, plan_large)
    assert grown.micro_intermediate.nbytes >= warmed_small
    pool.frozen = True
    assert _resolve(pool, plan_small) is grown
    assert _resolve(pool, plan_large) is grown

    # Growing from the larger launch sizes the scratch for the requested
    # launch instead of applying its chunk_groups to the retained row capacity.
    pool = _impl.TPMoEWorkspacePool()
    _resolve(pool, plan_large)
    grown = _resolve(pool, plan_small)
    assert grown.micro_intermediate.nbytes >= _required(32, 1)
    assert grown.micro_intermediate.nbytes < _required(128, 1)
    pool.frozen = True
    assert _resolve(pool, plan_large) is grown
