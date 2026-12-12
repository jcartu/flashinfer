"""CPU contract and GB10 CUDA parity/CUDAGraph tests for SM121 NVFP4/W4A8-NVFP4 prefill."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _default_config,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)

from ..conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


def _moe_query(
    *,
    quant_mode: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation: str = "silu",
    shared_input_scales: bool = True,
    deterministic_output: bool = False,
    output_layout: str = "token",
    apply_router_weight_on_input: bool = False,
    split_fc1_scales: bool = False,
    prequantized_input: bool = False,
    csf_inline_scales: bool = False,
    controls: dict[str, object] | None = None,
    autotune_effort: str = "default",
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format="modelopt_nvfp4",
        activation=activation,
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        route_num_experts=num_experts,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=False,
        deterministic_output=deterministic_output,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w13",
        weight_layouts=("native",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe=None,
        controls=FrozenMapping(controls or {}),
        output_layout=output_layout,
        split_fc1_scales=split_fc1_scales,
        shared_input_scales=shared_input_scales,
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
        autotune_effort=autotune_effort,
    )


def _assert_contract(query: MoeDecodeQuery, device: DeviceIdentity) -> MoeDecodeConfig:
    cfg = TUNING.default_config(query, device)
    assert cfg == _default_config(query, device)
    validate_moe_decode_config(query, cfg, device)
    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices = {cand for _, cand in TUNING.choices(active, device)}
        assert cfg in choices, (effort, device, query, cfg)
        if effort == "off":
            assert choices == {cfg}
    return cfg


@pytest.mark.parametrize(
    (
        "num_experts",
        "hidden",
        "inter",
        "top_k",
        "tokens",
        "activation",
        "det",
        "want_m",
    ),
    [
        # Promoted to M128 (unmaterialized) on SM121: E <= 64, I >= 1024, r/e >= 128.
        (16, 4096, 2048, 2, 1024, "silu", False, 128),
        (32, 4096, 2048, 4, 1024, "silu", False, 128),
        (64, 4096, 1024, 8, 1024, "silu", False, 128),
        (64, 4096, 1536, 8, 1024, "silu", False, 128),
        (64, 4096, 1536, 8, 2048, "silu", True, 128),
        (64, 4096, 1536, 8, 2048, "situ", False, 128),
        # Promoted to M128 (unmaterialized) on SM121: I >= 768, r/e >= 256.
        (64, 3072, 768, 8, 2048, "silu", False, 128),
        (128, 3072, 768, 8, 4096, "silu", False, 128),
        (128, 4096, 1024, 8, 4096, "silu", False, 128),
        (128, 4096, 1024, 8, 4096, "silu", True, 128),
        (256, 3072, 768, 8, 8192, "silu", False, 128),
        # Excluded boundaries stay on M64 on SM121.
        (64, 3072, 768, 8, 1024, "silu", False, 64),
        (64, 4096, 1024, 8, 768, "silu", False, 64),
        (128, 3072, 512, 8, 4096, "silu", False, 64),
        (128, 3072, 768, 8, 2048, "silu", False, 64),
        (256, 3072, 768, 8, 4096, "silu", False, 64),
        (512, 4096, 640, 10, 8192, "silu", False, 64),
    ],
)
def test_sm121_nvfp4_prefill_tile_and_unmaterialized_defaults(
    num_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    tokens: int,
    activation: str,
    det: bool,
    want_m: int,
) -> None:
    q = _moe_query(
        quant_mode="nvfp4",
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        num_tokens=tokens,
        activation=activation,
        deterministic_output=det,
    )
    cfg = _assert_contract(q, GB10)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == want_m
    assert cfg.nvfp4_materialize_intermediate is False

    # Autotuner retains all dynamic tiles and both materialized states when eligible.
    choices = {
        cand for _, cand in TUNING.choices(replace(q, autotune_effort="default"), GB10)
    }
    tile_ms = {c.dynamic_tile_m for c in choices if c.backend == "dynamic"}
    assert {16, 32, 64, 128}.issubset(tile_ms)
    if want_m == 128 and activation == "silu" and not det:
        mat_vals = {
            c.nvfp4_materialize_intermediate
            for c in choices
            if c.backend == "dynamic"
            and c.dynamic_tile_m == 128
            and c.nvfp4_share_input
        }
        assert mat_vals == {False, True}


@pytest.mark.parametrize(
    ("num_experts", "hidden", "inter", "top_k", "tokens", "det", "want_m"),
    [
        # Moderate prefill (36 <= r/e < 96, 256 <= I <= 640): M32 beats M64 on SM121.
        (128, 2048, 256, 8, 1024, False, 32),
        (128, 3072, 512, 8, 1024, False, 32),
        (384, 4096, 512, 8, 2048, False, 32),
        (384, 4096, 512, 8, 4096, False, 32),
        (512, 4096, 512, 10, 2048, False, 32),
        (512, 4096, 512, 10, 4096, True, 32),
        (512, 4096, 640, 10, 4096, False, 32),
        # High-occupancy prefill (I >= 384, r/e >= 256): M128 beats M64 on SM121.
        (32, 4096, 2048, 4, 2048, False, 128),
        (64, 4096, 384, 8, 2048, False, 128),
        (64, 4096, 512, 8, 2048, False, 128),
        (64, 3072, 768, 8, 2048, False, 128),
        (64, 4096, 1536, 8, 2048, False, 128),
        (64, 4096, 1536, 8, 4096, False, 128),
        (128, 3072, 512, 8, 4096, False, 128),
        (128, 4096, 1024, 8, 4096, False, 128),
        (256, 3072, 768, 8, 8192, True, 128),
        (256, 3072, 768, 8, 8192, False, 128),
        # Excluded boundaries keep M64 on SM121.
        (64, 4096, 1536, 8, 512, False, 64),
        (64, 4096, 1536, 8, 1024, False, 64),
        (128, 2048, 1024, 8, 1024, False, 64),
        (128, 2048, 1024, 8, 2048, False, 64),
        (128, 3072, 512, 8, 2048, False, 64),
        (384, 4096, 512, 8, 8192, False, 64),
        (512, 4096, 640, 10, 8192, False, 64),
    ],
)
def test_sm121_w4a8_nvfp4_prefill_tile_defaults(
    num_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    tokens: int,
    det: bool,
    want_m: int,
) -> None:
    q = _moe_query(
        quant_mode="w4a8_nvfp4",
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        num_tokens=tokens,
        activation="silu",
        deterministic_output=det,
    )
    cfg = _assert_contract(q, GB10)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == want_m

    choices = {
        cand for _, cand in TUNING.choices(replace(q, autotune_effort="default"), GB10)
    }
    tile_ms = {c.dynamic_tile_m for c in choices if c.backend == "dynamic"}
    assert {16, 32, 64, 128}.issubset(tile_ms)


def test_sm120_sm103_explicit_controls_and_excluded_modes_remain_unchanged() -> None:
    q_nvfp4 = _moe_query(
        quant_mode="nvfp4",
        num_experts=64,
        hidden_size=4096,
        intermediate_size=1536,
        top_k=8,
        num_tokens=2048,
    )
    for dev in (SM120, SM103):
        cfg = _assert_contract(q_nvfp4, dev)
        assert cfg.dynamic_tile_m == 128
        assert cfg.nvfp4_materialize_intermediate is True

    # Explicit dynamic_nvfp4_materialized=True override is honored on SM121.
    q_force_mat = replace(
        q_nvfp4, controls=FrozenMapping({"dynamic_nvfp4_materialized": True})
    )
    cfg_force_mat = _assert_contract(q_force_mat, GB10)
    assert cfg_force_mat.dynamic_tile_m == 128
    assert cfg_force_mat.nvfp4_materialize_intermediate is True

    # Explicit dynamic_tile_mn control prevents heuristic override on SM121.
    q_pin_m64 = replace(q_nvfp4, controls=FrozenMapping({"dynamic_tile_mn": (64, 128)}))
    cfg_pin_m64 = _assert_contract(q_pin_m64, GB10)
    assert cfg_pin_m64.dynamic_tile_m == 64

    # Non-128-aligned intermediate, routes output, apply_router_weight_on_input,
    # and w4a8_nvfp4 situ stay unchanged on SM121.
    q_routes = replace(q_nvfp4, output_layout="routes")
    assert _default_config(q_routes, GB10).dynamic_tile_m == 64

    q_row_in = replace(q_nvfp4, apply_router_weight_on_input=True)
    assert _default_config(q_row_in, GB10).dynamic_tile_m == 64

    q_unaligned = _moe_query(
        quant_mode="nvfp4",
        num_experts=64,
        hidden_size=4096,
        intermediate_size=1088,
        top_k=8,
        num_tokens=2048,
    )
    assert _default_config(q_unaligned, GB10).dynamic_tile_m in (32, 64)

    q_w4a8_situ = _moe_query(
        quant_mode="w4a8_nvfp4",
        num_experts=128,
        hidden_size=2048,
        intermediate_size=1024,
        top_k=8,
        num_tokens=4096,
        activation="situ",
    )
    assert _default_config(q_w4a8_situ, GB10).dynamic_tile_m == 64

    # SM120 w4a8_nvfp4 stays on M64 in both the SM121 M32 and SM121 M128 bands.
    q_w4a8_m32_band = _moe_query(
        quant_mode="w4a8_nvfp4",
        num_experts=512,
        hidden_size=4096,
        intermediate_size=512,
        top_k=10,
        num_tokens=4096,
    )
    assert _assert_contract(q_w4a8_m32_band, SM120).dynamic_tile_m == 64
    q_w4a8_m128_band = _moe_query(
        quant_mode="w4a8_nvfp4",
        num_experts=64,
        hidden_size=3072,
        intermediate_size=768,
        top_k=8,
        num_tokens=2048,
    )
    assert _assert_contract(q_w4a8_m128_band, SM120).dynamic_tile_m == 64


@pytest.mark.parametrize(
    ("act_mode", "num_experts", "hidden", "inter", "top_k", "tokens", "want_m"),
    [
        ("a4", 64, 1024, 1024, 8, 1024, 128),
        ("a4", 32, 1024, 768, 8, 1024, 128),
        ("a8", 128, 1024, 512, 8, 1024, 32),
        ("a8", 64, 1024, 768, 8, 2048, 128),
    ],
)
@torch.inference_mode()
def test_sm121_nvfp4_and_w4a8_nvfp4_default_parity_and_cudagraph(
    act_mode: str,
    num_experts: int,
    hidden: int,
    inter: int,
    top_k: int,
    tokens: int,
    want_m: int,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 default CUDA parity test requires compute capability 12.1")

    gen = torch.Generator(device=device).manual_seed(20261212 + num_experts + inter)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w13_s = torch.full(
        (num_experts, 2 * inter, hidden // 16), 0x38, dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    w2_s = torch.full(
        (num_experts, hidden, inter // 16), 0x38, dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    a1 = torch.ones((num_experts,), dtype=torch.float32, device=device) * 0.02
    a2 = torch.ones((num_experts,), dtype=torch.float32, device=device) * 0.02
    in1 = torch.ones((1,), dtype=torch.float32, device=device)
    in2 = torch.ones((1,), dtype=torch.float32, device=device)

    wp = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode=act_mode, nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    pw = moe.PackedWeights(
        w13=w13.clone(),
        w2=w2.clone(),
        w13_block_scales=w13_s.clone(),
        w2_block_scales=w2_s.clone(),
        w13_global_scales=a1,
        w2_global_scales=a2,
        input_scale=in1,
        intermediate_scale=in2,
    )
    experts = moe.prepare_weights(plan=wp, weights=pw)

    x = (
        torch.randn(
            (tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    topk_ids = torch.randint(
        0, num_experts, (tokens, top_k), dtype=torch.int32, device=device, generator=gen
    )
    topk_w = torch.full(
        (tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )
    out_def = torch.full_like(x, float("nan"))
    out_base = torch.full_like(x, float("nan"))
    out_graph = torch.full_like(x, float("nan"))

    ep_def = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
    )
    def_cfg = TUNING.default_config(ep_def.query, identity)
    assert def_cfg.dynamic_tile_m == want_m
    assert def_cfg.nvfp4_materialize_intermediate is False
    base_cfg = replace(def_cfg, dynamic_tile_m=64, nvfp4_materialize_intermediate=False)
    ep_base = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        override=base_cfg,
    )

    def make_prep(state):
        to = torch.empty_like(x)
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in state.scratch.scratch_specs()
        )
        b = state.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=to,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(b), output=to, owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                ep_def.request(name="sm121-def", prepare_call=make_prep),
                ep_base.request(name="sm121-base-m64", prepare_call=make_prep),
            )
        )
        st_def = ep_def.prepared.state
        st_base = ep_base.prepared.state
        assert st_def.config.dynamic_tile_m == want_m
        assert st_def.config.nvfp4_materialize_intermediate is False

        sc_def = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_def.scratch.scratch_specs()
        )
        sc_base = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_base.scratch.scratch_specs()
        )
        b_def = st_def.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=out_def,
            scratch=sc_def,
            input_scales_static=True,
        )
        b_base = st_base.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=out_base,
            scratch=sc_base,
            input_scales_static=True,
        )
        st_def.run(b_def)
        st_base.run(b_base)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_base).all()
        # Compare default tile against M64 baseline on identical prepared weights.
        cos_base = torch.nn.functional.cosine_similarity(
            out_def.float().flatten(), out_base.float().flatten(), dim=0
        ).item()
        assert cos_base > 0.9995, f"cosine similarity too low: {cos_base}"
        torch.testing.assert_close(
            out_def.float(), out_base.float(), atol=3e-2, rtol=5e-2
        )

        # Capture a CUDA graph and replay with live-mutated inputs and routing.
        b_graph = st_def.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=out_graph,
            scratch=sc_def,
            input_scales_static=True,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st_def.run(b_graph)
        x.copy_(
            torch.randn(x.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.1
        )
        topk_ids.copy_(
            torch.randint(
                0,
                num_experts,
                topk_ids.shape,
                dtype=torch.int32,
                device=device,
                generator=gen,
            )
        )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_copy = out_graph.clone()

        out_def.fill_(float("nan"))
        st_def.run(b_def)
        torch.cuda.synchronize()
        assert torch.isfinite(graph_copy).all()
        cos_graph = torch.nn.functional.cosine_similarity(
            graph_copy.float().flatten(), out_def.float().flatten(), dim=0
        ).item()
        assert cos_graph > 0.9995, f"graph cosine similarity too low: {cos_graph}"
        torch.testing.assert_close(
            graph_copy.float(), out_def.float(), atol=3e-2, rtol=5e-2
        )


def test_sm121_nvfp4_unmaterialized_matches_materialized_on_cuda():
    """Verify SM121 default unmaterialized M128 matches materialized M128 on GB10."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121 (GB10) hardware required")

    from b12x.moe import fused_moe as moe
    from b12x.preparation import PreparationSession, PreparedCall

    num_experts, hidden, inter, top_k, tokens = 64, 4096, 1536, 8, 2048
    gen = torch.Generator(device=device).manual_seed(29)
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden, inter // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w13_s = torch.full(
        (num_experts, 2 * inter, hidden // 16), 0x38, dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    w2_s = torch.full(
        (num_experts, hidden, inter // 16), 0x38, dtype=torch.uint8, device=device
    ).view(torch.float8_e4m3fn)
    a1 = torch.ones((num_experts,), dtype=torch.float32, device=device) * 0.02
    a2 = torch.ones((num_experts,), dtype=torch.float32, device=device) * 0.02
    in1 = torch.ones((1,), dtype=torch.float32, device=device)
    in2 = torch.ones((1,), dtype=torch.float32, device=device)

    wp = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    pw = moe.PackedWeights(
        w13=w13.clone(),
        w2=w2.clone(),
        w13_block_scales=w13_s.clone(),
        w2_block_scales=w2_s.clone(),
        w13_global_scales=a1,
        w2_global_scales=a2,
        input_scale=in1,
        intermediate_scale=in2,
    )
    experts = moe.prepare_weights(plan=wp, weights=pw)

    x = (
        torch.randn(
            (tokens, hidden), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    topk_ids = torch.randint(
        0, num_experts, (tokens, top_k), dtype=torch.int32, device=device, generator=gen
    )
    topk_w = torch.full(
        (tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
    )

    ep_def = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
    )
    def_cfg = TUNING.default_config(ep_def.query, identity)
    assert def_cfg.dynamic_tile_m == 128
    assert def_cfg.nvfp4_materialize_intermediate is False
    mat_cfg = replace(def_cfg, nvfp4_materialize_intermediate=True)
    ep_mat = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        override=mat_cfg,
    )

    def make_prep(state):
        to = torch.empty_like(x)
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in state.scratch.scratch_specs()
        )
        b = state.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=to,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(b), output=to, owners=(sc, b))

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        sess.prepare(
            (
                ep_def.request(name="sm121-unmat", prepare_call=make_prep),
                ep_mat.request(name="sm121-mat", prepare_call=make_prep),
            )
        )
        st_def = ep_def.prepared.state
        st_mat = ep_mat.prepared.state
        assert st_def.config.nvfp4_materialize_intermediate is False
        assert st_mat.config.nvfp4_materialize_intermediate is True

        out_def = torch.full_like(x, float("nan"))
        out_mat = torch.full_like(x, float("nan"))
        sc_def = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_def.scratch.scratch_specs()
        )
        sc_mat = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st_mat.scratch.scratch_specs()
        )
        b_def = st_def.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=out_def,
            scratch=sc_def,
            input_scales_static=True,
        )
        b_mat = st_mat.bind(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_w,
            output=out_mat,
            scratch=sc_mat,
            input_scales_static=True,
        )
        st_def.run(b_def)
        st_mat.run(b_mat)
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()
        assert torch.isfinite(out_mat).all()
        cos = torch.nn.functional.cosine_similarity(
            out_def.float().flatten(), out_mat.float().flatten(), dim=0
        ).item()
        assert cos > 0.9995, f"unmaterialized vs materialized cosine too low: {cos}"
        torch.testing.assert_close(
            out_def.float(), out_mat.float(), atol=3e-2, rtol=5e-2
        )


def test_sm121_w4a8_nvfp4_narrow_intermediate_stays_on_m64():
    """Keep narrow I=256 (r/e>=256) and I=128 (moderate r/e) on M64."""
    q_narrow_high = _moe_query(
        quant_mode="w4a8_nvfp4",
        activation="silu",
        num_experts=64,
        hidden_size=4096,
        intermediate_size=256,
        num_tokens=2048,
        top_k=8,
    )
    assert TUNING.default_config(q_narrow_high, GB10).dynamic_tile_m == 64

    q_narrow_mod = _moe_query(
        quant_mode="w4a8_nvfp4",
        activation="silu",
        num_experts=128,
        hidden_size=2048,
        intermediate_size=128,
        num_tokens=1024,
        top_k=8,
    )
    assert TUNING.default_config(q_narrow_mod, GB10).dynamic_tile_m == 64
