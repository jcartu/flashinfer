"""CUDA tests for SM120 split-lagged mHC, prequantized compact W4A8 MoE, and BF16 TC-GEMV split_k=5,10."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import (
    GemvConfig,
    GemvQuery,
    _tc_split_k_candidates,
)
from b12x.moe import fused_moe
from b12x.moe.fused_moe._binding_ops import (
    prepared_moe_out,
    prepared_moe_prequant_out,
    supports_prequant_mxfp8,
)
from b12x.norm import mhc
from b12x.norm.mhc import _impl as mhc_impl
from b12x.norm.mhc import _split_lagged as _split_lagged_mod
from b12x.norm.mhc._split_lagged import (
    SPLIT_LAGGED_MAX_TOKENS,
    compile_cluster_post_y_norm,
    compile_readonly_fn_sinkhorn,
    readonly_fn_wide_grid_ctas,
    split_lagged_cluster_size,
    split_lagged_partials_shape,
    supports_split_lagged,
)
from b12x.preparation import PreparationSession, PreparedCall


def _sm120_required():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip("SM120+ required for cluster split-lagged mHC")


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 4, 7, 8, 13, 16, 32, 64, 65, 127, 128])
@pytest.mark.parametrize("pre_only", [False, True])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_split_lagged_mhc_matches_reference_and_emits_bit_exact_mxfp8(
    hidden: int, tokens: int, pre_only: bool, norm_dtype: torch.dtype
):
    _sm120_required()
    if hidden != 5120 and (
        tokens not in (1, 8, 64, 128) or norm_dtype == torch.float32
    ):
        pytest.skip("reduced matrix for non-5120 hidden sizes")
    if (
        hidden == 5120
        and norm_dtype == torch.float32
        and tokens not in (1, 8, 16, 64, 128)
    ):
        pytest.skip("reduced matrix for FP32 norm weights")

    device = torch.device("cuda", torch.cuda.current_device())
    assert SPLIT_LAGGED_MAX_TOKENS == 256
    assert supports_split_lagged(device, tokens, hidden, norm_dtype)
    assert not supports_split_lagged(device, 0, hidden, norm_dtype)
    assert not supports_split_lagged(
        device, SPLIT_LAGGED_MAX_TOKENS + 1, hidden, norm_dtype
    )

    torch.manual_seed(1234 + hidden + tokens)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device)
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    pre_mix = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    )
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1
    norm_weight = (
        torch.randn(hidden, dtype=norm_dtype, device=device) * 0.2 + 1.0
    ).contiguous()

    op = "pre" if pre_only else "post_pre"
    inv = {
        "operation": op,
        "output_mode": "provided",
        "has_norm_weight": True,
        "norm_weight_dtype": "bfloat16" if norm_dtype == torch.bfloat16 else "float32",
        "expanded_residual": pre_only,
        "rms_eps": 1e-20,
        "hc_eps": 1e-6,
        "sinkhorn_iters": 20,
        "norm_eps": 1e-20,
        "lagged_mix": True,
    }
    plan = mhc.plan(
        mhc.Caps(device=device, max_tokens=tokens, hidden_size=hidden), invocation=inv
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    out_ref = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_ref = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    y_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    pre_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    entry = getattr(mhc_impl, f"_b12x_mhc_{op}_impl")
    inputs = (residual,) if pre_only else (x, residual, prev_post, prev_comb)

    def prepare(state):
        scratch = [
            torch.empty(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch_specs()
        ]
        binding = state.bind(
            scratch=scratch,
            tokens=tokens,
            pre_out=pre_ref,
            out=out_ref,
            post=post_ref,
            comb=comb_ref,
            y=y_ref,
        )
        return PreparedCall(
            run=lambda: entry(
                *inputs,
                fn,
                scale,
                bias,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_weight=norm_weight,
                norm_eps=1e-20,
                pre_mix=pre_mix,
                binding=binding,
                _state=state,
            )
        )

    session.prepare((plan.request(name="ref", prepare_call=prepare),))
    state = plan._prepared.state
    scratch = [
        torch.empty(spec.nbytes, dtype=spec.dtype, device=device)
        for spec in state.scratch_specs()
    ]
    binding = state.bind(
        scratch=scratch,
        tokens=tokens,
        pre_out=pre_ref,
        out=out_ref,
        post=post_ref,
        comb=comb_ref,
        y=y_ref,
    )
    entry(
        *inputs,
        fn,
        scale,
        bias,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_weight=norm_weight,
        norm_eps=1e-20,
        pre_mix=pre_mix,
        binding=binding,
        _state=state,
    )

    ordinal = int(device.index or 0)
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        pre_only,
        1e-20,
        norm_dtype,
        cluster_size=split_lagged_cluster_size(tokens),
        emit_mxfp8=True,
    )
    fn_sink_runner = compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        1e-20,
        1e-6,
        20,
        max_tokens=8 if tokens <= 8 else SPLIT_LAGGED_MAX_TOKENS,
    )
    load_programs(post_y_runner)
    load_programs(fn_sink_runner)

    out_new = torch.empty_like(out_ref)
    y_new = torch.empty_like(y_ref)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    pre_new = torch.empty_like(pre_ref)
    post_new = torch.empty_like(post_ref)
    comb_new = torch.empty_like(comb_ref)

    post_y_runner(
        None if pre_only else x,
        residual,
        None if pre_only else prev_post,
        None if pre_only else prev_comb,
        pre_mix,
        norm_weight,
        out_new,
        y_new,
        a_values=a_values,
        a_scales=a_scales,
    )
    fn_sink_runner(out_new, fn, scale, bias, partials, pre_new, post_new, comb_new)

    av_ref = torch.empty_like(a_values)
    as_ref = torch.empty_like(a_scales)
    am_ref = torch.empty(
        ((tokens + 127) // 128 * ((hidden + 127) // 128) * 512,),
        dtype=torch.uint8,
        device=device,
    )
    quantize_mxfp8_rows_cute(y_new, av_ref, as_ref, am_ref, expected_m=tokens)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_new.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y_new.float(), y_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pre_new, pre_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(post_new, post_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(comb_new, comb_ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(a_values, av_ref)
    assert torch.equal(a_scales, as_ref)

    # Feeding the exact reference residual_out proves ReadOnlyFnPartial + _SplitFinalize
    # matches _FusedPartial + _FusedFinalize to 0 ULP when both launch one CTA per K-tile
    # (M > 8, wide_grid_ctas == hidden // 32, and reference projection_k_splits == hidden // 32),
    # and within <= 1e-5 when either side folds multiple K-tiles per CTA.
    sm_count = _split_lagged_mod._available_sm_count(ordinal)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    full_k_tiles = hidden // 32
    uses_full_wide_grid = readonly_fn_wide_grid_ctas(hidden, sm_count) == full_k_tiles
    ref_full_k_tiles = (
        plan._prepared.selection.config.projection_k_splits == full_k_tiles
    )
    fn_sink_runner(out_ref, fn, scale, bias, partials, pre_new, post_new, comb_new)
    torch.cuda.synchronize()
    if tokens > 8 and uses_full_wide_grid and ref_full_k_tiles:
        assert torch.equal(pre_new, pre_ref)
        assert torch.equal(post_new, post_ref)
        assert torch.equal(comb_new, comb_ref)
    else:
        torch.testing.assert_close(pre_new, pre_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(post_new, post_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(comb_new, comb_ref, atol=1e-5, rtol=1e-5)
        if tokens > 8 and ref_full_k_tiles:
            partials_full = torch.empty(
                split_lagged_partials_shape(tokens, hidden, k_steps=1),
                dtype=torch.float32,
                device=device,
            )
            full_grid_runner = compile_readonly_fn_sinkhorn(
                ordinal,
                hidden,
                1e-20,
                1e-6,
                20,
                max_tokens=SPLIT_LAGGED_MAX_TOKENS,
                wide_grid_ctas=full_k_tiles,
            )
            load_programs(full_grid_runner)
            full_grid_runner(
                out_ref, fn, scale, bias, partials_full, pre_new, post_new, comb_new
            )
            torch.cuda.synchronize()
            assert torch.equal(pre_new, pre_ref)
            assert torch.equal(post_new, post_ref)
            assert torch.equal(comb_new, comb_ref)


@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 64, 128])
def test_split_lagged_mhc_cuda_graph_replay_and_live_mutation(tokens: int):
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    hidden = 5120
    ordinal = int(device.index or 0)

    # Exercise default auto-dispatched runners (cluster_size=None, max_tokens=None).
    post_y_runner = compile_cluster_post_y_norm(
        ordinal, hidden, False, 1e-20, torch.bfloat16, emit_mxfp8=True
    )
    fn_sink_runner = compile_readonly_fn_sinkhorn(ordinal, hidden, 1e-20, 1e-6, 20)
    load_programs(post_y_runner)
    load_programs(fn_sink_runner)

    def make_inputs(seed: int):
        torch.manual_seed(seed)
        return (
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5,
            torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5,
            torch.rand(tokens, 4, dtype=torch.float32, device=device),
            torch.softmax(
                torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
            ),
            torch.softmax(
                torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
            ),
        )

    torch.manual_seed(9001 + tokens)
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1
    norm_weight = (
        torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ).contiguous()

    x, residual, prev_post, prev_comb, pre_mix = make_inputs(500 + tokens)
    out = torch.empty_like(residual)
    y = torch.empty_like(x)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    pre_out = torch.empty_like(pre_mix)
    post_out = torch.empty_like(prev_post)
    comb_out = torch.empty_like(prev_comb)

    main_stream = torch.cuda.Stream(device=device)
    aux_stream = torch.cuda.Stream(device=device)

    def run_step():
        post_y_runner(
            x,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            a_values=a_values,
            a_scales=a_scales,
            stream=main_stream,
        )
        aux_stream.wait_stream(main_stream)
        with torch.cuda.stream(aux_stream):
            fn_sink_runner(
                out,
                fn,
                scale,
                bias,
                partials,
                pre_out,
                post_out,
                comb_out,
                stream=aux_stream,
            )
        main_stream.wait_stream(aux_stream)

    torch.cuda.synchronize()
    with torch.cuda.stream(main_stream):
        run_step()
    torch.cuda.synchronize()
    eager1 = tuple(
        t.clone() for t in (out, y, a_values, a_scales, pre_out, post_out, comb_out)
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main_stream):
        run_step()
    with torch.cuda.stream(main_stream):
        graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(
        (out, y, a_values, a_scales, pre_out, post_out, comb_out), eager1, strict=True
    ):
        assert torch.equal(actual, expected)

    # Mutate live inputs in-place on main_stream and verify graph replay matches fresh eager outputs.
    x2, r2, pp2, pc2, pm2 = make_inputs(700 + tokens)
    torch.cuda.synchronize()
    with torch.cuda.stream(main_stream):
        x.copy_(x2)
        residual.copy_(r2)
        prev_post.copy_(pp2)
        prev_comb.copy_(pc2)
        pre_mix.copy_(pm2)
        graph.replay()
    torch.cuda.synchronize()
    replayed2 = tuple(
        t.clone() for t in (out, y, a_values, a_scales, pre_out, post_out, comb_out)
    )
    assert not torch.equal(replayed2[0], eager1[0])
    assert not torch.equal(replayed2[4], eager1[4])

    with torch.cuda.stream(main_stream):
        run_step()
    torch.cuda.synchronize()
    for actual, expected in zip(
        replayed2,
        (out, y, a_values, a_scales, pre_out, post_out, comb_out),
        strict=True,
    ):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
def test_compact_micro_moe_prequant_mxfp8_is_bit_exact(tokens: int):
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(404 + tokens)
    num_experts, hidden, inter, top_k = 64, 5120, 192, 6
    w1_fp4 = torch.randint(
        0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.randint(
        0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device
    )
    w1_sc = torch.randint(
        124,
        130,
        (num_experts, 2 * inter, hidden // 32),
        dtype=torch.uint8,
        device=device,
    )
    w2_sc = torch.randint(
        124, 130, (num_experts, hidden, inter // 32), dtype=torch.uint8, device=device
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4,
            w2=w2_fp4,
            w13_block_scales=w1_sc,
            w2_block_scales=w2_sc,
            w13_global_scales=ones,
            w2_global_scales=ones,
        ),
    )

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device)
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    )
    pre_mix = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    )
    norm_w = (
        torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ).contiguous()
    res_out = torch.empty_like(residual)
    y_norm = torch.empty_like(x)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

    runner = compile_cluster_post_y_norm(
        int(device.index or 0), hidden, False, 1e-20, torch.bfloat16, emit_mxfp8=True
    )
    load_programs(runner)
    runner(
        x,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_w,
        res_out,
        y_norm,
        a_values,
        a_scales,
    )

    ids = torch.randint(
        0, num_experts, (tokens, top_k), dtype=torch.int32, device=device
    )
    weights = torch.softmax(
        torch.randn(tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )
    out_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_prequant = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
    )
    session = PreparationSession(compile_workers=0, autotune=False)

    def prepare(state):
        sc = [
            torch.empty(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        binding = state.bind(
            a=y_norm,
            topk_ids=ids,
            topk_weights=weights,
            output=out_ref,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(binding))

    session.prepare((plan.request(name=f"moe_{tokens}", prepare_call=prepare),))
    assert supports_prequant_mxfp8(plan, tokens)
    scratch = torch.empty(
        plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
    )
    prepared_moe_out(
        y_norm,
        weights,
        ids,
        out_ref,
        scratch,
        [],
        [],
        plan.handle,
        True,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
    )
    prepared_moe_prequant_out(
        y_norm,
        a_values,
        a_scales,
        weights,
        ids,
        out_prequant,
        scratch,
        [],
        [],
        plan.handle,
        True,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_prequant, out_ref)


@pytest.mark.parametrize("split_k", [5, 10])
def test_bf16_tc_gemv_router_split_k_5_and_10(split_k: int):
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        output_dtype="float32",
        max_rows=8,
        in_features=5120,
        out_features=384,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
    )
    assert split_k in _tc_split_k_candidates(query)
    torch.manual_seed(77 + split_k)
    x = torch.randn(8, 5120, dtype=torch.bfloat16, device=device) * 0.5
    w = torch.randn(384, 5120, dtype=torch.bfloat16, device=device) * 0.05
    out = torch.empty(8, 384, dtype=torch.float32, device=device)
    plan = bf16_gemv.plan(query, override=GemvConfig(backend="tc", split_k=split_k))
    session = PreparationSession(compile_workers=0)
    session.prepare(
        (
            plan.request(
                name=f"router_sk{split_k}",
                prepare_call=lambda st: PreparedCall(run=lambda: st.run(x, w, out=out)),
            ),
        )
    )
    plan._prepared.state.run(x, w, out=out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x.float() @ w.float().T, atol=5e-2, rtol=1e-2)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 6, 8])
def test_readonly_fn_m8_capped_grid_matches_reference_and_replays_graph(
    hidden: int, tokens: int
):
    from b12x.norm.mhc._split_lagged import readonly_fn_m8_grid_ctas

    assert readonly_fn_m8_grid_ctas(hidden, 48) == 40
    assert readonly_fn_m8_grid_ctas(hidden, 188) == (hidden // 32) // 2

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(1400 + hidden + tokens)
    residual_out = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden, k_steps=1),
        dtype=torch.float32,
        device=device,
    )
    pre_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_full = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_cap = torch.empty_like(pre_full)
    post_cap = torch.empty_like(post_full)
    comb_cap = torch.empty_like(comb_full)

    runner_full = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=8, m8_grid_ctas=hidden // 32
    )
    runner_cap = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=8, m8_grid_ctas=40
    )
    load_programs(runner_full)
    load_programs(runner_cap)

    runner_full(residual_out, fn, scale, bias, partials, pre_full, post_full, comb_full)
    runner_cap(residual_out, fn, scale, bias, partials, pre_cap, post_cap, comb_cap)
    torch.cuda.synchronize()
    torch.testing.assert_close(pre_cap, pre_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_cap, post_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_cap, comb_full, atol=2e-5, rtol=2e-5)

    eager = (pre_cap.clone(), post_cap.clone(), comb_cap.clone())
    pre_cap.zero_()
    post_cap.zero_()
    comb_cap.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner_cap(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_cap,
            post_cap,
            comb_cap,
            stream=stream,
        )
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip((pre_cap, post_cap, comb_cap), eager, strict=True):
        assert torch.equal(actual, expected)


def test_readonly_fn_wide_grid_cap_and_lagged_tma_threshold():
    from b12x.norm.mhc import _split_lagged as split_lagged
    from b12x.norm.mhc import _tuning as mhc_tuning

    assert mhc_tuning._LAGGED_TMA_MIN_TOKENS == 256
    assert mhc_tuning.TUNING.candidate_contract_version == 45

    for hidden in (4096, 5120, 7168):
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 48) == 40
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 52) == 48
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 64) == 56
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 40) == 32
        assert (
            split_lagged.readonly_fn_wide_grid_ctas(hidden, 128) == (hidden // 32) // 2
        )
        assert (
            split_lagged.readonly_fn_wide_grid_ctas(hidden, 188) == (hidden // 32) // 2
        )
        for sm_count in (40, 48, 52, 64):
            ctas = split_lagged.readonly_fn_wide_grid_ctas(hidden, sm_count)
            assert sm_count - ctas >= 4
            assert ctas % 8 == 0

    partial = split_lagged.ReadOnlyFnPartial(5120, num_partials=40)
    assert partial.num_partials == 40
    assert partial.splits == 40
    assert partial.max_iters == 4
    finalize = split_lagged._SplitFinalize(5120, 1e-6, 1e-6, 20, num_partials=40)
    assert finalize.splits == 40
    assert finalize.num_warps == 8
    assert finalize.splits_per_warp == 5

    with pytest.raises(ValueError, match="num_partials"):
        split_lagged.ReadOnlyFnPartial(5120, num_partials=161)
    with pytest.raises(ValueError, match="positive num_partials"):
        split_lagged._SplitFinalize(5120, 1e-6, 1e-6, 20, num_partials=0)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [9, 24, 64])
def test_readonly_fn_wide_capped_grid_matches_reference_and_replays_graph(
    hidden: int, tokens: int
):
    from b12x.norm.mhc._split_lagged import readonly_fn_wide_grid_ctas

    assert readonly_fn_wide_grid_ctas(hidden, 48) == 40
    assert readonly_fn_wide_grid_ctas(hidden, 188) == (hidden // 32) // 2

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(1500 + hidden + tokens)
    residual_out = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden, k_steps=1),
        dtype=torch.float32,
        device=device,
    )
    pre_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_full = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_cap = torch.empty_like(pre_full)
    post_cap = torch.empty_like(post_full)
    comb_cap = torch.empty_like(comb_full)

    runner_full = compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        1e-20,
        1e-6,
        20,
        max_tokens=tokens,
        wide_grid_ctas=hidden // 32,
    )
    runner_cap = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=tokens, wide_grid_ctas=40
    )
    load_programs(runner_full)
    load_programs(runner_cap)

    runner_full(residual_out, fn, scale, bias, partials, pre_full, post_full, comb_full)
    runner_cap(residual_out, fn, scale, bias, partials, pre_cap, post_cap, comb_cap)
    torch.cuda.synchronize()
    torch.testing.assert_close(pre_cap, pre_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_cap, post_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_cap, comb_full, atol=2e-5, rtol=2e-5)

    eager = (pre_cap.clone(), post_cap.clone(), comb_cap.clone())
    pre_cap.zero_()
    post_cap.zero_()
    comb_cap.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner_cap(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_cap,
            post_cap,
            comb_cap,
            stream=stream,
        )
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip((pre_cap, post_cap, comb_cap), eager, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 2, 4, 7, 8, 9, 16])
def test_readonly_fn_fused_m18_matches_reference_and_replays_graph(
    hidden: int, tokens: int
):
    from b12x.norm.mhc._split_lagged import (
        SPLIT_LAGGED_FUSED_MAX_TOKENS,
        readonly_fn_fused_m18_grid_ctas,
    )

    assert SPLIT_LAGGED_FUSED_MAX_TOKENS == 8
    assert readonly_fn_fused_m18_grid_ctas(5120, 188) == 80
    assert readonly_fn_fused_m18_grid_ctas(4096, 188) == 64
    assert readonly_fn_fused_m18_grid_ctas(7168, 188) == 56
    assert (hidden // 32) % readonly_fn_fused_m18_grid_ctas(hidden, 48) == 0

    if hidden != 5120 and tokens not in (1, 8):
        pytest.skip("reduced matrix for non-5120 hidden sizes")

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(2400 + hidden + tokens)
    residual_out = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    arrive_counter = torch.zeros((1,), dtype=torch.int32, device=device)
    pre_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_ref = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_fused = torch.empty_like(pre_ref)
    post_fused = torch.empty_like(post_ref)
    comb_fused = torch.empty_like(comb_ref)

    runner = compile_readonly_fn_sinkhorn(ordinal, hidden, 1e-20, 1e-6, 20)
    load_programs(runner)

    # 2-kernel baseline (arrive_counter=None) vs single-launch ReadOnlyFnFusedM18
    runner(residual_out, fn, scale, bias, partials, pre_ref, post_ref, comb_ref)
    runner(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_fused,
        post_fused,
        comb_fused,
        arrive_counter=arrive_counter,
    )
    torch.cuda.synchronize()
    assert int(arrive_counter.item()) == 0
    torch.testing.assert_close(pre_fused, pre_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_fused, post_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_fused, comb_ref, atol=2e-5, rtol=2e-5)

    # 100 consecutive CUDA-graph replays verify counter reset and deterministic output
    eager = (pre_fused.clone(), post_fused.clone(), comb_fused.clone())
    pre_fused.zero_()
    post_fused.zero_()
    comb_fused.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_fused,
            post_fused,
            comb_fused,
            stream=stream,
            arrive_counter=arrive_counter,
        )
    with torch.cuda.stream(stream):
        for _ in range(100):
            graph.replay()
    torch.cuda.synchronize()
    assert int(arrive_counter.item()) == 0
    for actual, expected in zip(
        (pre_fused, post_fused, comb_fused), eager, strict=True
    ):
        assert torch.equal(actual, expected)
