"""Parity, multi-wave bypass, inactive-row, and CUDA-graph tests for NVFP4 direct-pool prefill."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from b12x._lib.compiler import compile_cache_info
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe import fused_moe
from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
    compile_nvfp4_prefill_direct_pool_prepare,
    compile_nvfp4_prefill_direct_pool_wave,
    nvfp4_prefill_direct_pool_scratch_nbytes,
    nvfp4_prefill_direct_pool_supported,
)
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
from ..conftest import require_b12x


@contextmanager
def _prepare_ref_binding(
    *,
    a: torch.Tensor,
    experts: object,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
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
        name="nvfp4-prefill-ref",
        prepare_call=prepare_call,
    )
    session = PreparationSession(device=a.device, autotune=False, compile_workers=2)
    result = session.prepare((request,))
    prepared_state = require_prepared(request.plan, "moe.decode")
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        for spec in prepared_state.scratch.scratch_specs()
    )
    try:
        yield fused_moe.bind(
            request.plan,
            scratch=scratch,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            fast_math=bool(fast_math),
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
    distinct_a1_gscale: bool = False,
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
        torch.empty(
            (num_experts, 2 * intermediate_size, hidden_size // 16),
            dtype=torch.float32,
            device=device,
        )
        .uniform_(0.25, 1.5, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    w2_s = swizzle_block_scale(
        torch.empty(
            (num_experts, hidden_size, intermediate_size // 16),
            dtype=torch.float32,
            device=device,
        )
        .uniform_(0.25, 1.5, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    if distinct_a1_gscale:
        a1_gs = torch.empty(
            (num_experts,), dtype=torch.float32, device=device
        ).uniform_(0.5, 2.0, generator=gen)
    else:
        a1_gs = torch.full((num_experts,), 1.25, dtype=torch.float32, device=device)
    a2_gs = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.5, 2.0, generator=gen
    )
    w1_alpha = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.05, 0.25, generator=gen
    )
    w2_alpha = torch.empty((num_experts,), dtype=torch.float32, device=device).uniform_(
        0.05, 0.25, generator=gen
    )
    return w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs


def _pack_slabs(w1_fp4, w2_fp4, w1_s, w2_s):
    num_experts = int(w1_fp4.shape[0])
    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    b_w1s = w1_s[0].nbytes
    b_w2s = w2_s[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    off_w1 = 0
    off_w2 = b_w1
    off_w1s = off_w2 + b_w2
    off_w2s = off_w1s + b_w1s
    slabs = torch.zeros(
        (num_experts, slab_bytes), dtype=torch.uint8, device=w1_fp4.device
    )
    for e in range(num_experts):
        slabs[e, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        slabs[e, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
        slabs[e, off_w1s : off_w1s + b_w1s].copy_(
            w1_s[e].contiguous().view(torch.uint8).view(-1)
        )
        slabs[e, off_w2s : off_w2s + b_w2s].copy_(
            w2_s[e].contiguous().view(torch.uint8).view(-1)
        )
    return slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


@pytest.mark.parametrize("m", [16, 42, 97, 256])
@pytest.mark.parametrize("w13_layout", ["w13", "w31"])
@pytest.mark.parametrize("source_tile_m", [64, 128])
def test_nvfp4_prefill_direct_pool_single_pass_and_masked_rows(
    m: int, w13_layout: str, source_tile_m: int
) -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k = 48, 2560, 640, 10
    assert nvfp4_prefill_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        w13_layout=w13_layout,
        source_tile_m=source_tile_m,
    )

    distinct_a1 = source_tile_m == 128
    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts,
        hidden_size,
        intermediate_size,
        device,
        seed=100 + m + (7 if w13_layout == "w31" else 0),
        distinct_a1_gscale=distinct_a1,
    )
    torch.manual_seed(200 + m)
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
        w13_layout=w13_layout,
        quant_mode="nvfp4",
    )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    # Mask trailing tokens to test inactive-row handling.
    live_m = max(1, m - 3)
    topk_ids[live_m:] = -1
    topk_weights[live_m:] = 0.0

    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as binding:
        fused_moe.run(binding=binding)

    slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )
    pool_slots = num_experts + 8
    pool = torch.zeros((pool_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.randperm(pool_slots, device=device)[:num_experts].to(torch.int32)
    for e in range(num_experts):
        pool[int(perm[e].item())].copy_(slabs[e])

    scratch_bytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k, num_experts, source_tile_m
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    expert_tile_base = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    active_flag = torch.tensor([1], dtype=torch.int32, device=device)
    out_pool = torch.full((m, hidden_size), 5.0, dtype=torch.bfloat16, device=device)

    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_pool,
        num_experts,
        intermediate_size,
        source_tile_m,
        not distinct_a1,
        True,
    )
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool,
        expert_tile_base,
        perm,
        active_flag,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_pool,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        w13_layout,
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert _cos(out_pool[:live_m], out_ref[:live_m]) >= 0.9999
    assert float(out_pool[live_m:].abs().max().item()) == 0.0


def test_nvfp4_prefill_direct_pool_multi_wave_and_cuda_graph() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    num_experts, hidden_size, intermediate_size, top_k, m = 64, 2560, 640, 10, 512
    source_tile_m = 64

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=777
    )
    torch.manual_seed(888)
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
        w13_layout="w13",
        quant_mode="nvfp4",
    )

    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int64, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as binding:
        fused_moe.run(binding=binding)

    slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )

    # Simulate partial VRAM residency: 22 resident experts + double-buffered
    # 16-slot bypass ring (wave_cap = 8) inside DEVICE_POOL.
    n_res = 22
    wave_cap = 8
    bypass_base = n_res
    pool = torch.zeros(
        (n_res + 2 * wave_cap, slab_bytes), dtype=torch.uint8, device=device
    )
    res_slot_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    for e in range(n_res):
        pool[e].copy_(slabs[e])
        res_slot_map[e] = e

    scratch_bytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k, num_experts, source_tile_m
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    expert_tile_base = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    out_wave = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    flag_one = torch.tensor([1], dtype=torch.int32, device=device)
    flag_zero = torch.tensor([0], dtype=torch.int32, device=device)

    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_wave,
        num_experts,
        intermediate_size,
        source_tile_m,
        True,
        True,
    )
    # Pass 0: resident experts.
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool,
        expert_tile_base,
        res_slot_map,
        flag_one,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_wave,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    # Cold waves cycling through bypass_ring[0] and bypass_ring[1].
    cold = list(range(n_res, num_experts))
    wave_slot_map = torch.empty((num_experts,), dtype=torch.int32, device=device)
    for w_idx, start in enumerate(range(0, len(cold), wave_cap)):
        batch = cold[start : start + wave_cap]
        ring_base = bypass_base + (w_idx & 1) * wave_cap
        wave_slot_map.fill_(-1)
        for i, e in enumerate(batch):
            pool[ring_base + i].copy_(slabs[e])
            wave_slot_map[e] = ring_base + i
        torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
            pool,
            expert_tile_base,
            wave_slot_map,
            flag_one,
            w1_alpha,
            a2_gs,
            w2_alpha,
            scratch,
            out_wave,
            m,
            hidden_size,
            intermediate_size,
            top_k,
            num_experts,
            slab_bytes,
            off_w1,
            off_w2,
            off_w1s,
            off_w2s,
            "w13",
            source_tile_m,
            1.0e38,
            False,
            True,
        )
    # Trailing no-op wave with sentinel slots must not read out of bounds or corrupt output.
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool,
        expert_tile_base,
        bad_slots,
        flag_zero,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_wave,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert _cos(out_wave, out_ref) >= 0.9999

    # Verify tighter parity (>= 0.99999) against b12x's split-materialized NVFP4
    # path, which shares the BF16-staged Phase 1/2 arithmetic.
    object.__setattr__(experts._impl, "immutable_input_scales", True)
    object.__setattr__(experts._impl, "_uniform_a1_scale", True)
    out_mat = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    mat_decl = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=m, top_k=top_k),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False, deterministic_output=False
        ),
        invocation=FrozenMapping({"fast_math": True}),
    )
    mat_cfg = fused_moe.MoeDecodeConfig(
        backend="dynamic",
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        nvfp4_materialize_intermediate=True,
        nvfp4_share_input=True,
        route_planner="internal",
        max_active_clusters=None,
    )
    mat_req = mat_decl.request(
        name="nvfp4-prefill-mat-ref",
        prepare_call=lambda st: PreparedCall(
            run=lambda: None, produce=lambda: None, owners=()
        ),
    )
    mat_sess = PreparationSession(device=device, autotune=False, compile_workers=1)
    mat_res = mat_sess.prepare(
        (mat_req,),
        selected_configs={
            p: mat_cfg for p in (getattr(mat_decl, "children", None) or (mat_decl,))
        },
    )
    mat_state = require_prepared(mat_req.plan, "moe.decode")
    mat_sc = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=s.device)
        for s in mat_state.scratch.scratch_specs()
    )
    mat_bind = fused_moe.bind(
        mat_req.plan,
        scratch=mat_sc,
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_mat,
        fast_math=True,
    )
    fused_moe.run(binding=mat_bind)
    torch.cuda.synchronize()
    mat_res.close()
    mat_sess.close()
    assert _cos(out_wave, out_mat) >= 0.99999

    # CUDA graph capture + replay must incur zero compile misses.
    compile_nvfp4_prefill_direct_pool_prepare(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=topk_ids.dtype,
        weights_dtype=topk_weights.dtype,
        source_tile_m=source_tile_m,
        share_a1_gscale=True,
        fast_math=True,
        device_ordinal=0,
    )
    compile_nvfp4_prefill_direct_pool_wave(
        m=m,
        k=hidden_size,
        inter=intermediate_size,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout="w13",
        source_tile_m=source_tile_m,
        per_expert_a2=True,
        fast_math=True,
        device_ordinal=0,
    )
    full_pool = slabs
    full_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    out_graph = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    misses_before = compile_cache_info()["compile_misses"]
    with kernel_resolution_guard("nvfp4_prefill_direct_pool graph replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
                x,
                topk_ids,
                topk_weights,
                a1_gs,
                scratch,
                expert_tile_base,
                out_graph,
                num_experts,
                intermediate_size,
                source_tile_m,
                True,
                True,
            )
            torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                full_pool,
                expert_tile_base,
                full_map,
                flag_one,
                w1_alpha,
                a2_gs,
                w2_alpha,
                scratch,
                out_graph,
                m,
                hidden_size,
                intermediate_size,
                top_k,
                num_experts,
                slab_bytes,
                off_w1,
                off_w2,
                off_w1s,
                off_w2s,
                "w13",
                source_tile_m,
                1.0e38,
                False,
                True,
            )
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    assert compile_cache_info()["compile_misses"] == misses_before
    assert _cos(out_graph, out_mat) >= 0.99999
    del graph

    # Verify num_valid_tokens masks trailing rows even when topk_ids is unmasked.
    live_n = 73
    nv_tensor = torch.tensor([live_n], dtype=torch.int32, device=device)
    out_nv = torch.full((m, hidden_size), 9.0, dtype=torch.bfloat16, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_nv,
        num_experts,
        intermediate_size,
        source_tile_m,
        True,
        True,
        nv_tensor,
    )
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        full_pool,
        expert_tile_base,
        full_map,
        flag_one,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_nv,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab_bytes,
        off_w1,
        off_w2,
        off_w1s,
        off_w2s,
        "w13",
        source_tile_m,
        1.0e38,
        False,
        True,
    )
    torch.cuda.synchronize()
    assert _cos(out_nv[:live_n], out_mat[:live_n]) >= 0.99999
    assert float(out_nv[live_n:].abs().max().item()) == 0.0


def _pack_two_tensor_slabs(w1_fp4: torch.Tensor, w2_fp4: torch.Tensor):
    num_experts = int(w1_fp4.shape[0])
    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + 4095) // 4096) * 4096
    off_w1 = 0
    off_w2 = b_w1
    slabs = torch.zeros(
        (num_experts, slab_bytes), dtype=torch.uint8, device=w1_fp4.device
    )
    for e in range(num_experts):
        slabs[e, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        slabs[e, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))
    return slabs, slab_bytes, off_w1, off_w2


def test_nvfp4_prefill_direct_pool_csf_contracts_and_phase2_deps() -> None:
    """CPU-only contract checks for prefill direct-pool inline CSF validation and narrow deps."""
    from b12x._lib.compiler import _PACKAGE_ROOT
    from b12x._lib.quant.csf_blocks import BlockStorageLayout
    from b12x._lib.source_dependencies import callable_sources, source_dependencies
    from b12x.moe._shared.kernels import nvfp4_decode_tc as tc_mod
    from b12x.moe._shared.kernels.nvfp4_phase2 import Nvfp4MaterializedPhase2Kernel
    from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
        launch_nvfp4_prefill_direct_pool_wave,
    )

    # Support predicate accepts any k % 128 == 0 and inter % 128 == 0 for inline CSF.
    assert nvfp4_prefill_direct_pool_supported(
        k=384, inter=128, m=16, top_k=2, csf_inline_scales=True
    )
    assert nvfp4_prefill_direct_pool_supported(
        k=2560, inter=640, m=64, top_k=8, csf_inline_scales=True
    )
    assert not nvfp4_prefill_direct_pool_supported(
        k=192, inter=128, m=16, top_k=2, csf_inline_scales=True
    )
    assert not nvfp4_prefill_direct_pool_supported(
        k=256, inter=128, m=16, top_k=2, split_fc1_scales=True, csf_inline_scales=True
    )

    # Phase-2 kernel source closure must not pull in nvfp4_phase1.py.
    dep_graph = source_dependencies(_PACKAGE_ROOT)
    p2_closure = {
        path.name
        for mod, root_path in callable_sources(
            Nvfp4MaterializedPhase2Kernel, _PACKAGE_ROOT
        )
        for _, path in dep_graph.closure(mod, root_path)
    }
    assert "nvfp4_phase1.py" not in p2_closure

    m, k, inter, top_k, num_experts = 16, 256, 128, 2, 4
    layout13 = BlockStorageLayout(2 * inter, k // 16, num_experts, "nvfp4", True)
    layout2 = BlockStorageLayout(k, inter // 16, num_experts, "nvfp4", True)
    valid_13 = torch.zeros(layout13.source_records, dtype=torch.uint8)
    valid_13[:8].view(torch.int64).fill_(layout13.source_records)
    valid_2 = torch.zeros(layout2.source_records, dtype=torch.uint8)
    valid_2[:8].view(torch.int64).fill_(layout2.source_records)

    dummy_pool = torch.zeros((num_experts, 4096), dtype=torch.uint8)
    dummy_base = torch.zeros((num_experts + 1,), dtype=torch.int32)
    dummy_smap = torch.arange(num_experts, dtype=torch.int32)
    dummy_flag = torch.tensor([1], dtype=torch.int32)
    dummy_f32 = torch.ones((num_experts,), dtype=torch.float32)
    dummy_scratch = torch.zeros((16,), dtype=torch.uint8)
    dummy_out = torch.zeros((m, k), dtype=torch.bfloat16)

    def _call_wave(csf_w1s, csf_w2s, *, validated=False):
        launch_nvfp4_prefill_direct_pool_wave(
            device_pool=dummy_pool,
            expert_tile_base=dummy_base,
            slot_map=dummy_smap,
            active_flag=dummy_flag,
            w1_alphas=dummy_f32,
            a2_gscale=dummy_f32,
            w2_alphas=dummy_f32,
            scratch=dummy_scratch,
            output=dummy_out,
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            slab_bytes=4096,
            off_w1=0,
            off_w2=2048,
            off_w1s=0,
            off_w2s=0,
            csf_w1s=csf_w1s,
            csf_w2s=csf_w2s,
            csf_scales_validated=validated,
        )

    # Pairing checks.
    for bad_pair in ((valid_13, None), (None, valid_2)):
        with pytest.raises(ValueError, match="both be provided or both omitted"):
            _call_wave(*bad_pair)

    # Structural checks: wrong dtype, wrong ndim, non-contiguous, too small.
    with pytest.raises(ValueError, match="16-byte aligned"):
        _call_wave(valid_13.to(torch.int32), valid_2)
    with pytest.raises(ValueError, match="16-byte aligned"):
        _call_wave(valid_13.view(1, -1), valid_2)
    with pytest.raises(ValueError, match="16-byte aligned"):
        _call_wave(
            torch.zeros(layout13.source_records * 2, dtype=torch.uint8)[::2], valid_2
        )
    with pytest.raises(ValueError, match="at least"):
        _call_wave(
            torch.zeros(layout13.source_records - 16, dtype=torch.uint8), valid_2
        )

    # Header/bounds checks: invalid value_offset, truncation, bad prefix, bad position >= 512.
    bad_hdr = valid_13.clone()
    bad_hdr[:8].view(torch.int64).fill_(layout13.source_records + 1)
    with pytest.raises(ValueError, match="invalid value_offset"):
        _call_wave(bad_hdr, valid_2)

    truncated = torch.zeros(layout13.source_records + 2, dtype=torch.uint8)
    truncated[:8].view(torch.int64).fill_(layout13.source_records + 2)
    with pytest.raises(ValueError, match="truncated"):
        _call_wave(truncated, valid_2)

    bad_prefix = valid_13.clone()
    bad_prefix[layout13.offsets + 2 : layout13.offsets + 4].view(torch.int16).fill_(1)
    with pytest.raises(ValueError, match="out-of-bounds or non-monotonic"):
        _call_wave(bad_prefix, valid_2)

    bad_pos = torch.zeros(layout13.source_records + 3, dtype=torch.uint8)
    bad_pos[:8].view(torch.int64).fill_(layout13.source_records + 2)
    bad_pos[layout13.source_records : layout13.source_records + 2].view(
        torch.uint16
    ).fill_(512)
    with pytest.raises(ValueError, match="out-of-bounds exception position"):
        _call_wave(bad_pos, valid_2)

    # Fail-closed CUDA graph capture check through custom op as well.
    orig_cap = tc_mod._is_cuda_stream_capturing
    try:
        tc_mod._is_cuda_stream_capturing = lambda _dev: True
        with pytest.raises(
            ValueError, match="must be validated before CUDA graph capture"
        ):
            torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                dummy_pool,
                dummy_base,
                dummy_smap,
                dummy_flag,
                dummy_f32,
                dummy_f32,
                dummy_f32,
                dummy_scratch,
                dummy_out,
                m,
                k,
                inter,
                top_k,
                num_experts,
                4096,
                0,
                2048,
                0,
                0,
                "w13",
                64,
                1.0e38,
                False,
                True,
                valid_13,
                valid_2,
            )
    finally:
        tc_mod._is_cuda_stream_capturing = orig_cap


@pytest.mark.parametrize(
    "hidden_size,intermediate_size,w13_layout,source_tile_m",
    [
        (384, 128, "w13", 64),
        (2560, 640, "w13", 64),
        (2560, 640, "w31", 128),
    ],
)
def test_nvfp4_prefill_direct_pool_csf_inline_parity_and_graph(
    hidden_size: int,
    intermediate_size: int,
    w13_layout: str,
    source_tile_m: int,
) -> None:
    """Verify resident-CSF 2-tensor [w1|w2] direct-pool prefill waves and CUDA graph replay."""
    require_b12x()
    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x.loader._csf_source import upload_csf_planes
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        validate_nvfp4_csf_inline_pair,
    )
    from .test_nvfp4_csf import compress_fixture
    from .test_nvfp4_decode_tc import (
        _csf_group_record_count,
        _inject_csf_exception_regimes,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    num_experts = 8 if hidden_size == 384 else 24
    top_k = 4 if hidden_size == 384 else 8
    m = 64 if hidden_size == 384 else 160

    assert nvfp4_prefill_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        w13_layout=w13_layout,
        source_tile_m=source_tile_m,
        csf_inline_scales=True,
    )

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts,
        hidden_size,
        intermediate_size,
        device,
        seed=900 + hidden_size + (13 if w13_layout == "w31" else 0),
        distinct_a1_gscale=(source_tile_m == 128),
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
    assert _csf_group_record_count(p2, 0, 0) == 0
    assert _csf_group_record_count(p2, 1, 0) > 32
    assert _csf_group_record_count(p2, 2, 0) == 1
    if p13.geometry.groups > 32:
        assert any(
            _csf_group_record_count(p13, 1, g) > 0
            for g in range(32, p13.geometry.groups)
        )

    torch.manual_seed(911 + hidden_size)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    live_m = m - 5
    topk_ids[live_m:] = -1
    topk_weights[live_m:] = 0.0

    # Expanded-scale 4-tensor reference direct-pool run.
    slabs4, slab4_bytes, off4_w1, off4_w2, off4_w1s, off4_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )
    # Resident-CSF 2-tensor [w1 | w2] offload slabs (no scale bytes).
    slabs2, slab2_bytes, off2_w1, off2_w2 = _pack_two_tensor_slabs(w1_fp4, w2_fp4)

    scratch_bytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, hidden_size, intermediate_size, top_k, num_experts, source_tile_m
    )
    scratch = torch.empty((scratch_bytes,), dtype=torch.uint8, device=device)
    expert_tile_base = torch.empty((num_experts + 1,), dtype=torch.int32, device=device)
    flag_one = torch.tensor([1], dtype=torch.int32, device=device)
    flag_zero = torch.tensor([0], dtype=torch.int32, device=device)
    full_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    share_a1 = source_tile_m != 128

    out_exp = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_exp,
        num_experts,
        intermediate_size,
        source_tile_m,
        share_a1,
        True,
    )
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        slabs4,
        expert_tile_base,
        full_map,
        flag_one,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_exp,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab4_bytes,
        off4_w1,
        off4_w2,
        off4_w1s,
        off4_w2s,
        w13_layout,
        source_tile_m,
        1.0e38,
        False,
        True,
    )

    # Multi-wave partial-residency ring over 2-tensor [w1 | w2] slabs + resident CSF planes.
    n_res = num_experts // 2
    wave_cap = max(2, num_experts // 4)
    bypass_base = n_res
    pool2 = torch.zeros(
        (n_res + 2 * wave_cap, slab2_bytes), dtype=torch.uint8, device=device
    )
    res_slot_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    for e in range(n_res):
        pool2[e].copy_(slabs2[e])
        res_slot_map[e] = e

    out_csf = torch.full((m, hidden_size), 5.0, dtype=torch.bfloat16, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
        x,
        topk_ids,
        topk_weights,
        a1_gs,
        scratch,
        expert_tile_base,
        out_csf,
        num_experts,
        intermediate_size,
        source_tile_m,
        share_a1,
        True,
    )
    # Resident wave (passing nonzero dummy off_w1s/off_w2s confirms they are ignored).
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool2,
        expert_tile_base,
        res_slot_map,
        flag_one,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_csf,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab2_bytes,
        off2_w1,
        off2_w2,
        111111,
        222222,
        w13_layout,
        source_tile_m,
        1.0e38,
        False,
        True,
        p13.storage,
        p2.storage,
    )
    cold = list(range(n_res, num_experts))
    wave_slot_map = torch.empty((num_experts,), dtype=torch.int32, device=device)
    for w_idx, start in enumerate(range(0, len(cold), wave_cap)):
        batch = cold[start : start + wave_cap]
        ring_base = bypass_base + (w_idx & 1) * wave_cap
        wave_slot_map.fill_(-1)
        for i, e in enumerate(batch):
            pool2[ring_base + i].copy_(slabs2[e])
            wave_slot_map[e] = ring_base + i
        torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
            pool2,
            expert_tile_base,
            wave_slot_map,
            flag_one,
            w1_alpha,
            a2_gs,
            w2_alpha,
            scratch,
            out_csf,
            m,
            hidden_size,
            intermediate_size,
            top_k,
            num_experts,
            slab2_bytes,
            off2_w1,
            off2_w2,
            0,
            0,
            w13_layout,
            source_tile_m,
            1.0e38,
            False,
            True,
            p13.storage,
            p2.storage,
        )
    # Trailing no-op wave with sentinel slots must not read out of bounds or corrupt output.
    bad_slots = torch.full((num_experts,), -999, dtype=torch.int32, device=device)
    torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
        pool2,
        expert_tile_base,
        bad_slots,
        flag_zero,
        w1_alpha,
        a2_gs,
        w2_alpha,
        scratch,
        out_csf,
        m,
        hidden_size,
        intermediate_size,
        top_k,
        num_experts,
        slab2_bytes,
        off2_w1,
        off2_w2,
        0,
        0,
        w13_layout,
        source_tile_m,
        1.0e38,
        False,
        True,
        p13.storage,
        p2.storage,
    )
    torch.cuda.synchronize(device)
    assert _cos(out_csf[:live_m], out_exp[:live_m]) >= 0.99999
    assert float(out_csf[live_m:].abs().max().item()) == 0.0

    # CUDA graph capture + replay on the standard w13 case: unvalidated fails closed,
    # pre-validated replays with zero compile misses and identical numerics.
    if hidden_size == 2560 and w13_layout == "w13":
        compile_nvfp4_prefill_direct_pool_prepare(
            m=m,
            k=hidden_size,
            inter=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            ids_dtype=topk_ids.dtype,
            weights_dtype=topk_weights.dtype,
            source_tile_m=source_tile_m,
            share_a1_gscale=share_a1,
            fast_math=True,
            device_ordinal=device.index,
        )
        compile_nvfp4_prefill_direct_pool_wave(
            m=m,
            k=hidden_size,
            inter=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            w13_layout=w13_layout,
            source_tile_m=source_tile_m,
            per_expert_a2=True,
            fast_math=True,
            csf_inline_scales=True,
            device_ordinal=device.index,
        )
        out_graph = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
        with pytest.raises(
            ValueError, match="must be validated before CUDA graph capture"
        ):
            bad_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bad_graph):
                torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                    slabs2,
                    expert_tile_base,
                    full_map,
                    flag_one,
                    w1_alpha,
                    a2_gs,
                    w2_alpha,
                    scratch,
                    out_graph,
                    m,
                    hidden_size,
                    intermediate_size,
                    top_k,
                    num_experts,
                    slab2_bytes,
                    off2_w1,
                    off2_w2,
                    0,
                    0,
                    w13_layout,
                    source_tile_m,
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
        with kernel_resolution_guard("nvfp4_prefill_direct_pool csf graph replay"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
                    x,
                    topk_ids,
                    topk_weights,
                    a1_gs,
                    scratch,
                    expert_tile_base,
                    out_graph,
                    num_experts,
                    intermediate_size,
                    source_tile_m,
                    share_a1,
                    True,
                )
                torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
                    slabs2,
                    expert_tile_base,
                    full_map,
                    flag_one,
                    w1_alpha,
                    a2_gs,
                    w2_alpha,
                    scratch,
                    out_graph,
                    m,
                    hidden_size,
                    intermediate_size,
                    top_k,
                    num_experts,
                    slab2_bytes,
                    off2_w1,
                    off2_w2,
                    0,
                    0,
                    w13_layout,
                    source_tile_m,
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
        assert _cos(out_graph[:live_m], out_exp[:live_m]) >= 0.99999
        assert float(out_graph[live_m:].abs().max().item()) == 0.0
        del graph


@pytest.mark.parametrize("tile_m", [64, 128])
@pytest.mark.parametrize("tokens", [257, 4096])
def test_direct_pool_prefill_scratch_scales_with_routes(tokens: int, tile_m: int):
    """A caller should not need an extra hidden-width tile per expert."""
    hidden, inter, top_k, experts = 2560, 640, 8, 512
    plan = fused_moe.plan_nvfp4_prefill_direct_pool(
        fused_moe.Nvfp4PrefillDirectPoolInvocation(
            max_tokens=tokens,
            hidden_size=hidden,
            intermediate_size=inter,
            top_k=top_k,
            num_experts=experts,
            source_tile_m=tile_m,
        ),
        device="cpu",
    )
    (scratch,) = plan.scratch_specs()
    routes = tokens * top_k
    # Allow one zero atom, one partial atom, and room for task metadata.
    # FC2 still consumes tile-padded intermediate rows and token maps.
    padded = routes + experts * tile_m + 127
    input_bytes = (routes + 255) * (hidden // 2 + hidden // 16)
    output_bytes = padded * (inter // 2 + inter // 16 + 8)
    assert scratch.nbytes <= input_bytes + output_bytes + 256 * 1024


@pytest.mark.parametrize("tile_m", [64, 128])
def test_direct_pool_prefill_cross_atom_tails(tile_m: int):
    """Compare the same routes batched vs one expert at a time, without atomics racing."""
    device = require_b12x()
    hidden, inter = 384, 128
    counts = [1, 63, 0, 65, 31, 127, 2, 129]
    experts = len(counts)
    m = sum(counts)
    w1, s1, alpha1, gs1, w2, s2, alpha2, gs2 = _make_nvfp4_weights(
        experts, hidden, inter, device, distinct_a1_gscale=True
    )
    pool, *slab = _pack_slabs(w1, w2, s1, s2)
    slots = torch.arange(experts, dtype=torch.int32, device=device)
    active = torch.ones(1, dtype=torch.int32, device=device)
    ids = torch.repeat_interleave(slots.cpu(), torch.tensor(counts)).to(device)[:, None]
    x = torch.randn((m, hidden), dtype=torch.bfloat16, device=device) * 0.25
    weights = torch.rand((m, 1), device=device)
    base = torch.empty(experts + 1, dtype=torch.int32, device=device)
    nbytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, hidden, inter, 1, experts, tile_m
    )
    storage = torch.full((nbytes + 256,), 0xA5, dtype=torch.uint8, device=device)
    scratch = storage[:nbytes]
    output = torch.empty_like(x)

    def run(route_ids):
        scratch.fill_(0x5A)
        torch.ops.b12x.nvfp4_prefill_direct_pool_prepare(
            x,
            route_ids,
            weights,
            gs1,
            scratch,
            base,
            output,
            experts,
            inter,
            tile_m,
            False,
            False,
        )
        torch.ops.b12x.nvfp4_prefill_direct_pool_wave(
            pool,
            base,
            slots,
            active,
            alpha1,
            gs2,
            alpha2,
            scratch,
            output,
            m,
            hidden,
            inter,
            1,
            experts,
            *slab,
            "w13",
            tile_m,
            1.0e38,
            False,
            False,
        )
        assert torch.all(storage[nbytes:] == 0xA5)

    run(ids)
    batched = output.clone()
    assert torch.isfinite(batched).all() and batched.count_nonzero() > 0
    for e, count in enumerate(counts):
        if count:
            selected = ids == e
            run(torch.where(selected, ids, -1))
            assert torch.equal(batched[selected[:, 0]], output[selected[:, 0]])
            assert output[~selected[:, 0]].count_nonzero() == 0


def test_nvfp4_prefill_direct_pool_plan_contract_registers_jobs_and_scratch() -> None:
    from b12x.preparation import CompileJob, Plan, plan_compile_jobs

    assert fused_moe.nvfp4_prefill_direct_pool_supported(
        k=2560,
        inter=640,
        m=256,
        top_k=8,
        source_tile_m=64,
    )
    invocation = fused_moe.Nvfp4PrefillDirectPoolInvocation(
        max_tokens=256,
        hidden_size=2560,
        intermediate_size=640,
        top_k=8,
        num_experts=64,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        w13_layout="w13",
        source_tile_m=64,
        share_a1_gscale=True,
        per_expert_a2=True,
        fast_math=True,
        reserve_sms=8,
    )
    plan = fused_moe.plan_nvfp4_prefill_direct_pool(
        invocation, device=torch.device("cpu")
    )
    assert isinstance(plan, Plan)
    assert plan.component_id == "moe.nvfp4_prefill_direct_pool"
    assert plan.query.reserve_sms == 8

    jobs = plan_compile_jobs(plan, {}, None)
    assert len(jobs) == 1
    assert jobs[0].args[-1] == CompileJob.DEVICE_ORDINAL

    specs = plan.scratch_specs()
    assert len(specs) == 1
    assert specs[0].name == "nvfp4_prefill_direct_pool"
    assert specs[0].dtype == torch.uint8
    assert specs[0].nbytes == nvfp4_prefill_direct_pool_scratch_nbytes(
        256, 2560, 640, 8, 64, 64
    )

    with pytest.raises(ValueError, match="reserve_sms"):
        fused_moe.plan_nvfp4_prefill_direct_pool(
            fused_moe.Nvfp4PrefillDirectPoolInvocation(
                max_tokens=256,
                hidden_size=2560,
                intermediate_size=640,
                top_k=8,
                num_experts=64,
                reserve_sms=-2,
            ),
            device=torch.device("cpu"),
        )

    assert (
        fused_moe.nvfp4_decode_tc_direct_pool_supported(
            k=2560, inter=640, m=8, top_k=8, csf_inline_scales=True
        )
        is True
    )
    assert (
        fused_moe.nvfp4_prefill_direct_pool_supported(
            k=2560, inter=640, m=128, top_k=8, csf_inline_scales=True
        )
        is True
    )
    csf_plan = fused_moe.plan_nvfp4_prefill_direct_pool(
        fused_moe.Nvfp4PrefillDirectPoolInvocation(
            max_tokens=256,
            hidden_size=2560,
            intermediate_size=640,
            top_k=8,
            num_experts=64,
            csf_inline_scales=True,
            reserve_sms=4,
        ),
        device=torch.device("cpu"),
    )
    assert csf_plan.query.csf_inline_scales is True
    assert csf_plan.query.reserve_sms == 4

    from b12x.moe._shared.kernels.nvfp4_decode_tc import _tensors_overlap_bytes

    slab = torch.zeros((4096,), dtype=torch.uint8)
    other = torch.zeros((4096,), dtype=torch.uint8)
    assert _tensors_overlap_bytes(slab, slab[128:256]) is True
    assert _tensors_overlap_bytes(slab[128:256], slab) is True
    assert _tensors_overlap_bytes(slab[:128], slab[128:256]) is False
    assert _tensors_overlap_bytes(slab, other) is False


def test_nvfp4_prefill_direct_pool_plan_session_reserve_sms_and_graph_replay() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    m, hidden_size, intermediate_size, top_k, num_experts = 128, 2560, 640, 4, 16
    source_tile_m = 64
    if not fused_moe.nvfp4_prefill_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        source_tile_m=source_tile_m,
    ):
        pytest.skip("SM120+ NVFP4 prefill direct-pool not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=5151
    )
    torch.manual_seed(6161)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )
    full_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    flag_one = torch.ones((1,), dtype=torch.int32, device=device)
    expert_tile_base = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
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
    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as ref_binding:
        fused_moe.run(binding=ref_binding)
        torch.cuda.synchronize(device)

    dp_plan = fused_moe.plan_nvfp4_prefill_direct_pool(
        fused_moe.Nvfp4PrefillDirectPoolInvocation(
            max_tokens=m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            ids_dtype=topk_ids.dtype,
            weights_dtype=topk_weights.dtype,
            w13_layout="w13",
            source_tile_m=source_tile_m,
            share_a1_gscale=True,
            per_expert_a2=True,
            fast_math=True,
            reserve_sms=8,
        ),
        device=device,
    )
    out_prime = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)

        def run():
            state.run_prepare(
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                a1_gscale=a1_gs,
                scratch=scratch,
                expert_tile_base=expert_tile_base,
                output=out_prime,
            )
            state.run_wave(
                device_pool=slabs,
                expert_tile_base=expert_tile_base,
                slot_map=full_map,
                active_flag=flag_one,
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
            )

        return PreparedCall(run=run, owners=(scratch,))

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (dp_plan.request(name="nvfp4-prefill-direct-pool", prepare_call=prepare_call),)
    )
    try:
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.full(spec.shape, 0xA5, dtype=spec.dtype, device=spec.device)
        session.freeze()
        misses_before = compile_cache_info()["compile_misses"]

        out_eager = torch.full(
            (m, hidden_size), 5.0, dtype=torch.bfloat16, device=device
        )
        with kernel_resolution_guard("nvfp4_prefill_direct_pool prepared eager"):
            fused_moe.run_nvfp4_prefill_direct_pool_prepare(
                dp_plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                a1_gscale=a1_gs,
                scratch=scratch,
                expert_tile_base=expert_tile_base,
                output=out_eager,
            )
            fused_moe.run_nvfp4_prefill_direct_pool_wave(
                dp_plan,
                device_pool=slabs,
                expert_tile_base=expert_tile_base,
                slot_map=full_map,
                active_flag=flag_one,
                w1_alphas=w1_alpha,
                a2_gscale=a2_gs,
                w2_alphas=w2_alpha,
                scratch=scratch,
                output=out_eager,
                slab_bytes=slab_bytes,
                off_w1=off_w1,
                off_w2=off_w2,
                off_w1s=off_w1s,
                off_w2s=off_w2s,
            )
        torch.cuda.synchronize(device)
        assert _cos(out_eager, out_ref) >= 0.999

        live_n = 73
        nv_tensor = torch.tensor([live_n], dtype=torch.int32, device=device)
        out_graph = torch.full(
            (m, hidden_size), 9.0, dtype=torch.bfloat16, device=device
        )
        scratch.fill_(0x5A)
        with kernel_resolution_guard("nvfp4_prefill_direct_pool prepared graph"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_prepare(
                    x,
                    topk_ids,
                    topk_weights,
                    a1_gs,
                    scratch,
                    expert_tile_base,
                    out_graph,
                    dp_plan.handle,
                    nv_tensor,
                )
                torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_wave(
                    slabs,
                    expert_tile_base,
                    full_map,
                    flag_one,
                    w1_alpha,
                    a2_gs,
                    w2_alpha,
                    scratch,
                    out_graph,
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
        assert _cos(out_graph[:live_n], out_ref[:live_n]) >= 0.999
        assert float(out_graph[live_n:].abs().max().item()) == 0.0
        del graph
    finally:
        result.close()
        session.close()


def test_nvfp4_prefill_direct_pool_green_context_compile_pool_and_partition_isolation(
    monkeypatch,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x._lib import compile_plan, program_cache
    from b12x._lib.compile_plan import ProgramKey, observe_programs
    from b12x.moe._shared.kernels import nvfp4_prefill_direct_pool as dp_mod
    from b12x.moe.fused_moe import _preparation as moe_prep
    from b12x.moe.fused_moe._tuning import NVFP4_PREFILL_DIRECT_POOL_TUNING
    from b12x.preparation import DetectedDevice, DeviceIdentity

    device = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 0), 170, "synthetic SM120")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _ordinal: nullcontext())
    monkeypatch.setattr(dp_mod, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(dp_mod, "make_ptr", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(dp_mod, "_PREPARE_CACHE", {})
    monkeypatch.setattr(dp_mod, "_WAVE_CACHE", {})

    # reserve_sms >= physical device SM count fails fast during query validation.
    with pytest.raises(ValueError, match="reserve_sms"):
        NVFP4_PREFILL_DIRECT_POOL_TUNING.validate_query(
            fused_moe.Nvfp4PrefillDirectPoolInvocation(
                max_tokens=128,
                hidden_size=2560,
                intermediate_size=640,
                top_k=4,
                num_experts=16,
                reserve_sms=170,
            ).query(),
            device.identity,
        )

    compiled_specs: list[tuple[str, str]] = []
    programs_by_key: dict[tuple[str, str], compile_plan.CompiledCuTeProgram] = {}
    forbid_new_compile = False

    def fake_b12x_compile(*_args, compile_spec=None, **_kwargs):
        assert compile_spec is not None
        spec_id = (compile_spec.kernel_id, compile_spec.hash_key)
        program = programs_by_key.get(spec_id)
        if program is None:
            if forbid_new_compile:
                raise RuntimeError(
                    "no-compilation phase encountered an unplanned CuTe program: "
                    f"{compile_spec.kernel_id}"
                )
            program = compile_plan.CompiledCuTeProgram(
                lambda: None,
                ProgramKey(
                    "cute",
                    f"{len(programs_by_key) + 1:064x}",
                    compile_spec.kernel_id,
                ),
            )
            programs_by_key[spec_id] = program
            compiled_specs.append(spec_id)
        compile_plan.record_program(program.__b12x_programs__[0], program)
        return program

    monkeypatch.setattr(dp_mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(moe_prep, "load_programs", lambda _programs: None)

    inv_r4 = fused_moe.Nvfp4PrefillDirectPoolInvocation(
        max_tokens=128,
        hidden_size=2560,
        intermediate_size=640,
        top_k=4,
        num_experts=16,
        reserve_sms=4,
    )
    inv_r0 = fused_moe.Nvfp4PrefillDirectPoolInvocation(
        max_tokens=128,
        hidden_size=2560,
        intermediate_size=640,
        top_k=4,
        num_experts=16,
        reserve_sms=0,
    )
    plan_r4 = fused_moe.plan_nvfp4_prefill_direct_pool(inv_r4, device="cuda:0")
    plan_r0 = fused_moe.plan_nvfp4_prefill_direct_pool(inv_r0, device="cuda:0")
    (job_r4,) = plan_r4._compile_jobs(None, device)
    (job_r0,) = plan_r0._compile_jobs(None, device)

    cache_scope = program_cache.PreparationProgramCache()
    try:
        with cache_scope.activate():
            # Simulate offline CompilePool worker compiling with physical SM count.
            monkeypatch.setenv("B12X_OFFLINE_COMPILE_DEVICE_ORDINAL", "0")
            with (
                compile_plan.retain_compiled_programs(),
                observe_programs() as expected_programs,
            ):
                worker_bundle = job_r4.invoke()
                worker_specs = list(compiled_specs)
                assert len(worker_specs) > 0
                # Wave compile specs are invariant across reserve_sms.
                job_r0.invoke()
                assert len(compiled_specs) == len(worker_specs)

            # Parent process enters a 32-SM Green Context and materializes with
            # no new compilation permitted (mirroring PreparationSession._instantiate).
            monkeypatch.delenv("B12X_OFFLINE_COMPILE_DEVICE_ORDINAL", raising=False)
            monkeypatch.setattr(moe_prep, "get_active_sm_count", lambda _dev: 32)
            forbid_new_compile = True
            with observe_programs() as used_32:
                state_32 = plan_r4._materialize(SimpleNamespace(config=None), device)
            assert used_32 - expected_programs == set()
            assert state_32.max_active_clusters == 28
            assert state_32.wave is worker_bundle[2]
            assert len(compiled_specs) == len(worker_specs)

            # Switching to a 64-SM Green Context in the same PreparationProgramCache
            # reuses the compiled wave bundle while updating max_active_clusters.
            monkeypatch.setattr(moe_prep, "get_active_sm_count", lambda _dev: 64)
            with observe_programs() as used_64:
                state_64 = plan_r4._materialize(SimpleNamespace(config=None), device)
            assert used_64 - expected_programs == set()
            assert state_64.max_active_clusters == 60
            assert state_64.wave is worker_bundle[2]
            assert len(compiled_specs) == len(worker_specs)

            # reserve_sms >= active Green Context SMs is rejected at materialize.
            plan_r32 = fused_moe.plan_nvfp4_prefill_direct_pool(
                fused_moe.Nvfp4PrefillDirectPoolInvocation(
                    max_tokens=128,
                    hidden_size=2560,
                    intermediate_size=640,
                    top_k=4,
                    num_experts=16,
                    reserve_sms=32,
                ),
                device="cuda:0",
            )
            monkeypatch.setattr(moe_prep, "get_active_sm_count", lambda _dev: 32)
            with pytest.raises(ValueError, match=r"reserve_sms must be in \[0, 32\)"):
                plan_r32._materialize(SimpleNamespace(config=None), device)
    finally:
        cache_scope.clear()


def test_nvfp4_prefill_direct_pool_bundle_validation_and_single_expert_a2_guard(
    monkeypatch,
) -> None:
    import pickle

    from b12x.moe._shared.kernels import nvfp4_prefill_direct_pool as dp_mod
    from b12x.moe.fused_moe._preparation import (
        Nvfp4PrefillDirectPoolInvocation,
        _Nvfp4PrefillDirectPoolState,
    )

    prep_bundle = dp_mod._Nvfp4PrefillDirectPoolPrepareBundle(
        ("k0", "k1", "k2", "k3", "k4"),
        m=64,
        k=256,
        inter=128,
        top_k=2,
        num_experts=4,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        source_tile_m=64,
        share_a1_gscale=False,
        fast_math=True,
        has_valid_tokens=True,
        device_ordinal=0,
    )
    wave_bundle = dp_mod._Nvfp4PrefillDirectPoolWaveBundle(
        ("kp1", "kp2"),
        m=64,
        k=256,
        inter=128,
        top_k=2,
        num_experts=4,
        w13_layout="w13",
        source_tile_m=64,
        per_expert_a2=True,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        csf_inline_scales=False,
        device_ordinal=0,
    )
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored_prep = pickle.loads(pickle.dumps(prep_bundle, protocol=protocol))
        assert isinstance(restored_prep, dp_mod._Nvfp4PrefillDirectPoolPrepareBundle)
        assert tuple(restored_prep) == ("k0", "k1", "k2", "k3", "k4")
        assert restored_prep.has_valid_tokens is True
        restored_wave = pickle.loads(pickle.dumps(wave_bundle, protocol=protocol))
        assert isinstance(restored_wave, dp_mod._Nvfp4PrefillDirectPoolWaveBundle)
        assert tuple(restored_wave) == ("kp1", "kp2")
        assert restored_wave.per_expert_a2 is True

    # Verify _Nvfp4PrefillDirectPoolState.run_wave accepts num_experts == 1 with
    # per_expert_a2=True and a 1-element a2_gscale, forwarding max_active_clusters.
    captured_wave_kwargs: dict[str, object] = {}

    def fake_launch_wave(**kwargs):
        captured_wave_kwargs.update(kwargs)

    monkeypatch.setattr(
        dp_mod, "launch_nvfp4_prefill_direct_pool_wave", fake_launch_wave
    )
    single_expert_query = Nvfp4PrefillDirectPoolInvocation(
        max_tokens=64,
        hidden_size=256,
        intermediate_size=128,
        top_k=1,
        num_experts=1,
        per_expert_a2=True,
        reserve_sms=4,
    ).query()
    single_expert_wave = dp_mod._Nvfp4PrefillDirectPoolWaveBundle(
        ("kp1", "kp2"),
        m=64,
        k=256,
        inter=128,
        top_k=1,
        num_experts=1,
        w13_layout="w13",
        source_tile_m=64,
        per_expert_a2=True,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        csf_inline_scales=False,
        device_ordinal=0,
    )
    state = _Nvfp4PrefillDirectPoolState(
        query=single_expert_query,
        prepare_unmasked=prep_bundle,
        prepare_masked=prep_bundle,
        wave=single_expert_wave,
        device=torch.device("cpu"),
        max_active_clusters=28,
    )
    dummy = torch.zeros((1,), dtype=torch.int32)
    dummy_f32 = torch.ones((1,), dtype=torch.float32)
    state.run_wave(
        device_pool=torch.zeros((16,), dtype=torch.uint8),
        expert_tile_base=torch.zeros((2,), dtype=torch.int32),
        slot_map=dummy,
        active_flag=dummy,
        w1_alphas=dummy_f32,
        a2_gscale=dummy_f32,
        w2_alphas=dummy_f32,
        scratch=torch.zeros((16,), dtype=torch.uint8),
        output=torch.zeros((64, 256), dtype=torch.bfloat16),
        slab_bytes=16,
        off_w1=0,
        off_w2=0,
        off_w1s=0,
        off_w2s=0,
    )
    assert captured_wave_kwargs["max_active_clusters"] == 28
    assert captured_wave_kwargs["compiled"] is single_expert_wave

    # When num_experts > 1, mismatched a2_gscale granularity is still rejected.
    multi_expert_state = _Nvfp4PrefillDirectPoolState(
        query=Nvfp4PrefillDirectPoolInvocation(
            max_tokens=64,
            hidden_size=256,
            intermediate_size=128,
            top_k=2,
            num_experts=4,
            per_expert_a2=False,
        ).query(),
        prepare_unmasked=prep_bundle,
        prepare_masked=prep_bundle,
        wave=wave_bundle,
        device=torch.device("cpu"),
        max_active_clusters=28,
    )
    with pytest.raises(ValueError, match="a2_gscale granularity differs"):
        multi_expert_state.run_wave(
            device_pool=torch.zeros((16,), dtype=torch.uint8),
            expert_tile_base=torch.zeros((5,), dtype=torch.int32),
            slot_map=torch.zeros((4,), dtype=torch.int32),
            active_flag=dummy,
            w1_alphas=torch.ones((4,), dtype=torch.float32),
            a2_gscale=torch.ones((4,), dtype=torch.float32),
            w2_alphas=torch.ones((4,), dtype=torch.float32),
            scratch=torch.zeros((16,), dtype=torch.uint8),
            output=torch.zeros((64, 256), dtype=torch.bfloat16),
            slab_bytes=16,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
        )


def test_nvfp4_prefill_direct_pool_launch_bundle_validation_gpu() -> None:
    require_b12x()
    device = torch.device("cuda:0")
    from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
        _Nvfp4PrefillDirectPoolPrepareBundle,
        _Nvfp4PrefillDirectPoolWaveBundle,
        launch_nvfp4_prefill_direct_pool_prepare,
        launch_nvfp4_prefill_direct_pool_wave,
    )

    m, k, inter, top_k, num_experts = 64, 256, 128, 2, 4
    scratch_bytes = nvfp4_prefill_direct_pool_scratch_nbytes(
        m, k, inter, top_k, num_experts, 64
    )
    a = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    topk_ids = torch.zeros((m, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.ones((m, top_k), dtype=torch.float32, device=device)
    a1_gscale = torch.ones((num_experts,), dtype=torch.float32, device=device)
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    expert_tile_base = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)
    output = torch.zeros((m, k), dtype=torch.bfloat16, device=device)

    # Raw tuple must be rejected on prepare.
    with pytest.raises(TypeError, match="bundle returned by"):
        launch_nvfp4_prefill_direct_pool_prepare(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            a1_gscale=a1_gscale,
            scratch=scratch,
            expert_tile_base=expert_tile_base,
            output=output,
            num_experts=num_experts,
            inter=inter,
            compiled=("k0", "k1", "k2", "k3", "k4"),  # type: ignore[arg-type]
        )

    # Masked bundle with num_valid_tokens=None must be rejected.
    masked_bundle = _Nvfp4PrefillDirectPoolPrepareBundle(
        ("k0", "k1", "k2", "k3", "k4"),
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        source_tile_m=64,
        share_a1_gscale=False,
        fast_math=True,
        has_valid_tokens=True,
        device_ordinal=0,
    )
    with pytest.raises(ValueError, match="has_valid_tokens"):
        launch_nvfp4_prefill_direct_pool_prepare(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            a1_gscale=a1_gscale,
            scratch=scratch,
            expert_tile_base=expert_tile_base,
            output=output,
            num_experts=num_experts,
            inter=inter,
            num_valid_tokens=None,
            compiled=masked_bundle,
        )

    pool = torch.zeros((4096,), dtype=torch.uint8, device=device)
    slot_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    active_flag = torch.ones((1,), dtype=torch.int32, device=device)
    alphas = torch.ones((num_experts,), dtype=torch.float32, device=device)
    a2_gscale = torch.ones((num_experts,), dtype=torch.float32, device=device)

    # Raw tuple must be rejected on wave.
    with pytest.raises(TypeError, match="bundle returned by"):
        launch_nvfp4_prefill_direct_pool_wave(
            device_pool=pool,
            expert_tile_base=expert_tile_base,
            slot_map=slot_map,
            active_flag=active_flag,
            w1_alphas=alphas,
            a2_gscale=a2_gscale,
            w2_alphas=alphas,
            scratch=scratch,
            output=output,
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            slab_bytes=1024,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
            compiled=("kp1", "kp2"),  # type: ignore[arg-type]
        )

    # Wave bundle with mismatched csf_inline_scales must be rejected.
    csf_wave_bundle = _Nvfp4PrefillDirectPoolWaveBundle(
        ("kp1", "kp2"),
        m=m,
        k=k,
        inter=inter,
        top_k=top_k,
        num_experts=num_experts,
        w13_layout="w13",
        source_tile_m=64,
        per_expert_a2=True,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        fast_math=True,
        csf_inline_scales=True,
        device_ordinal=0,
    )
    with pytest.raises(ValueError, match="csf_inline_scales"):
        launch_nvfp4_prefill_direct_pool_wave(
            device_pool=pool,
            expert_tile_base=expert_tile_base,
            slot_map=slot_map,
            active_flag=active_flag,
            w1_alphas=alphas,
            a2_gscale=a2_gscale,
            w2_alphas=alphas,
            scratch=scratch,
            output=output,
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            slab_bytes=1024,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
            compiled=csf_wave_bundle,
        )

    # Passing both reserve_sms > 0 and max_active_clusters must be rejected.
    with pytest.raises(ValueError, match="cannot specify both"):
        launch_nvfp4_prefill_direct_pool_wave(
            device_pool=pool,
            expert_tile_base=expert_tile_base,
            slot_map=slot_map,
            active_flag=active_flag,
            w1_alphas=alphas,
            a2_gscale=a2_gscale,
            w2_alphas=alphas,
            scratch=scratch,
            output=output,
            m=m,
            k=k,
            inter=inter,
            top_k=top_k,
            num_experts=num_experts,
            slab_bytes=1024,
            off_w1=0,
            off_w2=0,
            off_w1s=0,
            off_w2s=0,
            reserve_sms=4,
            max_active_clusters=16,
            compiled=csf_wave_bundle,
        )


def test_nvfp4_prefill_direct_pool_plan_session_csf_inline_scales_and_graph_replay() -> (
    None
):
    require_b12x()
    device = torch.device("cuda:0")
    m, hidden_size, intermediate_size, top_k, num_experts = 128, 2560, 640, 4, 16
    source_tile_m = 64
    if not fused_moe.nvfp4_prefill_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        source_tile_m=source_tile_m,
        csf_inline_scales=True,
    ):
        pytest.skip(
            "SM120+ NVFP4 prefill direct-pool CSF not supported for this geometry"
        )

    from b12x._lib.quant._csf_prepare import prepare_csf_payload
    from b12x.loader._csf_source import upload_csf_planes

    from .test_nvfp4_csf import compress_fixture
    from .test_nvfp4_decode_tc import _inject_csf_exception_regimes

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=7171
    )
    w1_s = _inject_csf_exception_regimes(w1_s, 2 * intermediate_size, hidden_size // 16)
    w2_s = _inject_csf_exception_regimes(w2_s, hidden_size, intermediate_size // 16)
    p13 = prepare_csf_payload(
        upload_csf_planes(
            compress_fixture(w1_s, 2 * intermediate_size, hidden_size // 16).planes,
            device=device,
        )
    )
    p2 = prepare_csf_payload(
        upload_csf_planes(
            compress_fixture(w2_s, hidden_size, intermediate_size // 16).planes,
            device=device,
        )
    )
    w1s_csf_storage = p13.storage
    w2s_csf_storage = p2.storage

    # Weight-only direct-pool slabs (no uncompressed block scales in pool slabs).
    b_w1 = w1_fp4[0].nbytes
    b_w2 = w2_fp4[0].nbytes
    slab_bytes = ((b_w1 + b_w2 + 4095) // 4096) * 4096
    slabs = torch.zeros((num_experts, slab_bytes), dtype=torch.uint8, device=device)
    off_w1, off_w2 = 0, b_w1
    for e in range(num_experts):
        slabs[e, off_w1 : off_w1 + b_w1].copy_(w1_fp4[e].contiguous().view(-1))
        slabs[e, off_w2 : off_w2 + b_w2].copy_(w2_fp4[e].contiguous().view(-1))

    torch.manual_seed(8181)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    full_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    flag_one = torch.ones((1,), dtype=torch.int32, device=device)
    expert_tile_base = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)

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
    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as ref_binding:
        fused_moe.run(binding=ref_binding)
        torch.cuda.synchronize(device)

    dp_plan = fused_moe.plan_nvfp4_prefill_direct_pool(
        fused_moe.Nvfp4PrefillDirectPoolInvocation(
            max_tokens=m,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            ids_dtype=topk_ids.dtype,
            weights_dtype=topk_weights.dtype,
            w13_layout="w13",
            source_tile_m=source_tile_m,
            share_a1_gscale=True,
            per_expert_a2=True,
            fast_math=True,
            csf_inline_scales=True,
            reserve_sms=4,
        ),
        device=device,
    )
    out_prime = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)

    def prepare_call(state):
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)

        def run():
            state.run_prepare(
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                a1_gscale=a1_gs,
                scratch=scratch,
                expert_tile_base=expert_tile_base,
                output=out_prime,
            )
            state.run_wave(
                device_pool=slabs,
                expert_tile_base=expert_tile_base,
                slot_map=full_map,
                active_flag=flag_one,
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
            )

        return PreparedCall(run=run, owners=(scratch,))

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (
            dp_plan.request(
                name="nvfp4-prefill-direct-pool-csf", prepare_call=prepare_call
            ),
        )
    )
    try:
        (spec,) = dp_plan.scratch_specs()
        scratch = torch.full(spec.shape, 0xA5, dtype=spec.dtype, device=spec.device)
        session.freeze()

        # Missing CSF scale planes must be rejected.
        with pytest.raises(ValueError, match="w1s_csf and w2s_csf"):
            fused_moe.run_nvfp4_prefill_direct_pool_wave(
                dp_plan,
                device_pool=slabs,
                expert_tile_base=expert_tile_base,
                slot_map=full_map,
                active_flag=flag_one,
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

        # Aliasing CSF scale planes into device_pool (full slab or slice) must be rejected.
        slab_alias = slabs.view(-1)[: w1s_csf_storage.numel()]
        with pytest.raises(ValueError, match="separate from weight slab storage"):
            fused_moe.run_nvfp4_prefill_direct_pool_wave(
                dp_plan,
                device_pool=slabs,
                expert_tile_base=expert_tile_base,
                slot_map=full_map,
                active_flag=flag_one,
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
                w1s_csf=slab_alias,
                w2s_csf=w2s_csf_storage,
                csf_scales_validated=True,
            )

        misses_before = compile_cache_info()["compile_misses"]
        out_eager = torch.full(
            (m, hidden_size), 5.0, dtype=torch.bfloat16, device=device
        )
        with kernel_resolution_guard("nvfp4_prefill_direct_pool csf prepared eager"):
            fused_moe.run_nvfp4_prefill_direct_pool_prepare(
                dp_plan,
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                a1_gscale=a1_gs,
                scratch=scratch,
                expert_tile_base=expert_tile_base,
                output=out_eager,
            )
            fused_moe.run_nvfp4_prefill_direct_pool_wave(
                dp_plan,
                device_pool=slabs,
                expert_tile_base=expert_tile_base,
                slot_map=full_map,
                active_flag=flag_one,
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
        assert _cos(out_eager, out_ref) >= 0.999

        live_n = 73
        nv_tensor = torch.tensor([live_n], dtype=torch.int32, device=device)
        out_graph = torch.full(
            (m, hidden_size), 9.0, dtype=torch.bfloat16, device=device
        )
        scratch.fill_(0x5A)
        with kernel_resolution_guard("nvfp4_prefill_direct_pool csf prepared graph"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_prepare(
                    x,
                    topk_ids,
                    topk_weights,
                    a1_gs,
                    scratch,
                    expert_tile_base,
                    out_graph,
                    dp_plan.handle,
                    nv_tensor,
                )
                torch.ops.b12x.prepared_nvfp4_prefill_direct_pool_wave(
                    slabs,
                    expert_tile_base,
                    full_map,
                    flag_one,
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
        assert _cos(out_graph[:live_n], out_ref[:live_n]) >= 0.999
        assert float(out_graph[live_n:].abs().max().item()) == 0.0
        del graph
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


def test_nvfp4_prefill_direct_pool_green_context_preparation_session() -> None:
    require_b12x()
    import cuda.bindings.driver as cu
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count
    from b12x._lib.utils.device import get_num_sm

    device = torch.device("cuda:0")
    total_sms = get_num_sm(device)
    if total_sms < 64:
        pytest.skip(
            f"requires >= 64 SMs to partition a 32-SM Green Context, got {total_sms}"
        )

    m, hidden_size, intermediate_size, top_k, num_experts = 128, 2560, 640, 4, 16
    source_tile_m = 64
    if not fused_moe.nvfp4_prefill_direct_pool_supported(
        k=hidden_size,
        inter=intermediate_size,
        m=m,
        top_k=top_k,
        source_tile_m=source_tile_m,
    ):
        pytest.skip("SM120+ NVFP4 prefill direct-pool not supported for this geometry")

    streams, resources = split_device_green_ctx_by_sm_count(device, [32])
    small_stream = streams[0]
    small_sms = int(resources[0].sm.smCount)
    assert 8 <= small_sms < total_sms

    st, gctx = cu.cuStreamGetGreenCtx(cu.CUstream(small_stream.cuda_stream))
    assert st == cu.CUresult.CUDA_SUCCESS
    st, green_cu_ctx = cu.cuCtxFromGreenCtx(gctx)
    assert st == cu.CUresult.CUDA_SUCCESS

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=9191
    )
    torch.manual_seed(9292)
    x = torch.randn((m, hidden_size), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    slabs, slab_bytes, off_w1, off_w2, off_w1s, off_w2s = _pack_slabs(
        w1_fp4, w2_fp4, w1_s, w2_s
    )
    full_map = torch.arange(num_experts, dtype=torch.int32, device=device)
    flag_one = torch.ones((1,), dtype=torch.int32, device=device)
    expert_tile_base = torch.zeros((num_experts + 1,), dtype=torch.int32, device=device)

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
    out_ref = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    with _prepare_ref_binding(
        a=x,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=out_ref,
        fast_math=True,
    ) as ref_binding:
        fused_moe.run(binding=ref_binding)
        torch.cuda.synchronize(device)

    reserve_sms = 4
    st = cu.cuCtxPushCurrent(green_cu_ctx)[0]
    assert st == cu.CUresult.CUDA_SUCCESS
    try:
        with torch.cuda.stream(small_stream):
            dp_plan = fused_moe.plan_nvfp4_prefill_direct_pool(
                fused_moe.Nvfp4PrefillDirectPoolInvocation(
                    max_tokens=m,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    top_k=top_k,
                    num_experts=num_experts,
                    ids_dtype=topk_ids.dtype,
                    weights_dtype=topk_weights.dtype,
                    w13_layout="w13",
                    source_tile_m=source_tile_m,
                    share_a1_gscale=True,
                    per_expert_a2=True,
                    fast_math=True,
                    reserve_sms=reserve_sms,
                ),
                device=device,
            )
            out_green = torch.full(
                (m, hidden_size), 3.0, dtype=torch.bfloat16, device=device
            )

            def prepare_call(state):
                (spec,) = dp_plan.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)

                def run():
                    state.run_prepare(
                        a=x,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        a1_gscale=a1_gs,
                        scratch=scratch,
                        expert_tile_base=expert_tile_base,
                        output=out_green,
                    )
                    state.run_wave(
                        device_pool=slabs,
                        expert_tile_base=expert_tile_base,
                        slot_map=full_map,
                        active_flag=flag_one,
                        w1_alphas=w1_alpha,
                        a2_gscale=a2_gs,
                        w2_alphas=w2_alpha,
                        scratch=scratch,
                        output=out_green,
                        slab_bytes=slab_bytes,
                        off_w1=off_w1,
                        off_w2=off_w2,
                        off_w1s=off_w1s,
                        off_w2s=off_w2s,
                    )

                return PreparedCall(run=run, owners=(scratch,))

            session = PreparationSession(
                device=device, autotune=False, compile_workers=2
            )
            result = session.prepare(
                (
                    dp_plan.request(
                        name="nvfp4-prefill-direct-pool-green",
                        prepare_call=prepare_call,
                    ),
                )
            )
            try:
                state = require_prepared(
                    dp_plan, "moe.nvfp4_prefill_direct_pool", device
                )
                assert state.max_active_clusters == small_sms - reserve_sms
                (spec,) = dp_plan.scratch_specs()
                scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                session.freeze()
                with kernel_resolution_guard(
                    "nvfp4_prefill_direct_pool green context eager"
                ):
                    fused_moe.run_nvfp4_prefill_direct_pool_prepare(
                        dp_plan,
                        a=x,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        a1_gscale=a1_gs,
                        scratch=scratch,
                        expert_tile_base=expert_tile_base,
                        output=out_green,
                    )
                    fused_moe.run_nvfp4_prefill_direct_pool_wave(
                        dp_plan,
                        device_pool=slabs,
                        expert_tile_base=expert_tile_base,
                        slot_map=full_map,
                        active_flag=flag_one,
                        w1_alphas=w1_alpha,
                        a2_gscale=a2_gs,
                        w2_alphas=w2_alpha,
                        scratch=scratch,
                        output=out_green,
                        slab_bytes=slab_bytes,
                        off_w1=off_w1,
                        off_w2=off_w2,
                        off_w1s=off_w1s,
                        off_w2s=off_w2s,
                    )
                small_stream.synchronize()
                assert _cos(out_green, out_ref) >= 0.999
            finally:
                small_stream.synchronize()
                result.close()
                session.close()
    finally:
        cu.cuCtxPopCurrent()
