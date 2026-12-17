"""Parity, poisoned-scratch determinism, and CUDA-graph dynamic split-K tests for W4A8Compact."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a8_compact_activation import (
    W4A8CompactMicroActivationKernel,
)
from b12x.moe._shared.kernels.w4a8_compact_micro import (
    _DirectW4A8CompactLaunch,
    _coalesced_eligible,
    _layout,
    _split_k_buffer_sizes,
    launch_w4a8_compact_micro,
    micro_scratch_nbytes,
)
from b12x.moe._shared.kernels.w4a8_compact_projection import (
    W4A8CompactCoalescedFC1Kernel,
)
from tests.experimental.b12x.conftest import require_b12x
from tests.experimental.b12x.moe.test_w4a8_compact_coalesced import _make_experts


def test_coalesced_eligible_and_splitk_layout_contracts():
    """Verify M=1 coalesced eligibility, split-K buffer sizing, and SMEM/occupancy invariants."""
    for tile_n in (64, 128):
        assert _coalesced_eligible(1, 6, tile_n, k=5120, sm_count=188) is True
        assert _coalesced_eligible(1, 6, tile_n, k=5120, fc1_split_k=False) is False
        assert _coalesced_eligible(1, 6, tile_n, k=5120, sm_count=48) is False
        assert _coalesced_eligible(1, 6, tile_n, k=512, sm_count=188) is False
        assert _coalesced_eligible(64, 6, tile_n) is True
        assert _coalesced_eligible(0, 6, tile_n) is False

    for max_tokens, top_k, k, n in (
        (1, 6, 5120, 576),
        (4, 6, 5120, 576),
        (16, 6, 5120, 576),
        (64, 6, 5120, 576),
        (1, 3, 5120, 576),
        (8, 6, 4096, 1024),
    ):
        layout = _layout(max_tokens, top_k, k, n)
        assert layout["total"][1] == micro_scratch_nbytes(max_tokens, k, n, top_k)
        assert layout["split_k_partials"][0] % 256 == 0
        assert layout["split_k_arrive"][0] % 256 == 0
        max_group_rows, partials_bytes, max_base_tasks = _split_k_buffer_sizes(
            max_tokens, top_k, n
        )
        assert layout["split_k_partials"][1] == partials_bytes
        assert layout["split_k_arrive"][1] == max(1, max_base_tasks) * 4

        act = W4A8CompactMicroActivationKernel(n, 64, swiglu_limit=10.0, fast_math=True)
        for tile_n in (64, 128) if n % 128 == 64 else (128,):
            slot_bytes = max_group_rows * 2 * tile_n * 4
            max_slots = partials_bytes // slot_bytes
            assert max_slots * slot_bytes <= partials_bytes
            min_blocks = 4 if tile_n == 64 else 2
            for sm_count in (84, 170, 188):
                fc1 = W4A8CompactCoalescedFC1Kernel(
                    k,
                    n,
                    top_k,
                    max_tokens * top_k,
                    act,
                    tile_n=tile_n,
                    max_group_rows=max_group_rows,
                    max_split_slots=max_slots,
                    max_split_base_tasks=max_base_tasks,
                    split_k_target_tasks=sm_count * min_blocks,
                )
                assert fc1.split_k_enabled is True
                assert fc1.min_blocks_per_mp == min_blocks
                assert fc1.split_k_target_tasks == sm_count * min_blocks
                assert fc1.total_smem_bytes >= max_group_rows * 2 * tile_n * 4

    # Small K=512 (4 k128 slices) disables split-K automatically (requires >= 4 slices/split).
    act_small = W4A8CompactMicroActivationKernel(
        576, 64, swiglu_limit=10.0, fast_math=True
    )
    fc1_small = W4A8CompactCoalescedFC1Kernel(
        512,
        576,
        6,
        24,
        act_small,
        tile_n=128,
        max_group_rows=8,
        max_split_slots=256,
        max_split_base_tasks=128,
    )
    assert fc1_small.split_k_enabled is False

    # Reject negative split_k_max_base_tasks and undersized max_group_rows when split-K is enabled.
    with pytest.raises(ValueError, match="non-negative"):
        W4A8CompactCoalescedFC1Kernel(
            5120,
            576,
            6,
            24,
            act_small,
            tile_n=128,
            max_group_rows=8,
            max_split_slots=256,
            max_split_base_tasks=128,
            split_k_max_base_tasks=-1,
        )
    with pytest.raises(ValueError, match="max_group_rows"):
        W4A8CompactCoalescedFC1Kernel(
            5120,
            576,
            6,
            24,
            act_small,
            tile_n=128,
            max_group_rows=4,
            max_split_slots=256,
            max_split_base_tasks=128,
        )


@pytest.mark.parametrize(
    "arch,sms,tile_n,stages,limit",
    [(120, 170, 64, 1, 255), (120, 170, 128, 2, 85), (121, 48, 64, 1, 48)],
)
def test_compact_fc1_split_window_fits_workspace(arch, sms, tile_n, stages, limit):
    launch = _DirectW4A8CompactLaunch(
        max_tokens=16,
        num_topk=6,
        k=5120,
        n=576,
        experts=384,
        input_scale_count=384,
        down_scale_count=384,
        swiglu_limit=None,
        fast_math=True,
        fc1_tile_n=tile_n,
        fc1_pipeline_stages=stages,
        fc1_max_copy_groups=stages,
        sm_count=sms,
        sm_version=arch,
    )
    fc1 = launch.projection
    assert fc1.split_k_max_base_tasks == limit
    assert 2 in fc1.valid_splits
    assert 2 * limit <= fc1.max_split_grid
    assert 2 * limit * fc1.split_slot_floats <= launch.split_k_partials_floats
    assert limit <= launch.split_k_arrive_len


@pytest.fixture(scope="module")
def splitk_experts_by_csf():
    device = require_b12x()
    cache: dict[bool, object] = {}

    def _get(csf: bool):
        if csf not in cache:
            experts, *_ = _make_experts(
                device,
                num_experts=64,
                hidden_size=5120,
                intermediate_size=576,
                csf=csf,
                seed=2027,
            )
            cache[csf] = experts
        return cache[csf]

    yield _get
    cache.clear()
    torch.cuda.empty_cache()


@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("tile_n", [128, 64])
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 7, 8, 16])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_w4a8_compact_dynamic_splitk_parity_and_poisoned_scratch(
    splitk_experts_by_csf,
    csf_inline: bool,
    tile_n: int,
    num_tokens: int,
    use_pdl: bool,
):
    """Dynamic split-K matches split_k=1 across M=1..16, CSF, tile_n=64/128, PDL, and poisoned scratch."""
    device = require_b12x()
    k, n, top_k = 5120, 576, 6
    experts = splitk_experts_by_csf(csf_inline)
    impl = experts._impl
    rep = impl.representation.value
    w13_scales = impl.nvfp4_csf.first.scales.storage if csf_inline else rep.w13_sfb
    w2_scales = impl.nvfp4_csf.second.scales.storage if csf_inline else rep.w2_sfb

    gen = torch.Generator(device="cpu").manual_seed(500 + num_tokens + tile_n)
    a = (torch.randn((num_tokens, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    # Clustered experts for M<=8 (triggers split_k=10/8/5/4/2), mixed for M=16.
    pool = 14 if num_tokens <= 8 else 48
    ids = torch.randint(0, pool, (num_tokens, top_k), generator=gen, dtype=torch.int32)
    if num_tokens >= 4:
        ids[-1, :] = -1
    ids = ids.to(device)
    weights = torch.softmax(torch.randn((num_tokens, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )

    scratch = torch.empty(
        micro_scratch_nbytes(num_tokens, k, n, top_k), dtype=torch.uint8, device=device
    )
    out_ref = torch.empty((num_tokens, k), dtype=torch.bfloat16, device=device)
    out_a = torch.empty((num_tokens, k), dtype=torch.bfloat16, device=device)
    out_b = torch.empty((num_tokens, k), dtype=torch.bfloat16, device=device)

    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=w13_scales,
        w2=rep.w2_rp,
        w2_scales=w2_scales,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=num_tokens,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        csf_inline_scales=csf_inline,
        fc1_tile_n=tile_n,
        coalesced=True,
        use_pdl=use_pdl,
    )
    launch_w4a8_compact_micro(**common, output=out_ref, fc1_split_k=False)
    scratch.fill_(0xA5)
    launch_w4a8_compact_micro(**common, output=out_a, fc1_split_k=True)
    scratch.fill_(0x5A)
    launch_w4a8_compact_micro(**common, output=out_b, fc1_split_k=True)
    torch.cuda.synchronize()

    # Exact bit-for-bit determinism regardless of uninitialized scratch contents.
    assert torch.equal(out_a.view(torch.uint16), out_b.view(torch.uint16))
    assert torch.isfinite(out_a).all()
    if num_tokens >= 4:
        assert torch.all(out_a[-1] == 0)

    cos = torch.nn.functional.cosine_similarity(
        out_a.float().reshape(-1), out_ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9999, f"split-K cosine too low: {cos}"
    max_diff = (out_a.float() - out_ref.float()).abs().max().item()
    rms = out_ref.float().pow(2).mean().sqrt().item()
    assert max_diff <= max(2e-2, 0.05 * rms), f"max_diff={max_diff} rms={rms}"


@pytest.mark.parametrize(
    "shape",
    [
        (128, 5120, 576, 3, 128, False),  # Draft shape (E=128, k=3)
        (32, 4096, 1024, 6, 128, False),  # Non-N64-tail, K=4096 (split_k in {8,4,2})
        (32, 5120, 576, 6, 128, True),  # Fused BF16->MXFP8 input quantization
    ],
)
def test_w4a8_compact_dynamic_splitk_shapes_and_small_grid(shape):
    """Verify draft geometry, K=4096/N=1024, fused input quant, dead routes, and capped grid."""
    device = require_b12x()
    e, k, n, top_k, tile_n, fuse_in = shape
    m = 4
    experts, *_ = _make_experts(
        device, num_experts=e, hidden_size=k, intermediate_size=n, csf=False, seed=808
    )
    impl = experts._impl
    rep = impl.representation.value
    gen = torch.Generator(device="cpu").manual_seed(909)
    a = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.randint(0, min(e, 8), (m, top_k), generator=gen, dtype=torch.int32).to(
        device
    )
    weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    scratch = torch.full(
        (micro_scratch_nbytes(m, k, n, top_k),), 0xA5, dtype=torch.uint8, device=device
    )
    out_ref = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_sk = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_cap = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=rep.w13_sfb,
        w2=rep.w2_rp,
        w2_scales=rep.w2_sfb,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=m,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        fc1_tile_n=tile_n,
        fuse_input_quantization=fuse_in,
        coalesced=True,
    )
    launch_w4a8_compact_micro(**common, output=out_ref, fc1_split_k=False)
    scratch.fill_(0xA5)
    launch_w4a8_compact_micro(**common, output=out_sk, fc1_split_k=True)
    # Multi-wave capped grid (must remain deadlock-free and accurate).
    scratch.fill_(0x5A)
    launch_w4a8_compact_micro(
        **common, output=out_cap, fc1_split_k=True, max_active_clusters=4
    )
    torch.cuda.synchronize()

    for got in (out_sk, out_cap):
        cos = torch.nn.functional.cosine_similarity(
            got.float().reshape(-1), out_ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.9999

    # All-inactive (-1) routes must output exact zeros without OOB.
    ids_dead = torch.full_like(ids, -1)
    out_dead = torch.full((m, k), 1.0, dtype=torch.bfloat16, device=device)
    scratch.fill_(0xA5)
    launch_w4a8_compact_micro(
        **{**common, "topk_ids": ids_dead}, output=out_dead, fc1_split_k=True
    )
    torch.cuda.synchronize()
    assert torch.all(out_dead == 0)


def test_w4a8_compact_dynamic_splitk_cuda_graph_regime_switching(splitk_experts_by_csf):
    """One captured CUDA graph dynamically switches split_k across 10/5/4/2/1/0-live with 0 allocations."""
    device = require_b12x()
    k, n, t, top_k = 5120, 576, 16, 6
    experts = splitk_experts_by_csf(True)
    impl = experts._impl
    rep = impl.representation.value
    w13_csf = impl.nvfp4_csf.first.scales.storage
    w2_csf = impl.nvfp4_csf.second.scales.storage

    gen = torch.Generator(device="cpu").manual_seed(777)
    a = (torch.randn((t, k), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    ids = torch.randint(0, 64, (t, top_k), generator=gen, dtype=torch.int32).to(device)
    weights = torch.softmax(torch.randn((t, top_k), generator=gen), dim=-1).to(
        device=device, dtype=torch.float32
    )
    scratch = torch.full(
        (micro_scratch_nbytes(t, k, n, top_k),), 0xA5, dtype=torch.uint8, device=device
    )
    out_got = torch.empty((t, k), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty((t, k), dtype=torch.bfloat16, device=device)

    common = dict(
        scratch=scratch,
        a=a,
        topk_ids=ids,
        topk_weights=weights,
        w13=rep.w13_rp,
        w13_scales=w13_csf,
        w2=rep.w2_rp,
        w2_scales=w2_csf,
        alpha1=impl.w1_alphas,
        alpha2=impl.w2_alphas,
        input_scale=impl.a1_gscale,
        down_scale=impl.a2_gscale,
        max_tokens=t,
        num_topk=top_k,
        swiglu_limit=10.0,
        fast_math=True,
        csf_inline_scales=True,
        coalesced=True,
        use_pdl=True,
    )
    launch_w4a8_compact_micro(**common, output=out_got, fc1_split_k=True)
    launch_w4a8_compact_micro(**common, output=out_ref, fc1_split_k=False)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_w4a8_compact_micro(**common, output=out_got, fc1_split_k=True)

    # Patterns sweep base_tasks across split_k = 10, 5, 4, 2, 1, and 0 live groups!
    p_sk10 = torch.full((t, top_k), -1, dtype=torch.int32, device=device)
    p_sk10[0] = torch.arange(
        top_k, dtype=torch.int32, device=device
    )  # 6 groups -> 30 tasks -> sk=10

    p_sk5 = torch.full((t, top_k), -1, dtype=torch.int32, device=device)
    p_sk5[:4] = torch.randint(0, 14, (4, top_k), generator=gen, dtype=torch.int32).to(
        device
    )

    p_sk4 = torch.full((t, top_k), -1, dtype=torch.int32, device=device)
    p_sk4[:7] = torch.randint(0, 16, (7, top_k), generator=gen, dtype=torch.int32).to(
        device
    )

    p_sk2 = (
        torch.arange(top_k, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(t, top_k)
        .contiguous()
    )
    # 16 tokens all hitting 6 experts -> 12 groups -> 60 tasks -> sk=5! Also test 26 unique experts -> sk=2:
    p_sk2_26 = torch.randint(0, 26, (t, top_k), generator=gen, dtype=torch.int32).to(
        device
    )

    p_sk1 = torch.stack(
        [
            torch.arange(i * top_k, (i + 1) * top_k, dtype=torch.int32) % 64
            for i in range(t)
        ]
    ).to(device)  # >= 48 groups -> >= 240 tasks -> sk=1

    p_dead = torch.full((t, top_k), -1, dtype=torch.int32, device=device)

    patterns = [p_sk10, p_sk5, p_sk4, p_sk2, p_sk2_26, p_sk1, p_dead, p_sk10]
    try:
        with kernel_resolution_guard("dynamic split-k replay"):
            for idx, pat in enumerate(patterns):
                ids.copy_(pat)
                out_got.fill_(float("nan"))
                alloc_before = torch.cuda.memory_stats(device)[
                    "allocation.all.allocated"
                ]
                graph.replay()
                torch.cuda.synchronize()
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == alloc_before
                )
                first_snapshot = out_got.clone()
                # 15 consecutive replays must be 0-ULP bit-identical (no stale arrive counters).
                for _ in range(15):
                    graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(
                    out_got.view(torch.uint16), first_snapshot.view(torch.uint16)
                ), f"replay drift on pattern {idx}"

                if idx == 6:
                    assert torch.all(out_got == 0)
                else:
                    launch_w4a8_compact_micro(
                        **common, output=out_ref, fc1_split_k=False
                    )
                    torch.cuda.synchronize()
                    cos = torch.nn.functional.cosine_similarity(
                        out_got.float().reshape(-1), out_ref.float().reshape(-1), dim=0
                    ).item()
                    assert cos > 0.9999, f"pattern {idx} cos={cos}"
    finally:
        graph.reset()
