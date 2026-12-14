"""CPU contracts, anchor-union selection, cold-plan guards, and offline SM120 PTX checks for grouped QSA scoring."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import qsa
from b12x.attention.qsa import _score_cute, _score_grouped_cute


def test_qsa_grouped_exports_are_registered():
    for name in (
        "QSA_GROUPED_SCORE_MAX_QUERIES",
        "build_request_query_groups",
        "build_anchor_union_selection",
        "compile_score_representatives_grouped",
        "launch_score_representatives_grouped",
    ):
        assert hasattr(qsa, name)
        assert name in qsa.META.entry_points


def test_build_request_query_groups_partitions_verify_batches_and_padding():
    # Two verify requests (W=8 and W=3), one padding row (-1), and one W=10 request split into 8 + 2.
    req_ids = torch.tensor(
        [0] * 8 + [2] * 3 + [-1] + [5] * 10,
        dtype=torch.int32,
    )
    g_reqs, g_starts, g_counts = qsa.build_request_query_groups(
        req_ids, max_group_queries=8
    )
    assert g_reqs.tolist() == [0, 2, -1, 5, 5]
    assert g_starts.tolist() == [0, 8, 11, 12, 20]
    assert g_counts.tolist() == [8, 3, 1, 8, 2]

    # Smaller max_group_queries=4 splits the W=8 request into two 4-query groups.
    g_reqs4, g_starts4, g_counts4 = qsa.build_request_query_groups(
        req_ids[:8], max_group_queries=4
    )
    assert g_reqs4.tolist() == [0, 0]
    assert g_starts4.tolist() == [0, 4]
    assert g_counts4.tolist() == [4, 4]

    # Empty input produces empty int32 descriptors.
    empty = torch.empty((0,), dtype=torch.int64)
    er, es, ec = qsa.build_request_query_groups(empty, max_group_queries=8)
    assert er.shape == es.shape == ec.shape == (0,)
    assert er.dtype == es.dtype == ec.dtype == torch.int32

    with pytest.raises(ValueError, match="max_group_queries"):
        qsa.build_request_query_groups(req_ids, max_group_queries=3)
    with pytest.raises(TypeError, match="int32 or int64"):
        qsa.build_request_query_groups(torch.zeros((4,), dtype=torch.float32))


def test_build_anchor_union_selection_single_and_dcp_causal_masks():
    # Two groups: group 0 has W=4 verify tokens after anchor 100; group 1 has W=2 after anchor 200.
    anchor_sel = torch.tensor([[10, 20, 30, -1], [5, 15, 25, 35]], dtype=torch.int32)
    anchor_pos = torch.tensor([100, 200], dtype=torch.int32)
    q_pos = torch.tensor([101, 102, 103, 104, 201, 202], dtype=torch.int32)
    starts = torch.tensor([0, 4], dtype=torch.int32)
    counts = torch.tensor([4, 2], dtype=torch.int32)

    union_idx, mask = qsa.build_anchor_union_selection(
        anchor_sel, anchor_pos, q_pos, starts, counts, tail_width=4
    )
    assert union_idx.tolist() == [
        [10, 20, 30, -1, 101, 102, 103, 104],
        [5, 15, 25, 35, 201, 202, 203, 204],
    ]
    assert mask.tolist() == [
        [True, True, True, False, True, False, False, False],
        [True, True, True, False, True, True, False, False],
        [True, True, True, False, True, True, True, False],
        [True, True, True, False, True, True, True, True],
        [True, True, True, True, True, False, False, False],
        [True, True, True, True, True, True, False, False],
    ]

    # DCP=2, interleave=2: logical 101 -> stripe 50 (owner 0, local 51);
    # 102,103 -> stripe 51 (owner 1, masked out on rank 0); 104 -> stripe 52 (owner 0, local 52).
    union_dcp, mask_dcp = qsa.build_anchor_union_selection(
        anchor_sel[:1],
        anchor_pos[:1],
        q_pos[:4],
        starts[:1],
        counts[:1],
        tail_width=4,
        dcp_size=2,
        dcp_rank=0,
        cp_kv_cache_interleave_size=2,
    )
    assert union_dcp.tolist() == [[10, 20, 30, -1, 51, -1, -1, 52]]
    assert mask_dcp.tolist() == [
        [True, True, True, False, True, False, False, False],
        [True, True, True, False, True, False, False, False],
        [True, True, True, False, True, False, False, False],
        [True, True, True, False, True, False, False, True],
    ]


def test_grouped_and_single_score_cold_plan_cache_guards(monkeypatch):
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, plan_compilations

    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=64,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=16,
    )

    shared_dev = SimpleNamespace(index=0)

    class _FakeTensor:
        def __init__(self, dtype, shape):
            self.dtype = dtype
            self.shape = shape
            self.ndim = len(shape)
            self.device = shared_dev

        def is_contiguous(self):
            return True

        def stride(self, dim):
            return 1

    q = _FakeTensor(torch.bfloat16, (8, 4, 128))
    pos = _FakeTensor(torch.int32, (8,))
    reqs = _FakeTensor(torch.int32, (8,))
    g_req = _FakeTensor(torch.int32, (1,))
    g_start = _FakeTensor(torch.int32, (1,))
    g_cnt = _FakeTensor(torch.int32, (1,))
    lens = _FakeTensor(torch.int32, (1,))
    cache = _FakeTensor(torch.bfloat16, (4, 16, 128))
    table = _FakeTensor(torch.int32, (1, 4))
    scores = _FakeTensor(torch.float32, (8, 64))
    counts = _FakeTensor(torch.int32, (8,))
    merges = _FakeTensor(torch.int32, (8,))
    weights = _FakeTensor(torch.float32, (8, 4))

    for mod in (_score_grouped_cute, _score_cute):
        monkeypatch.setattr(mod.torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(
            mod,
            "b12x_compile",
            lambda *_a, compile_spec=None, **_kw: DeferredCuTeKernel(
                ProgramKey("cute", getattr(compile_spec, "hash_key", "k")), "mem"
            ),
        )

    monkeypatch.setattr(_score_grouped_cute, "_GROUPED_CACHE", {})
    monkeypatch.setattr(_score_cute, "_CACHE", {})
    with plan_compilations():
        g_raw = _score_grouped_cute.compile_score_representatives_grouped(
            prepared_query=q,
            query_positions=pos,
            group_request_ids=g_req,
            group_row_starts=g_start,
            group_row_counts=g_cnt,
            sequence_lengths=lens,
            compressed_cache=cache,
            compressed_block_table=table,
            scores=scores,
            eligible_counts=counts,
            merge_lengths=merges,
            caps=caps,
            max_group_queries=8,
            weights=weights,
        )
        s_raw = _score_cute.compile_score_representatives(
            prepared_query=q,
            query_positions=pos,
            request_ids=reqs,
            sequence_lengths=lens,
            compressed_cache=cache,
            compressed_block_table=table,
            scores=scores,
            eligible_counts=counts,
            merge_lengths=merges,
            caps=caps,
            weights=weights,
        )
    assert isinstance(g_raw, DeferredCuTeKernel)
    assert isinstance(s_raw, DeferredCuTeKernel)
    assert len(_score_grouped_cute._GROUPED_CACHE) == 0
    assert len(_score_cute._CACHE) == 0


def test_grouped_score_validation_rejects_invalid_arguments():
    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=64,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=16,
    )
    with pytest.raises(
        ValueError, match="indices-only scoring does not accept segmented"
    ):
        qsa.launch_score_representatives_grouped(
            prepared_query=torch.zeros((4, 4, 128), dtype=torch.bfloat16),
            query_positions=torch.zeros((4,), dtype=torch.int32),
            request_ids=torch.zeros((4,), dtype=torch.int32),
            sequence_lengths=torch.zeros((1,), dtype=torch.int32),
            compressed_cache=torch.zeros((1, 16, 128), dtype=torch.bfloat16),
            compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
            scores=torch.zeros((4, 64), dtype=torch.float32),
            eligible_counts=torch.zeros((4,), dtype=torch.int32),
            merge_lengths=torch.zeros((4,), dtype=torch.int32),
            group_offset=64,
            group_count=64,
            caps=caps,
            indices_only=True,
        )
    with pytest.raises(ValueError, match="either request_ids or explicit"):
        qsa.launch_score_representatives_grouped(
            prepared_query=torch.zeros((4, 4, 128), dtype=torch.bfloat16),
            query_positions=torch.zeros((4,), dtype=torch.int32),
            sequence_lengths=torch.zeros((1,), dtype=torch.int32),
            compressed_cache=torch.zeros((1, 16, 128), dtype=torch.bfloat16),
            compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
            scores=torch.zeros((4, 64), dtype=torch.float32),
            eligible_counts=torch.zeros((4,), dtype=torch.int32),
            merge_lengths=torch.zeros((4,), dtype=torch.int32),
            group_offset=0,
            group_count=64,
            caps=caps,
        )


@pytest.mark.parametrize(
    ("heads", "max_q", "fp8", "expect_pair_pack", "expect_slots"),
    [
        (4, 8, False, True, 4),
        (1, 8, False, True, 4),
        (4, 8, True, True, 4),
        (8, 4, False, False, 4),
    ],
)
def test_grouped_score_kernel_offline_sm120_compile(
    heads: int,
    max_q: int,
    fp8: bool,
    expect_pair_pack: bool,
    expect_slots: int,
):
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64
    from b12x._lib.utils.pointers import make_ptr

    kernel = _score_grouped_cute._GroupedRepresentativeScoreKernel(
        heads=heads,
        dim=128,
        ratio=4,
        page_size=16,
        max_groups=65536,
        budget=512,
        dcp_size=1,
        dcp_rank=0,
        cp_interleave=16,
        max_group_queries=max_q,
        weighted=True,
        fp8=fp8,
        position_offset=1,
        workers=376,
        indices_only=False,
    )
    assert kernel.use_mma is True
    assert kernel.pair_pack is expect_pair_pack
    assert kernel.mma_slots == expect_slots

    gmem = cute.AddressSpace.gmem
    q_dt = Float8E4M3FN if fp8 else BFloat16
    ptrs = (
        make_ptr(q_dt, 16, gmem, assumed_align=q_dt.width // 8),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(q_dt, 16, gmem, assumed_align=q_dt.width // 8),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Float32, 16, gmem, assumed_align=4),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Int32, 16, gmem, assumed_align=4),
        make_ptr(Float32, 16, gmem, assumed_align=4),
    )
    try:
        cute.compile(
            kernel,
            ptrs,
            (Int64(1),) * 4,
            Int32(1),
            Int32(max_q),
            Int32(0),
            Int32(64),
            cuda.CUstream(0),
            options="--gpu-arch=sm_120a",
        )
    except Exception as exc:
        # CPU-only cu12 ptxas in CI may reject CUDA-13 FP8 cvt instructions after IR/PTX lowering.
        if not torch.cuda.is_available() and fp8 and "ptxas" in str(exc).lower():
            pytest.skip(f"CPU-only cu12 ptxas unsupported instruction on FP8: {exc}")
        raise


def test_build_anchor_union_selection_anchor_row_inactive_and_bounds():
    anchor_sel = torch.tensor([[10, -1, 20], [5, 6, 7]], dtype=torch.int32)
    anchor_pos = torch.tensor([100, -1], dtype=torch.int32)
    q_pos = torch.tensor([100, 101, 102, 50], dtype=torch.int32)
    starts = torch.tensor([0, 3], dtype=torch.int32)
    counts = torch.tensor([3, 1], dtype=torch.int32)
    union_idx, mask = qsa.build_anchor_union_selection(
        anchor_sel, anchor_pos, q_pos, starts, counts, tail_width=2
    )
    assert union_idx[0].tolist() == [10, -1, 20, 101, 102]
    assert union_idx[1].tolist() == [-1, -1, -1, -1, -1]
    assert mask[0].tolist() == [True, False, True, False, False]
    assert mask[1].tolist() == [True, False, True, True, False]
    assert mask[2].tolist() == [True, False, True, True, True]
    assert mask[3].tolist() == [False, False, False, False, False]

    with pytest.raises(ValueError, match="out of bounds"):
        qsa.build_anchor_union_selection(
            anchor_sel[:1],
            anchor_pos[:1],
            q_pos[:2],
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            tail_width=1,
        )


def test_build_request_query_groups_fixed_capacity_and_out_buffers():
    reqs = torch.tensor([5, 5, 5, -1, 2, 2, -2, 9], dtype=torch.int32)
    c_req, c_start, c_cnt = qsa.build_request_query_groups(
        reqs, max_group_queries=2, fixed_capacity=False
    )
    f_req, f_start, f_cnt = qsa.build_request_query_groups(
        reqs, max_group_queries=2, fixed_capacity=True
    )
    assert f_req.shape == (8,)
    n_active = int(c_req.shape[0])
    assert f_req[:n_active].tolist() == c_req.tolist()
    assert f_start[:n_active].tolist() == c_start.tolist()
    assert f_cnt[:n_active].tolist() == c_cnt.tolist()
    assert f_req[n_active:].tolist() == [-1] * (8 - n_active)
    assert f_start[n_active:].tolist() == [0] * (8 - n_active)
    assert f_cnt[n_active:].tolist() == [0] * (8 - n_active)

    out_req = torch.full((10,), 99, dtype=torch.int32)
    out_start = torch.full((10,), 99, dtype=torch.int32)
    out_cnt = torch.full((10,), 99, dtype=torch.int32)
    r_req, r_start, r_cnt = qsa.build_request_query_groups(
        reqs, max_group_queries=2, out=(out_req, out_start, out_cnt)
    )
    assert r_req is out_req and r_start is out_start and r_cnt is out_cnt
    assert out_req[:n_active].tolist() == c_req.tolist()
    assert out_cnt[:n_active].tolist() == c_cnt.tolist()
    assert out_req[n_active:].tolist() == [-1] * (10 - n_active)
    assert out_cnt[n_active:].tolist() == [0] * (10 - n_active)


def test_build_anchor_union_selection_vectorized_unsorted_and_padded():
    # Unsorted active groups + padded count=0 group + inactive anchor=-1 group.
    anchor_sel = torch.tensor(
        [[10, 20], [30, -1], [40, 50], [60, 70]], dtype=torch.int32
    )
    anchor_pos = torch.tensor([200, 100, -1, 300], dtype=torch.int32)
    q_pos = torch.tensor([100, 101, 201, 202], dtype=torch.int32)
    starts = torch.tensor([2, 0, 0, 0], dtype=torch.int32)
    counts = torch.tensor([2, 2, 0, 0], dtype=torch.int32)
    union_idx, mask = qsa.build_anchor_union_selection(
        anchor_sel, anchor_pos, q_pos, starts, counts, tail_width=2
    )
    assert union_idx[0].tolist() == [10, 20, 201, 202]
    assert union_idx[1].tolist() == [30, -1, 101, 102]
    assert union_idx[2].tolist() == [-1, -1, -1, -1]
    assert union_idx[3].tolist() == [60, 70, 301, 302]
    assert mask[0].tolist() == [True, False, False, False]
    assert mask[1].tolist() == [True, False, True, False]
    assert mask[2].tolist() == [True, True, True, False]
    assert mask[3].tolist() == [True, True, True, True]


def test_grouped_and_single_score_warm_cache_plan_compilations(monkeypatch):
    from contextlib import nullcontext
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        ProgramKey,
        plan_compilations,
    )

    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=64,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=16,
    )
    q = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int32)
    reqs = torch.zeros((4,), dtype=torch.int32)
    g_req = torch.zeros((1,), dtype=torch.int32)
    g_start = torch.zeros((1,), dtype=torch.int32)
    g_cnt = torch.tensor([4], dtype=torch.int32)
    lens = torch.tensor([64], dtype=torch.int32)
    cache = torch.zeros((4, 16, 128), dtype=torch.bfloat16)
    table = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    scores = torch.zeros((4, 64), dtype=torch.float32)
    counts = torch.zeros((4,), dtype=torch.int32)
    merges = torch.zeros((4,), dtype=torch.int32)
    weights = torch.ones((4, 4), dtype=torch.float32)

    live_calls: list[str] = []
    plan_calls: list[str] = []

    def _fake_live(*_a, compile_spec=None, **_kw):
        live_calls.append(compile_spec.kernel_id)
        return ("live", compile_spec.kernel_id)

    def _fake_plan(*_a, compile_spec=None, **_kw):
        plan_calls.append(compile_spec.kernel_id)
        return DeferredCuTeKernel(ProgramKey("cute", compile_spec.hash_key), "mem")

    for mod in (_score_grouped_cute, _score_cute):
        monkeypatch.setattr(mod.torch.cuda, "device", lambda *_a, **_kw: nullcontext())
        monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
        monkeypatch.setattr(mod, "b12x_compile", _fake_live)

    # Isolate the fake executables from the process-global program caches.
    monkeypatch.setattr(_score_grouped_cute, "_GROUPED_CACHE", {})
    monkeypatch.setattr(_score_cute, "_CACHE", {})

    # Warm both caches outside planning.
    g_live = _score_grouped_cute.compile_score_representatives_grouped(
        prepared_query=q,
        query_positions=pos,
        group_request_ids=g_req,
        group_row_starts=g_start,
        group_row_counts=g_cnt,
        sequence_lengths=lens,
        compressed_cache=cache,
        compressed_block_table=table,
        scores=scores,
        eligible_counts=counts,
        merge_lengths=merges,
        caps=caps,
        max_group_queries=8,
        weights=weights,
    )
    s_live = _score_cute.compile_score_representatives(
        prepared_query=q,
        query_positions=pos,
        request_ids=reqs,
        sequence_lengths=lens,
        compressed_cache=cache,
        compressed_block_table=table,
        scores=scores,
        eligible_counts=counts,
        merge_lengths=merges,
        caps=caps,
        weights=weights,
    )
    assert len(live_calls) == 2
    assert len(_score_grouped_cute._GROUPED_CACHE) == 1
    assert len(_score_cute._CACHE) == 1

    # With warm caches, plan_compilations() MUST bypass early cache return to record programs
    # without clobbering the live cached executables.
    for mod in (_score_grouped_cute, _score_cute):
        monkeypatch.setattr(mod, "b12x_compile", _fake_plan)

    with plan_compilations():
        g_plan = _score_grouped_cute.compile_score_representatives_grouped(
            prepared_query=q,
            query_positions=pos,
            group_request_ids=g_req,
            group_row_starts=g_start,
            group_row_counts=g_cnt,
            sequence_lengths=lens,
            compressed_cache=cache,
            compressed_block_table=table,
            scores=scores,
            eligible_counts=counts,
            merge_lengths=merges,
            caps=caps,
            max_group_queries=8,
            weights=weights,
        )
        s_plan = _score_cute.compile_score_representatives(
            prepared_query=q,
            query_positions=pos,
            request_ids=reqs,
            sequence_lengths=lens,
            compressed_cache=cache,
            compressed_block_table=table,
            scores=scores,
            eligible_counts=counts,
            merge_lengths=merges,
            caps=caps,
            weights=weights,
        )
    assert len(plan_calls) == 2
    assert isinstance(g_plan, DeferredCuTeKernel)
    assert isinstance(s_plan, DeferredCuTeKernel)
    assert next(iter(_score_grouped_cute._GROUPED_CACHE.values())) is g_live
    assert next(iter(_score_cute._CACHE.values())) is s_live


def test_grouped_score_validates_dtype_layout_capacity_and_zero_count():
    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=64,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=16,
    )
    base = dict(
        prepared_query=torch.zeros((4, 4, 128), dtype=torch.bfloat16),
        query_positions=torch.zeros((4,), dtype=torch.int32),
        request_ids=torch.zeros((4,), dtype=torch.int32),
        sequence_lengths=torch.zeros((1,), dtype=torch.int32),
        compressed_cache=torch.zeros((1, 16, 128), dtype=torch.bfloat16),
        compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
        scores=torch.zeros((4, 64), dtype=torch.float32),
        eligible_counts=torch.zeros((4,), dtype=torch.int32),
        merge_lengths=torch.zeros((4,), dtype=torch.int32),
        group_offset=0,
        group_count=64,
        caps=caps,
    )
    # Zero group_count returns None safely without launching grid.x == 0.
    assert (
        qsa.launch_score_representatives_grouped(**{**base, "group_count": 0}) is None
    )

    # Mismatched query/cache dtypes must fail loudly.
    with pytest.raises(TypeError, match="compressed_cache dtype"):
        qsa.launch_score_representatives_grouped(
            **{
                **base,
                "compressed_cache": torch.zeros(
                    (1, 16, 128), dtype=torch.float8_e4m3fn
                ),
            }
        )

    # Non-contiguous prepared_query must fail loudly.
    non_contig_q = torch.zeros((4, 128, 4), dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="prepared_query must be contiguous"):
        qsa.launch_score_representatives_grouped(
            **{**base, "prepared_query": non_contig_q}
        )

    # Undersized scores columns must fail loudly.
    with pytest.raises(ValueError, match="scores columns"):
        qsa.launch_score_representatives_grouped(
            **{**base, "scores": torch.zeros((4, 32), dtype=torch.float32)}
        )

    # Negative group_offset must fail loudly.
    with pytest.raises(ValueError, match="group_offset must be non-negative"):
        qsa.launch_score_representatives_grouped(**{**base, "group_offset": -1})

    # Non-integer metadata must fail loudly instead of reaching the kernel.
    with pytest.raises(TypeError, match="query_positions must be int32 or int64"):
        qsa.launch_score_representatives_grouped(
            **{**base, "query_positions": torch.zeros((4,), dtype=torch.float32)}
        )


def test_grouped_score_rejects_cpu_tensors_before_compiling(monkeypatch):
    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=64,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=16,
    )

    def _no_compile(**_kw):
        raise AssertionError("CPU launch must fail before compiling")

    monkeypatch.setattr(
        _score_grouped_cute, "compile_score_representatives_grouped", _no_compile
    )
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        qsa.launch_score_representatives_grouped(
            prepared_query=torch.zeros((4, 4, 128), dtype=torch.bfloat16),
            query_positions=torch.zeros((4,), dtype=torch.int32),
            request_ids=torch.zeros((4,), dtype=torch.int32),
            sequence_lengths=torch.zeros((1,), dtype=torch.int32),
            compressed_cache=torch.zeros((1, 16, 128), dtype=torch.bfloat16),
            compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
            scores=torch.zeros((4, 64), dtype=torch.float32),
            eligible_counts=torch.zeros((4,), dtype=torch.int32),
            merge_lengths=torch.zeros((4,), dtype=torch.int32),
            group_offset=0,
            group_count=64,
            caps=caps,
        )


def _assert_scores_bit_exact(
    scores_ref, scores_got, elig_ref, merge_ref, *, bounded, indices_only
):
    max_groups = int(scores_ref.shape[1])
    for r in range(int(scores_ref.shape[0])):
        if indices_only and int(elig_ref[r].item()) == 0:
            continue
        col_end = int(merge_ref[r].item()) if bounded else max_groups
        if col_end == 0:
            continue
        torch.testing.assert_close(
            scores_got[r, :col_end],
            scores_ref[r, :col_end],
            rtol=0.0,
            atol=0.0,
            msg=lambda m, r=r: f"row {r}: {m}",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120+ CUDA GPU")
@pytest.mark.parametrize(
    (
        "heads",
        "max_q",
        "fp8",
        "weighted",
        "bounded",
        "indices_only",
        "dcp_size",
        "dcp_rank",
    ),
    [
        (4, 8, False, True, True, False, 1, 0),
        (1, 8, False, False, False, False, 1, 0),
        (3, 8, False, True, True, True, 1, 0),
        (4, 8, True, True, True, False, 1, 0),
        (8, 4, False, True, True, False, 1, 0),
        (9, 2, False, True, False, False, 1, 0),
        (4, 4, False, True, True, False, 2, 0),
        (4, 4, False, True, True, False, 2, 1),
    ],
)
def test_grouped_score_gpu_parity_and_cuda_graph_capture(
    heads: int,
    max_q: int,
    fp8: bool,
    weighted: bool,
    bounded: bool,
    indices_only: bool,
    dcp_size: int,
    dcp_rank: int,
):
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ GPU required for b12x QSA CuTe scoring")

    torch.manual_seed(1234 + heads + max_q + dcp_rank)
    dim = 128
    ratio = 4
    page_size = 16
    num_requests = 3
    seq_len = 4096
    max_groups = seq_len // ratio
    num_pages_per_req = (max_groups + page_size - 1) // page_size
    total_pages = num_requests * num_pages_per_req
    budget = 2048
    # Mix full verify runs, partial runs, and negative inactive padding rows.
    req_list = [0, 0, 0, 0, 0, -1, 1, 1, 1, 2, 2, -1]
    num_rows = len(req_list)

    caps = qsa.Caps(
        device=device,
        max_batch=num_requests,
        max_raw_state_slots=num_requests,
        max_q_rows=num_rows,
        max_seq_len=seq_len,
        num_main_cache_pages=total_pages,
        num_compressed_cache_pages=total_pages,
        main_page_size=page_size * ratio,
        compressed_page_size=page_size,
        index_heads=heads,
        index_head_dim=dim,
        compress_ratio=ratio,
        budget=budget,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_kv_cache_interleave_size=16,
    )
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    q = (
        (torch.randn(num_rows, heads, dim, device=device, dtype=torch.bfloat16) * 0.25)
        .to(dtype)
        .contiguous()
    )
    k_cache = (
        (
            torch.randn(
                total_pages, page_size, dim, device=device, dtype=torch.bfloat16
            )
            * 0.25
        )
        .to(dtype)
        .contiguous()
    )
    k_table = (
        torch.arange(total_pages, device=device, dtype=torch.int32)
        .view(num_requests, num_pages_per_req)
        .contiguous()
    )
    req_ids = torch.tensor(req_list, device=device, dtype=torch.int32)
    q_pos = torch.tensor(
        [3200, 3201, 3202, 3203, 3204, 0, 2600, 2601, 2602, 400, 401, 0],
        device=device,
        dtype=torch.int32,
    )
    seq_lens = torch.tensor([3400, 2800, 512], device=device, dtype=torch.int32)
    weights = (
        torch.rand(num_rows, heads, device=device, dtype=torch.float32) + 0.1
        if weighted
        else None
    )

    scores_ref = torch.full(
        (num_rows, max_groups), -99.0, device=device, dtype=torch.float32
    )
    scores_grp = torch.full(
        (num_rows, max_groups), -99.0, device=device, dtype=torch.float32
    )
    elig_ref = torch.empty(num_rows, device=device, dtype=torch.int32)
    elig_grp = torch.empty(num_rows, device=device, dtype=torch.int32)
    merge_ref = torch.empty(num_rows, device=device, dtype=torch.int32)
    merge_grp = torch.empty(num_rows, device=device, dtype=torch.int32)

    qsa.launch_score_representatives(
        prepared_query=q,
        query_positions=q_pos,
        request_ids=req_ids,
        sequence_lengths=seq_lens,
        compressed_cache=k_cache,
        compressed_block_table=k_table,
        scores=scores_ref,
        eligible_counts=elig_ref,
        merge_lengths=merge_ref,
        group_offset=0,
        group_count=max_groups,
        caps=caps,
        weights=weights,
        bounded=bounded,
        indices_only=indices_only,
    )
    qsa.launch_score_representatives_grouped(
        prepared_query=q,
        query_positions=q_pos,
        request_ids=req_ids,
        sequence_lengths=seq_lens,
        compressed_cache=k_cache,
        compressed_block_table=k_table,
        scores=scores_grp,
        eligible_counts=elig_grp,
        merge_lengths=merge_grp,
        group_offset=0,
        group_count=max_groups,
        caps=caps,
        max_group_queries=max_q,
        weights=weights,
        bounded=bounded,
        indices_only=indices_only,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(elig_ref, elig_grp)
    assert torch.equal(merge_ref, merge_grp)
    _assert_scores_bit_exact(
        scores_ref,
        scores_grp,
        elig_ref,
        merge_ref,
        bounded=bounded,
        indices_only=indices_only,
    )

    # Explicit descriptors wider than max_group_queries (request 0 owns five
    # contiguous rows) must still score every row, not truncate to max_q.
    wide_req, wide_start, wide_cnt = qsa.build_request_query_groups(
        req_ids, max_group_queries=8
    )
    assert int(wide_cnt.max().item()) > max_q or max_q == 8
    scores_wide = torch.full_like(scores_grp, -99.0)
    elig_wide = torch.full_like(elig_grp, -7)
    merge_wide = torch.full_like(merge_grp, -7)
    qsa.launch_score_representatives_grouped(
        prepared_query=q,
        query_positions=q_pos,
        group_request_ids=wide_req,
        group_row_starts=wide_start,
        group_row_counts=wide_cnt,
        sequence_lengths=seq_lens,
        compressed_cache=k_cache,
        compressed_block_table=k_table,
        scores=scores_wide,
        eligible_counts=elig_wide,
        merge_lengths=merge_wide,
        group_offset=0,
        group_count=max_groups,
        caps=caps,
        max_group_queries=max_q,
        weights=weights,
        bounded=bounded,
        indices_only=indices_only,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(elig_ref, elig_wide)
    assert torch.equal(merge_ref, merge_wide)
    _assert_scores_bit_exact(
        scores_ref,
        scores_wide,
        elig_ref,
        merge_ref,
        bounded=bounded,
        indices_only=indices_only,
    )

    # Verify full CUDA graph capture & replay (zero D2H syncs!) for grouped scoring + anchor union.
    if (
        heads == 4
        and max_q == 8
        and not fp8
        and weighted
        and bounded
        and not indices_only
        and dcp_size == 1
    ):
        g_req_buf = torch.empty(num_rows, device=device, dtype=torch.int32)
        g_start_buf = torch.empty(num_rows, device=device, dtype=torch.int32)
        g_cnt_buf = torch.empty(num_rows, device=device, dtype=torch.int32)
        anchor_sel = torch.randint(
            0, 100, (num_rows, 8), device=device, dtype=torch.int32
        )
        anchor_pos = torch.full((num_rows,), -1, device=device, dtype=torch.int32)
        anchor_pos[0] = 3200
        scores_graph = torch.full_like(scores_grp, -99.0)
        elig_graph = torch.empty_like(elig_grp)
        merge_graph = torch.empty_like(merge_grp)

        # Warmup before capture
        qsa.build_request_query_groups(
            req_ids, max_group_queries=max_q, out=(g_req_buf, g_start_buf, g_cnt_buf)
        )
        qsa.launch_score_representatives_grouped(
            prepared_query=q,
            query_positions=q_pos,
            group_request_ids=g_req_buf,
            group_row_starts=g_start_buf,
            group_row_counts=g_cnt_buf,
            sequence_lengths=seq_lens,
            compressed_cache=k_cache,
            compressed_block_table=k_table,
            scores=scores_graph,
            eligible_counts=elig_graph,
            merge_lengths=merge_graph,
            group_offset=0,
            group_count=max_groups,
            caps=caps,
            max_group_queries=max_q,
            weights=weights,
            bounded=bounded,
            indices_only=indices_only,
        )
        qsa.build_anchor_union_selection(
            anchor_sel, anchor_pos, q_pos, g_start_buf, g_cnt_buf, tail_width=4
        )
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qsa.build_request_query_groups(
                req_ids,
                max_group_queries=max_q,
                out=(g_req_buf, g_start_buf, g_cnt_buf),
            )
            qsa.launch_score_representatives_grouped(
                prepared_query=q,
                query_positions=q_pos,
                group_request_ids=g_req_buf,
                group_row_starts=g_start_buf,
                group_row_counts=g_cnt_buf,
                sequence_lengths=seq_lens,
                compressed_cache=k_cache,
                compressed_block_table=k_table,
                scores=scores_graph,
                eligible_counts=elig_graph,
                merge_lengths=merge_graph,
                group_offset=0,
                group_count=max_groups,
                caps=caps,
                max_group_queries=max_q,
                weights=weights,
                bounded=bounded,
                indices_only=indices_only,
            )
            union_graph, mask_graph = qsa.build_anchor_union_selection(
                anchor_sel, anchor_pos, q_pos, g_start_buf, g_cnt_buf, tail_width=4
            )
        scores_graph.fill_(-99.0)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(elig_ref, elig_graph)
        assert torch.equal(merge_ref, merge_graph)
        _assert_scores_bit_exact(
            scores_ref,
            scores_graph,
            elig_ref,
            merge_ref,
            bounded=bounded,
            indices_only=indices_only,
        )
        union_eager, mask_eager = qsa.build_anchor_union_selection(
            anchor_sel, anchor_pos, q_pos, g_start_buf, g_cnt_buf, tail_width=4
        )
        assert union_graph.shape == mask_graph.shape == (num_rows, 12)
        assert torch.equal(union_graph, union_eager)
        assert torch.equal(mask_graph, mask_eager)
        # Group 0 holds request 0 (anchor 3200, rows 0..4 at positions 3200..3204).
        assert union_graph[0, 8:].tolist() == [3201, 3202, 3203, 3204]
        assert mask_graph[0].tolist() == [True] * 8 + [False] * 4
        assert mask_graph[2].tolist() == [True] * 8 + [True, True, False, False]
        assert mask_graph[4].tolist() == [True] * 12
        assert not mask_graph[5:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize(("dcp_size", "dcp_rank"), [(1, 0), (2, 0), (2, 1), (4, 3)])
def test_anchor_union_selection_matches_prepare_kernel_dcp_mapping(
    dcp_size: int, dcp_rank: int
):
    import triton

    from b12x.attention.qsa._draft_selection import _prepare_kernel

    device = torch.device("cuda")
    width, tail, interleave = 4, 6, 2
    # Three requests with distinct anchors; request 1 has no recorded anchor.
    anchors = torch.tensor([37, -1, 128], device=device, dtype=torch.int32)
    anchor_sel = torch.tensor(
        [[3, 9, -1, 27], [1, 2, 3, 4], [40, 41, 42, 43]],
        device=device,
        dtype=torch.int32,
    )
    # Every row sits in [anchor + 1 .. anchor + tail] for its request.
    req_ids = torch.tensor(
        [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2], device=device, dtype=torch.int32
    )
    q_pos = torch.tensor(
        [38, 39, 40, 41, 42, 43, 7, 8, 129, 131, 134],
        device=device,
        dtype=torch.int32,
    )
    rows = int(req_ids.shape[0])
    g_req, g_start, g_cnt = qsa.build_request_query_groups(req_ids, max_group_queries=8)
    union, mask = qsa.build_anchor_union_selection(
        anchor_sel[g_req.long()],
        anchors[g_req.long()],
        q_pos,
        g_start,
        g_cnt,
        tail_width=tail,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        cp_kv_cache_interleave_size=interleave,
    )
    row_group = torch.repeat_interleave(
        torch.arange(int(g_req.shape[0]), device=device), g_cnt.long()
    )
    union_rows = torch.where(mask, union[row_group], -1)

    selected = torch.full((rows, width + tail), -9, device=device, dtype=torch.int32)
    _prepare_kernel[(rows,)](
        anchors,
        anchor_sel,
        torch.arange(3, device=device, dtype=torch.int32),
        torch.tensor([3], device=device, dtype=torch.int32),
        req_ids,
        q_pos,
        selected,
        rows,
        3,
        3,
        WIDTH=width,
        TAIL=tail,
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        CP_INTERLEAVE=interleave,
        BLOCK=triton.next_power_of_2(width + tail),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(union_rows, selected)


def test_grouped_score_int64_neg_aliasing_request_shape_and_page_size():
    # 1. int64 negative values like -(1 << 32) must NOT wrap to 0 under int32 narrowing.
    reqs64 = torch.tensor([-(1 << 32), 3, 3, -(1 << 33)], dtype=torch.int64)
    g_req, g_start, g_cnt = qsa.build_request_query_groups(
        reqs64, max_group_queries=4, fixed_capacity=False
    )
    assert g_req.tolist() == [-1, 3, -1]
    assert g_start.tolist() == [0, 1, 3]
    assert g_cnt.tolist() == [1, 2, 1]

    # 2. Aliased out_req buffer sharing storage with request_ids must remain exact.
    alias_buf = torch.tensor([5, 5, -1, 7], dtype=torch.int32)
    out_start = torch.empty_like(alias_buf)
    out_cnt = torch.empty_like(alias_buf)
    qsa.build_request_query_groups(
        alias_buf, max_group_queries=4, out=(alias_buf, out_start, out_cnt)
    )
    assert alias_buf.tolist() == [5, -1, 7, -1]
    assert out_start.tolist() == [0, 2, 3, 0]
    assert out_cnt.tolist() == [2, 1, 1, 0]

    # 3. request_ids length mismatch and compressed_cache page_size mismatch must fail loudly.
    caps = SimpleNamespace(
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        compressed_page_size=16,
        max_groups=1024,
        group_budget=64,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=16,
    )
    base = dict(
        prepared_query=torch.zeros((4, 4, 128), dtype=torch.bfloat16),
        query_positions=torch.zeros((4,), dtype=torch.int32),
        request_ids=torch.zeros((4,), dtype=torch.int32),
        sequence_lengths=torch.zeros((1,), dtype=torch.int32),
        compressed_cache=torch.zeros((1, 16, 128), dtype=torch.bfloat16),
        compressed_block_table=torch.zeros((1, 1), dtype=torch.int32),
        scores=torch.zeros((4, 64), dtype=torch.float32),
        eligible_counts=torch.zeros((4,), dtype=torch.int32),
        merge_lengths=torch.zeros((4,), dtype=torch.int32),
        group_offset=0,
        group_count=64,
        caps=caps,
    )
    with pytest.raises(ValueError, match="request_ids must have shape"):
        qsa.launch_score_representatives_grouped(
            **{**base, "request_ids": torch.zeros((2,), dtype=torch.int32)}
        )
    with pytest.raises(ValueError, match="compressed_cache must be 3D"):
        qsa.launch_score_representatives_grouped(
            **{
                **base,
                "compressed_cache": torch.zeros((1, 8, 128), dtype=torch.bfloat16),
            }
        )
