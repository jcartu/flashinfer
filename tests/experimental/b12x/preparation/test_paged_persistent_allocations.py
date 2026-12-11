"""Verify b12x/attention/paged routes retained allocations through device_constants."""

from __future__ import annotations

from dataclasses import fields
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from b12x._lib.device_constants import persistent_constant_allocator
from b12x.attention import paged
from b12x.attention.paged import _forward, _preparation, _scratch
from b12x.attention.paged._forward import (
    _PagedLaunchers,
    _descriptor_row_ptrs,
    _encode_plane_tma_descriptors,
    materialize_paged_resources,
)
from b12x.attention.paged._scratch import (
    B12XPagedAttentionScratchCaps,
    _copy_int_metadata,
    _materialize_paged_attention_scratch,
    _shape_only_cuda_tensor,
    make_compile_bindings,
    plan_paged_attention_scratch,
)
from b12x.attention.paged.graph_replay import make_decode_chunk_pages_lut_tensor
from b12x.attention.paged._tuning import GqaConfig
from b12x.attention.paged.planner import PagedDecodeGraphCapacity
from b12x.preparation import FrozenMapping


def _recording_allocator():
    allocated: list[torch.Tensor] = []

    def allocate(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        tensor = torch.empty(shape, dtype=dtype, device=device)
        allocated.append(tensor)
        return tensor

    return allocate, allocated


def _forbidding_allocator(shape, *, dtype, device):
    raise AssertionError(
        f"ephemeral path must not allocate persistent storage: {(shape, dtype, device)}"
    )


def _storage_keys(tensors: list[torch.Tensor]) -> set[tuple[int, int]]:
    return {
        (
            int(tensor.untyped_storage().data_ptr()),
            int(tensor.untyped_storage().nbytes()),
        )
        for tensor in tensors
    }


def _assert_from_allocator(tensor: torch.Tensor, allocated: list[torch.Tensor]) -> None:
    if tensor.numel() == 0:
        assert any(candidate is tensor for candidate in allocated)
        return
    key = (
        int(tensor.untyped_storage().data_ptr()),
        int(tensor.untyped_storage().nbytes()),
    )
    assert key in _storage_keys(allocated)


def _make_caps(
    *,
    mode: str,
    device: str = "cpu",
    max_batch: int = 2,
    max_total_q: int = 4,
    page_size: int = 64,
    num_q_heads: int = 16,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    max_page_table_width: int = 4,
    max_work_items: int = 64,
    max_partial_rows: int = 64,
    num_cache_pages: int = 16,
    msa_block_sparse: bool = False,
) -> B12XPagedAttentionScratchCaps:
    return B12XPagedAttentionScratchCaps(
        device=device,
        mode=mode,
        dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_vo=head_dim,
        page_size=page_size,
        max_total_q=max_total_q,
        max_batch=max_batch,
        max_page_table_width=max_page_table_width,
        max_work_items=max_work_items,
        max_partial_rows=max_partial_rows,
        num_cache_pages=num_cache_pages,
        use_cuda_graph=True,
        msa_block_sparse=msa_block_sparse,
    )


def _fake_paged_plan(
    *, mode: str, total_q: int, batch: int, msa_block_sparse: bool = False
):
    return SimpleNamespace(
        mode=mode,
        total_q=total_q,
        kv_chunk_size=64,
        split_kv=True,
        enable_cuda_graph=True,
        msa_block_sparse=msa_block_sparse,
        padded_batch_size=4,
        new_batch_size=4,
        total_num_partial_rows=4,
        gqa_group_size=16,
        cta_tile_q=16,
        page_table_shape=(batch, 4),
        request_indices=(0, 0, 1, 1),
        qo_tile_indices=(0, 0, 0, 0),
        kv_tile_indices=(0, 1, 0, 1),
        merge_indptr=(0, 2, 4) if batch == 2 else (0, 2),
        o_indptr=(0, 2, 4) if batch == 2 else (0, 2),
        block_valid_mask=(True, True, True, True),
        kv_window_start_tokens=(0, 0),
    )


def _install_fake_tma_encoder(monkeypatch):
    encoded_bases: list[int] = []

    def fake_encode(
        data_type,
        rank,
        base_ptr,
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        interleave,
        swizzle,
        l2_promotion,
        oob_fill,
    ):
        encoded_bases.append(int(base_ptr))
        opaque = [int(base_ptr) + word for word in range(16)]
        return _forward.cuda.CUresult.CUDA_SUCCESS, SimpleNamespace(opaque=opaque)

    monkeypatch.setattr(_forward.cuda, "cuTensorMapEncodeTiled", fake_encode)
    return encoded_bases


@pytest.mark.parametrize("mode", ["decode", "extend", "verify"])
def test_plan_paged_attention_scratch_routes_shape_only_tensors_via_persistent_allocator(
    mode: str,
):
    allocate, allocated = _recording_allocator()
    caps = _make_caps(mode=mode, max_total_q=2 if mode == "decode" else 4)

    with persistent_constant_allocator(allocate):
        plan = plan_paged_attention_scratch(caps)

    assert len(allocated) == 4
    for tensor in (
        plan._plan_q,
        plan._plan_output,
        plan._plan_k_cache,
        plan._plan_v_cache,
    ):
        _assert_from_allocator(tensor, allocated)
        assert tensor.stride() == (0,) * tensor.ndim


@pytest.mark.parametrize("mode", ["extend", "verify"])
def test_prepare_graph_replay_state_routes_metadata_cache_via_persistent_allocator(
    monkeypatch, mode: str
):
    allocate, allocated = _recording_allocator()
    caps = _make_caps(mode=mode, max_batch=2, max_total_q=4)
    page_table = (
        torch.arange(4, dtype=torch.int32).unsqueeze(0).expand(2, -1).contiguous()
    )
    cache_seqlens = torch.tensor([64, 128], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32)
    fake_plan = _fake_paged_plan(mode=mode, total_q=4, batch=2)
    monkeypatch.setattr(
        _scratch, "create_paged_plan", lambda *args, **kwargs: fake_plan
    )

    with persistent_constant_allocator(allocate):
        plan = plan_paged_attention_scratch(caps)
        before_prepare = len(allocated)
        plan.prepare_graph_replay_state(
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            active_total_q=4,
        )

    assert plan._plan_metadata_cache is not None
    cache_tensors = [
        value
        for item in fields(plan._plan_metadata_cache)
        if isinstance(
            value := getattr(plan._plan_metadata_cache, item.name), torch.Tensor
        )
    ]
    assert len(cache_tensors) == 9
    assert len(allocated) - before_prepare == 9
    for tensor in cache_tensors:
        _assert_from_allocator(tensor, allocated[before_prepare:])
        assert tensor.dtype == torch.int32
    assert int(plan._plan_metadata_cache.kv_chunk_size_ptr.item()) == 64
    assert int(plan._plan_metadata_cache.total_num_rows_ptr.item()) == 4
    assert plan._plan_metadata_cache.block_valid_mask.tolist() == [1, 1, 1, 1]

    # Persistent allocation must not retain global references after release.
    refs = [weakref.ref(item) for item in cache_tensors]
    del tensor, value, cache_tensors
    allocated.clear()
    paged.release_replay_metadata(plan)
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("msa_block_sparse", [False, True])
def test_prepare_decode_graph_replay_state_routes_metadata_and_lut_via_persistent_allocator(
    monkeypatch, msa_block_sparse: bool
):
    allocate, allocated = _recording_allocator()
    caps = _make_caps(
        mode="decode",
        max_batch=2,
        max_total_q=2,
        page_size=64,
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=128,
        max_page_table_width=4,
        max_work_items=64,
        max_partial_rows=64,
        num_cache_pages=16,
        msa_block_sparse=msa_block_sparse,
    )
    fake_plan = _fake_paged_plan(
        mode="decode", total_q=2, batch=2, msa_block_sparse=msa_block_sparse
    )
    monkeypatch.setattr(
        _scratch, "create_paged_plan", lambda *args, **kwargs: fake_plan
    )
    monkeypatch.setattr(
        _scratch,
        "plan_decode_graph_capacity",
        lambda **kwargs: PagedDecodeGraphCapacity(
            graph_ctas_per_sm=2,
            cta_tile_q=16,
            query_tiles_per_request=1,
            architecture_max_chunks_per_request=4,
            max_chunks_per_request=2,
            max_work_items=4,
            max_partial_rows=4,
            max_effective_kv_pages=4,
            worst_page_count=4,
            chunk_pages_lut=(1, 1, 2, 2),
        ),
    )

    with persistent_constant_allocator(allocate):
        plan = plan_paged_attention_scratch(caps)
        before_prepare = len(allocated)
        plan.prepare_decode_graph_replay_state(
            batch=2,
            total_q_capacity=2,
            max_page_table_width=4,
            max_cache_page_count=4,
        )

    assert plan._plan_metadata_cache is not None
    assert plan._decode_graph_chunk_pages_lut is not None
    cache_tensors = [
        value
        for item in fields(plan._plan_metadata_cache)
        if isinstance(
            value := getattr(plan._plan_metadata_cache, item.name), torch.Tensor
        )
    ]
    assert len(cache_tensors) == 9
    assert len(allocated) - before_prepare == 10
    for tensor in (*cache_tensors, plan._decode_graph_chunk_pages_lut):
        _assert_from_allocator(tensor, allocated[before_prepare:])
        assert tensor.dtype == torch.int32
    if msa_block_sparse:
        assert plan._decode_graph_chunk_pages_lut.tolist() == [0]
    else:
        assert plan._decode_graph_chunk_pages_lut.tolist() == [1, 1, 1, 2, 2]


def test_make_decode_chunk_pages_lut_tensor_persistent_and_default_modes():
    allocate, allocated = _recording_allocator()
    with persistent_constant_allocator(allocate):
        persistent_lut = make_decode_chunk_pages_lut_tensor(
            (2, 4, 8), device=torch.device("cpu"), persistent=True
        )
    assert len(allocated) == 1
    _assert_from_allocator(persistent_lut, allocated)
    assert persistent_lut.dtype == torch.int32
    assert persistent_lut.tolist() == [2, 2, 4, 8]

    with persistent_constant_allocator(_forbidding_allocator):
        workspace_lut = make_decode_chunk_pages_lut_tensor(
            (2, 4, 8), device=torch.device("cpu")
        )
    assert workspace_lut.dtype == torch.int32
    assert workspace_lut.tolist() == [2, 2, 4, 8]


@pytest.mark.parametrize(
    "tma_flag",
    [None, "use_paged_kv_tma_raw_desc_issue", "use_paged_kv_tma_fp8_raw_issue"],
)
def test_materialize_paged_resources_routes_all_retained_buffers_via_persistent_allocator(
    monkeypatch, tma_flag: str | None
):
    allocate, allocated = _recording_allocator()
    kv_heads = 2
    head_dim = 64
    k_cache = torch.empty((4, 64, kv_heads, head_dim), dtype=torch.bfloat16)
    v_cache = torch.empty((4, 64, kv_heads, head_dim), dtype=torch.bfloat16)
    plan = SimpleNamespace(num_kv_heads=kv_heads)

    if tma_flag is not None:
        _install_fake_tma_encoder(monkeypatch)
        kernel = SimpleNamespace(
            **{
                tma_flag: True,
                "kv_tma_plane_head_dim": 64,
                "stage_tile_rows": 64,
            }
        )
    else:
        kernel = SimpleNamespace()

    launchers = _PagedLaunchers(controls={}, forward_kernel=kernel)
    k_descale = torch.ones((4, 2), dtype=torch.float32)[:, :1]
    v_descale = torch.ones((4, 2), dtype=torch.float32)[:, :1]
    sink_bf16 = torch.ones((8,), dtype=torch.bfloat16)
    sink_strided = torch.ones((16,), dtype=torch.float32)[::2]

    with persistent_constant_allocator(allocate):
        res_empty_sink = materialize_paged_resources(
            k_cache=k_cache,
            v_cache=v_cache,
            plan=plan,
            launchers=launchers,
        )
        res_conversions = materialize_paged_resources(
            k_cache=k_cache,
            v_cache=v_cache,
            plan=plan,
            k_descale=k_descale,
            v_descale=v_descale,
            attention_sink_bias=sink_bf16,
            launchers=launchers,
        )
        res_strided_sink = materialize_paged_resources(
            k_cache=k_cache,
            v_cache=v_cache,
            plan=plan,
            attention_sink_bias=sink_strided,
            launchers=launchers,
        )

    head_stride_bytes = head_dim * k_cache.element_size()
    k_base = int(k_cache.view(torch.uint8).data_ptr())
    v_base = int(v_cache.view(torch.uint8).data_ptr())

    for resources in (res_empty_sink, res_conversions, res_strided_sink):
        k_desc, v_desc, k_ptrs, v_ptrs = resources["plane_tma_descs"]
        if tma_flag is None:
            assert k_desc is None and v_desc is None
            assert k_ptrs is v_ptrs
            assert k_ptrs.dtype == torch.int64
            assert torch.count_nonzero(k_ptrs) == 0
            _assert_from_allocator(k_ptrs, allocated)
        else:
            assert k_desc is not None and v_desc is not None
            for base, desc, ptrs in (
                (k_base, k_desc, k_ptrs),
                (v_base, v_desc, v_ptrs),
            ):
                _assert_from_allocator(desc, allocated)
                _assert_from_allocator(ptrs, allocated)
                assert desc.dtype == torch.uint64
                assert desc.shape == (kv_heads, 16)
                assert int(desc.data_ptr()) % 64 == 0
                assert ptrs.dtype == torch.int64
                expected_ptrs = [
                    int(desc.data_ptr())
                    + idx * int(desc.stride(0)) * desc.element_size()
                    for idx in range(kv_heads)
                ]
                assert all(addr % 64 == 0 for addr in expected_ptrs)
                assert ptrs.tolist() == expected_ptrs
                for head_idx in range(kv_heads):
                    expected_row = [
                        base + head_idx * head_stride_bytes + word for word in range(16)
                    ]
                    assert desc[head_idx].tolist() == expected_row
        for buffer in resources["optional_buffers"].values():
            _assert_from_allocator(buffer, allocated)

    assert res_empty_sink["optional_buffers"]["attention_sink_bias"].shape == (0,)
    assert set(res_conversions["optional_buffers"]) == {
        "k_descale",
        "v_descale",
        "attention_sink_bias",
    }
    assert (
        res_conversions["optional_buffers"]["attention_sink_bias"].dtype
        == torch.float32
    )
    assert res_strided_sink["optional_buffers"]["attention_sink_bias"].shape == (8,)


def test_tma_descriptor_rejects_misaligned_persistent_allocator(monkeypatch):
    _install_fake_tma_encoder(monkeypatch)
    cache = torch.empty((4, 64, 2, 64), dtype=torch.bfloat16)

    def misaligned_allocator(shape, *, dtype, device):
        numel = 1
        for dim in shape:
            numel *= dim
        raw = torch.empty((numel + 1,), dtype=dtype, device=device)
        return raw[1:].view(shape)

    with persistent_constant_allocator(misaligned_allocator):
        with pytest.raises(ValueError, match="64-byte aligned"):
            _encode_plane_tma_descriptors(
                cache, plane_cols=64, tile_rows=64, persistent=True
            )

    misaligned_desc = torch.empty((2 * 16 + 1,), dtype=torch.uint64)[1:].view(2, 16)
    with pytest.raises(ValueError, match="64-byte aligned"):
        _descriptor_row_ptrs(misaligned_desc, persistent=True)


def test_host_staging_ignores_non_cpu_default_device(monkeypatch):
    allocate, allocated = _recording_allocator()
    _install_fake_tma_encoder(monkeypatch)
    cache = torch.empty((4, 64, 2, 64), dtype=torch.bfloat16, device="cpu")
    fake_plan = _fake_paged_plan(mode="extend", total_q=4, batch=2)

    with torch.device("meta"), persistent_constant_allocator(allocate):
        lut = make_decode_chunk_pages_lut_tensor(
            (1, 2), device=torch.device("cpu"), persistent=True
        )
        desc = _encode_plane_tma_descriptors(
            cache, plane_cols=64, tile_rows=64, persistent=True
        )
        ptrs = _descriptor_row_ptrs(desc, persistent=True)
        cache_meta = _scratch._make_plan_metadata_cache(
            fake_plan, device=torch.device("cpu"), persistent=True
        )

    assert lut.tolist() == [1, 1, 2]
    assert desc.device.type == "cpu" and int(desc.data_ptr()) % 64 == 0
    assert ptrs.dtype == torch.int64 and ptrs.device.type == "cpu"
    assert int(cache_meta.kv_chunk_size_ptr.item()) == 64
    assert len(allocated) == 12


def test_paged_state_bind_retains_only_persistent_allocator_resources(monkeypatch):
    allocate, allocated = _recording_allocator()

    class _DummyScratchPlan:
        _q2k_indices_data_ptr = None

        def bind(self, *, metadata_launchers, k_cache, v_cache):
            del metadata_launchers
            return SimpleNamespace(
                k_cache=k_cache,
                v_cache=v_cache,
                scratch=SimpleNamespace(plan=SimpleNamespace(num_kv_heads=2)),
                k_descale=torch.ones(4, 2)[:, :1],
                v_descale=None,
                attention_sink_bias=torch.ones(4, dtype=torch.bfloat16),
            )

    state = _preparation._PagedState(
        scratch_plan=_DummyScratchPlan(),
        config=None,
        programs={
            "route": _PagedLaunchers(controls={}, forward_kernel=SimpleNamespace())
        },
        metadata={},
        controls=FrozenMapping({}),
    )
    monkeypatch.setattr(_preparation, "variant_key", lambda binding: "route")
    k_cache = torch.empty((2, 64, 2, 64), dtype=torch.bfloat16)
    v_cache = torch.empty((2, 64, 2, 64), dtype=torch.bfloat16)

    with persistent_constant_allocator(allocate):
        state.bind(_preparing=True, k_cache=k_cache, v_cache=v_cache)

    assert len(state.resources) == 1
    resources = next(iter(state.resources.values()))
    for tensor in resources["plane_tma_descs"]:
        if tensor is not None:
            _assert_from_allocator(tensor, allocated)
    for tensor in resources["optional_buffers"].values():
        _assert_from_allocator(tensor, allocated)


def test_ephemeral_and_compile_only_callers_never_hit_persistent_allocator(monkeypatch):
    _install_fake_tma_encoder(monkeypatch)
    caps = _make_caps(mode="extend", max_batch=2, max_total_q=4)
    plan = plan_paged_attention_scratch(caps)
    storage = torch.empty(plan.scratch_specs()[0].shape, dtype=torch.uint8)
    scratch = _materialize_paged_attention_scratch(
        plan.caps,
        storage,
        plan.layout,
        plan=None,
        plan_q=plan._plan_q,
        plan_output=plan._plan_output,
        plan_k_cache=plan._plan_k_cache,
        plan_v_cache=plan._plan_v_cache,
        planner_budget=plan._planner_budget,
        plan_metadata_cache=None,
        decode_graph_chunk_pages_lut=None,
        decode_graph_max_chunks_per_req=None,
        use_regular_decode_graph_replay=False,
        owner_scratch_plan=plan,
    )
    fake_plan = _fake_paged_plan(mode="extend", total_q=4, batch=2)
    cache = torch.empty((4, 64, 2, 64), dtype=torch.bfloat16)

    with persistent_constant_allocator(_forbidding_allocator):
        # Production B12XPagedAttentionScratch._copy_plan_metadata staging path.
        ephemeral_cache = scratch._copy_plan_metadata(fake_plan)
        assert int(ephemeral_cache.kv_chunk_size_ptr.item()) == 64
        assert int(ephemeral_cache.total_num_rows_ptr.item()) == 4

        # Legacy workspace staging and shape-only helpers.
        staged = _copy_int_metadata((0, 1, 2), device=torch.device("cpu"))
        assert staged.tolist() == [0, 1, 2]
        shape_only = _shape_only_cuda_tensor(
            (2, 4), dtype=torch.bfloat16, device=torch.device("cpu")
        )
        assert shape_only.shape == (2, 4)

        # Eager (_launchers is None) TMA descriptor and row-pointer helpers.
        eager_desc = _encode_plane_tma_descriptors(cache, plane_cols=64, tile_rows=64)
        eager_ptrs = _descriptor_row_ptrs(eager_desc)
        assert eager_desc.shape == (2, 16) and eager_ptrs.dtype == torch.int64

        # Compile-only FakeTensor binding builder.
        compile_config = GqaConfig(
            graph_ctas_per_sm=2,
            cta_tile_q=16,
            query_tiles_per_request=1,
            architecture_max_chunks_per_request=4,
            max_chunks_per_request=2,
            max_work_items=4,
            max_partial_rows=4,
            max_effective_kv_pages=4,
            worst_page_count=4,
            base_chunk_pages_runs=((4, 2),),
        )
        compile_caps = B12XPagedAttentionScratchCaps(
            device="cuda:0",
            mode="decode",
            dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            num_q_heads=16,
            num_kv_heads=1,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            max_total_q=2,
            max_batch=2,
            max_page_table_width=4,
            max_work_items=4,
            max_partial_rows=4,
            num_cache_pages=16,
            use_cuda_graph=True,
            config=compile_config,
        )
        invocation = _preparation.invocation_from_descriptors(
            compile_caps,
            operands={
                "q": {
                    "shape": (2, 16, 128),
                    "strides": (2048, 128, 1),
                    "dtype": "bfloat16",
                    "alignment": 16,
                },
                "k_cache": {
                    "shape": (16, 64, 1, 128),
                    "strides": (8192, 128, 128, 1),
                    "dtype": "bfloat16",
                    "alignment": 16,
                },
                "v_cache": {
                    "shape": (16, 64, 1, 128),
                    "strides": (8192, 128, 128, 1),
                    "dtype": "bfloat16",
                    "alignment": 16,
                },
                "output": {
                    "shape": (2, 16, 128),
                    "strides": (2048, 128, 1),
                    "dtype": "bfloat16",
                    "alignment": 16,
                },
                "page_table": {
                    "shape": (2, 4),
                    "strides": (4, 1),
                    "dtype": "int32",
                    "alignment": 16,
                },
                "cache_seqlens": {
                    "shape": (2,),
                    "strides": (1,),
                    "dtype": "int32",
                    "alignment": 16,
                },
                "cu_seqlens_q": {
                    "shape": (3,),
                    "strides": (1,),
                    "dtype": "int32",
                    "alignment": 16,
                },
            },
        )
        bindings = make_compile_bindings(
            compile_caps,
            compile_config,
            invocation,
            None,
        )
        assert len(bindings) >= 1


def _active_pool_ranges(pool: torch.cuda.MemPool) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for segment in pool.snapshot():
        for block in segment["blocks"]:
            if block["state"] != "inactive":
                addr = int(block["address"])
                ranges.append((addr, addr + int(block["size"])))
    return ranges


def _assert_in_ranges(tensor: torch.Tensor, ranges: list[tuple[int, int]]) -> None:
    if tensor.numel() == 0:
        return
    addr = int(tensor.untyped_storage().data_ptr())
    assert any(start <= addr < end for start, end in ranges), (
        f"tensor at {addr:#x} not found in persistent pool ranges"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_paged_retained_allocations_exit_transient_mempool_unpinned_cuda():
    device = torch.device("cuda", torch.cuda.current_device())
    persistent_pool = torch.cuda.MemPool()
    transient_pool = torch.cuda.MemPool()

    def allocate_persistent(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        with torch.cuda.use_mem_pool(persistent_pool, device=device):
            return torch.empty(shape, dtype=dtype, device=device)

    retained_plans = []
    retained_resources = []
    retained_states = []

    with persistent_constant_allocator(allocate_persistent):
        with torch.cuda.use_mem_pool(transient_pool, device=device):
            # Dense and MSA block-sparse decode plans.
            for msa_block_sparse in (False, True):
                decode_plan = plan_paged_attention_scratch(
                    _make_caps(
                        mode="decode",
                        device=str(device),
                        max_batch=2,
                        max_total_q=2,
                        msa_block_sparse=msa_block_sparse,
                    )
                )
                decode_plan.prepare_decode_graph_replay_state(
                    batch=2,
                    total_q_capacity=2,
                    max_page_table_width=4,
                    max_cache_page_count=4,
                )
                retained_plans.append(decode_plan)

            # Extend and verify plans.
            for mode in ("extend", "verify"):
                plan = plan_paged_attention_scratch(
                    _make_caps(
                        mode=mode, device=str(device), max_batch=2, max_total_q=4
                    )
                )
                page_table = (
                    torch.arange(4, dtype=torch.int32, device=device)
                    .unsqueeze(0)
                    .expand(2, -1)
                    .contiguous()
                )
                cache_seqlens = torch.tensor(
                    [64, 128], dtype=torch.int32, device=device
                )
                cu_seqlens_q = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
                plan.prepare_graph_replay_state(
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    active_total_q=4,
                )
                retained_plans.append(plan)
                del page_table, cache_seqlens, cu_seqlens_q

            # Direct materialize_paged_resources (non-TMA + real TMA descriptors).
            k_cache = torch.empty((16, 64, 1, 128), dtype=torch.bfloat16, device=device)
            v_cache = torch.empty((16, 64, 1, 128), dtype=torch.bfloat16, device=device)
            k_descale = torch.ones((4, 2), dtype=torch.float32, device=device)[:, :1]
            sink_bf16 = torch.ones((16,), dtype=torch.bfloat16, device=device)
            for kernel in (
                SimpleNamespace(),
                SimpleNamespace(
                    use_paged_kv_tma_raw_desc_issue=True,
                    kv_tma_plane_head_dim=64,
                    stage_tile_rows=64,
                ),
            ):
                resources = materialize_paged_resources(
                    k_cache=k_cache,
                    v_cache=v_cache,
                    plan=SimpleNamespace(num_kv_heads=1),
                    k_descale=k_descale,
                    attention_sink_bias=sink_bf16,
                    launchers=_PagedLaunchers(controls={}, forward_kernel=kernel),
                )
                retained_resources.append(resources)

            # Real _PagedState.bind(_preparing=True) ownership boundary check:
            # caller inputs and scratch live in transient_pool and are dropped,
            # while the prepared _PagedState remains alive across transient exit.
            decode_owner = retained_plans[0]
            scratch_buf = torch.empty(
                decode_owner.scratch_specs()[0].shape,
                dtype=torch.uint8,
                device=device,
            )
            q = torch.empty((2, 16, 128), dtype=torch.bfloat16, device=device)
            output = torch.empty((2, 16, 128), dtype=torch.bfloat16, device=device)
            page_table = (
                torch.arange(4, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand(2, -1)
                .contiguous()
            )
            cache_seqlens = torch.tensor([64, 64], dtype=torch.int32, device=device)
            cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
            key_binding = decode_owner.bind(
                scratch=scratch_buf,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                attention_sink_bias=sink_bf16,
            )
            route = _scratch.variant_key(key_binding)
            del key_binding
            state = _preparation._PagedState(
                scratch_plan=decode_owner,
                config=None,
                programs={
                    route: _PagedLaunchers(
                        controls={},
                        forward_kernel=SimpleNamespace(
                            use_paged_kv_tma_raw_desc_issue=True,
                            kv_tma_plane_head_dim=64,
                            stage_tile_rows=64,
                        ),
                    )
                },
                metadata=None,
                controls=FrozenMapping({}),
            )
            binding = state.bind(
                _preparing=True,
                scratch=scratch_buf,
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                output=output,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                attention_sink_bias=sink_bf16,
            )
            assert len(state.resources) == 1
            bound_res = next(iter(state.resources.values()))
            assert bound_res["plane_tma_descs"][0] is not None
            assert bound_res["plane_tma_descs"][1] is not None
            assert "attention_sink_bias" in bound_res["optional_buffers"]
            del bound_res
            retained_states.append(state)
            del (
                binding,
                scratch_buf,
                q,
                output,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
                k_cache,
                v_cache,
                k_descale,
                sink_bf16,
            )

    gc.collect()
    torch.cuda.synchronize(device)

    pinned_transient = _active_pool_ranges(transient_pool)
    assert pinned_transient == [], (
        f"transient pool retained pinned allocations: {pinned_transient}"
    )

    persistent_ranges = _active_pool_ranges(persistent_pool)
    assert persistent_ranges, "persistent pool must own retained paged tensors"
    for plan in retained_plans:
        for tensor in (
            plan._plan_q,
            plan._plan_output,
            plan._plan_k_cache,
            plan._plan_v_cache,
            plan._decode_graph_chunk_pages_lut,
        ):
            if tensor is not None:
                _assert_in_ranges(tensor, persistent_ranges)
        assert plan._plan_metadata_cache is not None
        for item in fields(plan._plan_metadata_cache):
            value = getattr(plan._plan_metadata_cache, item.name)
            if isinstance(value, torch.Tensor):
                _assert_in_ranges(value, persistent_ranges)
    for resources in (
        *retained_resources,
        *(r for s in retained_states for r in s.resources.values()),
    ):
        for tensor in resources["plane_tma_descs"]:
            if tensor is not None:
                _assert_in_ranges(tensor, persistent_ranges)
        for tensor in resources["optional_buffers"].values():
            _assert_in_ranges(tensor, persistent_ranges)
