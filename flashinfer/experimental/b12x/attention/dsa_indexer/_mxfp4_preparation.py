"""Capacity-compiled fused MXFP4 execution with caller-owned workspace."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType, SimpleNamespace

import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint16

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    compile_only_launches,
    load_programs,
    program_keys,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x._lib.scratch_layout import align_up
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import FrozenMapping

from ._mxfp4_tuning import effective_device_sms, resolve_mxfp4_serial_merge

_UNSET = object()


@dataclass(frozen=True)
class FusedMXFP4Layout:
    caps: object
    views: tuple
    nbytes: int

    def scratch_specs(self):
        return (
            scratch_buffer_spec(
                "paged_indexer.mxfp4", nbytes=self.nbytes, device=self.caps.device
            ),
        )

    def shapes_and_dtypes(self):
        return tuple((spec.shape, spec.dtype) for spec in self.scratch_specs())

    def merge_state_numel(self) -> int:
        """Return required int32 element count for ``merge_state``, or 0 if unused."""
        for name, shape, _dtype, _offset, _size in self.views:
            if name == "merge_state":
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                return numel
        return 0

    def bind(
        self,
        *,
        scratch,
        score_width=None,
        persistent_merge_state: torch.Tensor | None = None,
        self_reset: bool | None = None,
        **kwargs,
    ):
        storage = scratch_tensor(scratch, self.scratch_specs(), owner="fused MXFP4")
        adjustment = 0 if hasattr(storage, "fake_mode") else (-storage.data_ptr()) % 256
        views = {
            name: storage.narrow(0, offset + adjustment, size).view(dtype).view(shape)
            for name, shape, dtype, offset, size in self.views
        }
        if "merge_state" not in views:
            if persistent_merge_state is not None:
                raise ValueError(
                    "persistent_merge_state is not used by this MXFP4 plan "
                    "(merge_state_numel == 0)"
                )
        else:
            if persistent_merge_state is not None:
                expected = views["merge_state"]
                if not isinstance(persistent_merge_state, torch.Tensor):
                    raise TypeError("persistent_merge_state must be a torch.Tensor")
                if persistent_merge_state.dtype != expected.dtype:
                    raise TypeError(
                        f"persistent_merge_state must have dtype {expected.dtype}, "
                        f"got {persistent_merge_state.dtype}"
                    )
                if not persistent_merge_state.is_contiguous():
                    raise ValueError("persistent_merge_state must be contiguous")
                if persistent_merge_state.device != expected.device:
                    raise ValueError(
                        f"persistent_merge_state must be on {expected.device}, "
                        f"got {persistent_merge_state.device}"
                    )
                if persistent_merge_state.numel() < expected.numel():
                    raise ValueError(
                        f"persistent_merge_state too small: need >= {expected.numel()} "
                        f"int32 elements, got {persistent_merge_state.numel()}"
                    )
                if (
                    not hasattr(persistent_merge_state, "fake_mode")
                    and persistent_merge_state.data_ptr() % 16 != 0
                ):
                    raise ValueError(
                        "persistent_merge_state requires 16-byte alignment"
                    )
                # Bind directly to caller-owned persistent buffer (outside ScratchArena);
                # caller MUST pre-zero once before first use so no FillFunctor is captured.
                views["merge_state"] = (
                    persistent_merge_state.view(-1)
                    .narrow(0, 0, expected.numel())
                    .view(expected.shape)
                )
            elif not hasattr(storage, "fake_mode"):
                from .fused_indexer import dsa_fused_self_reset_enabled

                use_self_reset = (
                    dsa_fused_self_reset_enabled()
                    if self_reset is None
                    else bool(self_reset)
                )
                if use_self_reset:
                    # Zero-initialize merge_state only when self-resetting is enabled
                    # without a persistent_merge_state buffer (never double-zero when
                    # _FusedStateReset is active!).
                    views["merge_state"].zero_()
        width = (
            self.caps.max_candidates
            or self.caps.max_page_table_width * self.caps.page_size
        )
        return FusedMXFP4Runtime(
            scratch=MappingProxyType(views),
            score_width=width if score_width is None else score_width,
            **kwargs,
        )


@dataclass(frozen=True)
class FusedMXFP4Runtime:
    scratch: object
    score_width: int
    page_table: torch.Tensor
    cache_lengths: torch.Tensor
    active_width: torch.Tensor
    candidate_indices: torch.Tensor | None
    candidate_lengths: torch.Tensor | None
    candidate_output: torch.Tensor | None
    candidate_output_lengths: torch.Tensor | None


def resolve_fused_mxfp4_kwargs(query, config, device, *, sms: int | None = None):
    """Map the typed configuration to concrete kernel constructor choices."""
    from .fused_indexer import KV_LAYOUT_PAGED

    fused = config.mxfp4
    has_persistent_merge_state = (getattr(query, "operands", None) or {}).get(
        "persistent_merge_state"
    ) is not None
    self_reset = has_persistent_merge_state
    width = query.max_candidates or query.max_page_table_width * query.page_size
    if sms is None:
        sms = effective_device_sms(query, device)
    serial = resolve_mxfp4_serial_merge(query, config, sms)
    from .mxfp4 import dsa_cand_fast_lookup_enabled

    kwargs = dict(
        num_heads_static=query.num_q_heads,
        topk=512,
        kv_layout=KV_LAYOUT_PAGED,
        ctas_per_group=fused.ctas_per_row,
        num_sms=sms,
        merge_threshold=width if serial else 0,
        max_seq_capacity=width,
        k_quant_page_stride=query.page_size * 68,
        mxfp4=True,
        candidates=bool(query.max_candidates),
        page_size=query.page_size,
        score_width=width,
        tile_schedule=fused.tile_schedule,
        grid_layout=fused.grid_layout,
        ordered_output=fused.ordered_output,
        output_position_capacity=query.max_page_table_width * query.page_size,
        state_reset_pdl=bool(fused.state_reset_pdl) and not self_reset,
        self_reset=self_reset,
        vector_output_pairs=fused.vector_output_pairs,
        mxfp4_warp_weights=fused.mxfp4_warp_weights,
        mxfp4_aligned_q=fused.mxfp4_aligned_q,
        mxfp4_query_offset_mode=fused.mxfp4_query_offset_mode,
        mxfp4_unsigned_candidate_pages=fused.mxfp4_unsigned_candidate_pages,
        mxfp4_merge_bits=fused.mxfp4_merge_bits,
        mxfp4_histogram_count_bits=fused.mxfp4_histogram_count_bits,
        mxfp4_histogram_bitmap=fused.mxfp4_histogram_bitmap,
        mxfp4_serial_state_words=fused.mxfp4_serial_state_words,
        mxfp4_small_output=fused.mxfp4_small_output,
        mxfp4_partition_count=fused.mxfp4_partition_count,
        mxfp4_score_batch_tiles=fused.mxfp4_score_batch_tiles,
        mxfp4_cutoff_strategy=fused.mxfp4_cutoff_strategy,
        mxfp4_threads=fused.mxfp4_threads,
        mxfp4_score_passes=fused.mxfp4_score_passes,
        mxfp4_coop_residency=fused.mxfp4_coop_residency,
        mxfp4_compact_shared=fused.mxfp4_compact_shared,
        mxfp4_pool_vec_aligned=_query_pool_vec_aligned(query),
        mxfp4_cand_fast_lookup=bool(
            query.max_candidates and dsa_cand_fast_lookup_enabled()
        ),
    )
    return kwargs


def _kernel(query, config, device, *, sms: int | None = None):
    from .fused_indexer import DSAFusedIndexerKernel

    return DSAFusedIndexerKernel(
        **resolve_fused_mxfp4_kwargs(query, config, device, sms=sms)
    )


_MAX_MQ_HIER_BLOCKS = 131072
_MAX_MQ_HIER_BLOCK_ELEMENTS = 67108864  # <= 128 MiB uint16 block-max buffer


def _single_row_page_table(query) -> bool:
    pt = query.operands.get("page_table")
    if pt is None:
        return False
    pt_rows = int(pt["shape"][0])
    strides = pt.get("strides")
    return pt_rows == 1 or (
        strides is not None and len(strides) > 0 and int(strides[0]) == 0
    )


def _explicit_request_page_table(query) -> bool:
    if (
        query.operands.get("request_ids") is not None
        or query.operands.get("query_start_loc") is not None
    ):
        return True
    pt = query.operands.get("page_table")
    if pt is None or _single_row_page_table(query):
        return False
    pt_rows = int(pt["shape"][0])
    return pt_rows != query.max_q_rows


def _query_num_requests(query) -> int:
    operands = getattr(query, "operands", None) or {}
    qsl = operands.get("query_start_loc")
    if qsl is not None:
        return max(0, int(qsl["shape"][0]) - 1)
    pt = operands.get("page_table")
    if pt is not None:
        pt_rows = int(pt["shape"][0])
        pt_strides = pt.get("strides")
        if pt_rows == 1 or (pt_strides is not None and int(pt_strides[0]) == 0):
            return 1
        if pt_rows != query.max_q_rows:
            return pt_rows
    return 0


def _query_request_aligned(query) -> bool:
    operands = getattr(query, "operands", None) or {}
    qsl = operands.get("query_start_loc")
    if qsl is None:
        return False
    num_requests = max(0, int(qsl["shape"][0]) - 1)
    # Require strictly multi-query requests (> 1 query/request on average):
    # standard 1-query/request batched decode (rows == num_requests) must stay
    # on packed q_tile=4 without weighted_split prologue/merge_splits overhead.
    return num_requests > 0 and num_requests < query.max_q_rows <= num_requests * 6


def _query_shared_page_table_compile_eligible(query) -> bool:
    """Return True when page_table is guaranteed single-row (stride=0) and request_mode != 1."""
    operands = getattr(query, "operands", None) or {}
    return _single_row_page_table(query) and operands.get("request_ids") is None


def _query_pool_vec_aligned(query) -> bool:
    """Return True when index_k_cache base pointer and page stride are 16-byte aligned."""
    if (query.page_size * 68) % 16 != 0:
        return False
    operands = getattr(query, "operands", None) or {}
    k_op = operands.get("index_k_cache")
    if k_op is None:
        return False
    if int(k_op.get("alignment", 0)) < 16:
        return False
    strides = k_op.get("strides")
    if strides is not None and len(strides) > 0 and int(strides[0]) % 16 != 0:
        return False
    return True


def _multiquery_dense_spec(query, config, device, *, sms: int | None = None):
    """Return ``(q_tile, ctas)`` when request-grouped dense multi-query applies."""
    if query.candidate_topk_blocks or query.max_candidates:
        return None
    if query.max_q_rows < 2:
        return None
    width = query.max_page_table_width * query.page_size
    if width <= 512:
        return None
    fused = config.mxfp4
    if config.fused_merge != "auto":
        return None
    explicit_req = _explicit_request_page_table(query)
    if not explicit_req and query.max_q_rows < 16:
        return None
    from ._mxfp4_tuning import (
        default_ctas,
        default_fused_config,
        device_compute_capability,
        multiquery_ctas,
        multiquery_q_tile,
    )

    if sms is None:
        sms = effective_device_sms(query, device)
    default_cfg = default_fused_config(
        query, device, ctas_per_row=fused.ctas_per_row, sms=sms
    )
    if replace(fused, mxfp4_mq_q_tile=0) != default_cfg:
        return None
    num_requests = _query_num_requests(query)
    req_aligned = _query_request_aligned(query)
    q_tile = (
        int(fused.mxfp4_mq_q_tile)
        if fused.mxfp4_mq_q_tile != 0
        else multiquery_q_tile(
            query.max_q_rows,
            query.num_q_heads,
            width=width,
            sms=sms,
            num_requests=num_requests,
            request_aligned=req_aligned,
            compute_capability=device_compute_capability(device),
        )
    )
    if fused.ctas_per_row == default_ctas(query.max_q_rows, width, sms):
        ctas = multiquery_ctas(
            query.max_q_rows,
            width,
            sms,
            q_tile,
            num_groups=num_requests if req_aligned and q_tile <= 6 else None,
        )
    else:
        ctas = max(1, min((width + 255) // 256, fused.ctas_per_row))
    return (q_tile, ctas)


def _multiquery_hierarchical_spec(query, config, device, *, sms: int | None = None):
    """Return ``(q_tile, ctas, max_blocks)`` for direct multi-query Layer-20 path."""
    if not query.candidate_topk_blocks or query.max_q_rows < 2:
        return None
    if (
        query.max_q_rows < 16
        and _single_row_page_table(query)
        and not _explicit_request_page_table(query)
    ):
        return None
    width = query.max_page_table_width * query.page_size
    max_blocks = max(1, (width + 7) // 8)
    # Keep direct uint16 block-max buffer bounded (<= 1M context / 131072 blocks
    # and <= 128 MiB total uint16 scratch); larger capacities fall back to the
    # bounded streaming HierarchicalFusedMXFP4 path.
    if max_blocks > _MAX_MQ_HIER_BLOCKS or (
        query.max_q_rows * max_blocks > _MAX_MQ_HIER_BLOCK_ELEMENTS
    ):
        return None
    from ._mxfp4_tuning import (
        default_ctas,
        device_compute_capability,
        multiquery_ctas,
        multiquery_q_tile,
    )

    if sms is None:
        sms = effective_device_sms(query, device)
    num_requests = _query_num_requests(query)
    req_aligned = _query_request_aligned(query)
    fused = config.mxfp4
    q_tile = (
        int(fused.mxfp4_mq_q_tile)
        if fused.mxfp4_mq_q_tile != 0
        else multiquery_q_tile(
            query.max_q_rows,
            query.num_q_heads,
            width=width,
            hierarchical=True,
            sms=sms,
            num_requests=num_requests,
            request_aligned=req_aligned,
            compute_capability=device_compute_capability(device),
        )
    )
    if fused.ctas_per_row == default_ctas(query.max_q_rows, width, sms):
        ctas = multiquery_ctas(
            query.max_q_rows,
            width,
            sms,
            q_tile,
            hierarchical=True,
            num_groups=num_requests if req_aligned and q_tile <= 6 else None,
        )
    else:
        ctas = max(1, min((width + 255) // 256, fused.ctas_per_row))
    return (q_tile, ctas, max_blocks)


def _multiquery_dispatch_plan(
    query,
    device,
    q_tile: int,
    base_ctas: int,
    *,
    hierarchical: bool,
    sms: int | None = None,
) -> tuple[int, bool, int, int]:
    """Return ``(eff_ctas_alloc, weighted_split, launch_ctas, p1_splits)`` for Wave 26 DSA."""
    from .hierarchical_fused import (
        dsa_hier_merge_p1_splits,
        dsa_hier_merge_p1_splits_m8,
        dsa_hier_merge_split2_enabled,
    )
    from .mxfp4 import (
        _DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP,
        _DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP,
        _DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT,
        dsa_indexer_min_keys_per_cta,
        dsa_small_group_long_ctx_uncap_enabled,
        multiquery_merge_splits,
        weighted_multiquery_grid,
    )

    if sms is None:
        sms = effective_device_sms(query, device)
    width = query.max_page_table_width * query.page_size
    num_requests = _query_num_requests(query)
    req_aligned = _query_request_aligned(query)
    weighted_split = False
    eff_ctas = int(base_ctas)
    launch_ctas = 0
    if req_aligned and q_tile <= 6 and num_requests >= 2:
        weighted_split, eff_ctas, launch_ctas = weighted_multiquery_grid(
            query.max_q_rows,
            width,
            sms,
            q_tile,
            num_requests,
            base_ctas,
        )
    if not hierarchical:
        merge_splits = multiquery_merge_splits(query.max_q_rows, eff_ctas, sms)
        return eff_ctas, weighted_split, launch_ctas, merge_splits
    p1_splits = 1
    if hierarchical:
        num_groups = (
            num_requests
            if (req_aligned and q_tile <= 6 and num_requests > 0)
            else (query.max_q_rows + q_tile - 1) // q_tile
        )
        req_p1 = (
            dsa_hier_merge_p1_splits_m8()
            if query.max_q_rows <= 8
            else dsa_hier_merge_p1_splits()
        )
        if (
            num_groups <= 2
            and query.max_q_rows <= 8
            and dsa_hier_merge_split2_enabled()
            and req_p1 > 1
        ):
            if (not weighted_split) and dsa_indexer_min_keys_per_cta() < 2048:
                small_cap = (
                    _DSA_INDEXER_SMALL_GROUP_LONG_CTX_CTA_CAP
                    if (
                        dsa_small_group_long_ctx_uncap_enabled()
                        and width >= _DSA_INDEXER_SMALL_GROUP_LONG_CTX_MIN_EXTENT
                    )
                    else _DSA_INDEXER_SMALL_GROUP_EFF_CTA_CAP
                )
                eff_ctas = min(eff_ctas, small_cap)
            if eff_ctas >= 128:
                p1_splits = req_p1
            elif eff_ctas >= 16:
                p1_splits = dsa_hier_merge_p1_splits()
    return eff_ctas, weighted_split, launch_ctas, p1_splits


def workspace_layout(
    caps,
    query,
    config,
    device,
    *,
    sms: int | None = None,
    multiquery_dense: object = _UNSET,
    multiquery_hierarchical: object = _UNSET,
    multiquery_merge_splits: object = _UNSET,
    kernel: object | None = None,
):
    """Lay out bounded carries and output temporaries in one aligned byte view."""
    rows = caps.max_q_rows
    if caps.candidate_topk_blocks:
        mq_hier = (
            _multiquery_hierarchical_spec(query, config, device, sms=sms)
            if multiquery_hierarchical is _UNSET
            else multiquery_hierarchical
        )
        if mq_hier is not None:
            from .hierarchical_fused import multiquery_hierarchical_scratch_shapes

            q_tile, ctas, max_blocks = mq_hier
            eff_ctas, _, _, p1_splits = _multiquery_dispatch_plan(
                query, device, q_tile, ctas, hierarchical=True, sms=sms
            )
            shapes = {
                name: (shape, dtype)
                for name, (dtype, shape) in multiquery_hierarchical_scratch_shapes(
                    rows, eff_ctas, max_blocks, p1_splits=p1_splits
                ).items()
            }
        else:
            from .hierarchical_fused import hierarchical_scratch_shapes

            shapes = {
                name: (shape, dtype)
                for name, (dtype, shape) in hierarchical_scratch_shapes(
                    rows, config.mxfp4.ctas_per_row
                ).items()
            }
    else:
        mq_dense = (
            _multiquery_dense_spec(query, config, device, sms=sms)
            if multiquery_dense is _UNSET
            else multiquery_dense
        )
        if mq_dense is not None:
            from .mxfp4 import multiquery_scratch_shapes

            q_tile, ctas = mq_dense
            eff_ctas, _, _, resolved_merge_splits = _multiquery_dispatch_plan(
                query, device, q_tile, ctas, hierarchical=False, sms=sms
            )
            merge_splits = (
                resolved_merge_splits
                if multiquery_merge_splits is _UNSET
                else int(multiquery_merge_splits)
            )
            shapes = {
                name: (shape, dtype)
                for name, (dtype, shape) in multiquery_scratch_shapes(
                    rows,
                    eff_ctas,
                    merge_splits=merge_splits,
                ).items()
            }
        else:
            resolved_kernel = (
                _kernel(query, config, device, sms=sms) if kernel is None else kernel
            )
            pack, state = resolved_kernel.merge_scratch_elements(rows)
            shapes = {
                "selected_values": ((rows, 512), torch.float32),
                "pack_values": ((pack,), torch.float32),
                "pack_indices": ((pack,), torch.int32),
                "merge_state": ((state,), torch.int32),
            }
            if not config.mxfp4.ordered_output:
                shapes.update(
                    raw_indices=((rows, 512), torch.int32),
                    raw_values=((rows, 512), torch.float32),
                )
    offset, views = 0, []
    for name, (shape, dtype) in shapes.items():
        offset = align_up(offset, 256)
        size = dtype.itemsize
        for dim in shape:
            size *= dim
        views.append((name, tuple(shape), dtype, offset, size))
        offset += size
    return FusedMXFP4Layout(caps, tuple(views), offset + 255)


def _ordinary_arguments(values, views, score_width, ordered_output):
    from .kernel import _to_kernel_tensor

    lengths = values["cache_lengths"]
    output_ids = values["output_indices"] if ordered_output else views["raw_indices"]
    output_values = values["output_scores"] if ordered_output else views["raw_values"]
    ids = values["candidate_indices"]
    counts = values["candidate_lengths"]
    if ids is None:
        ids, counts = output_ids, lengths
    page_table = values["page_table"]
    if page_table.stride(0) == 0:
        # CuTe omits static broadcast strides from the launch ABI. Represent
        # the shared table as one physical row with the prepared stride ABI.
        columns = page_table.shape[1]
        page_table = page_table.as_strided((1, columns), (columns, 1))
    tensors = (
        values["q_mxfp4"],
        values["query_weights"],
        values["index_k_cache"],
        values["q_scales"],
        page_table,
        lengths,
        lengths,
        lengths,
        output_ids,
        output_values,
        views["pack_values"],
        views["pack_indices"],
        views["merge_state"],
    )
    dtypes = (
        Uint8,
        BFloat16,
        Uint8,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Float32,
        Int32,
        Int32,
    )
    alignments = (1, 2, 16, 1, 4, 4, 4, 4, 4, 4, 16, 16, 16)
    args = tuple(
        _to_kernel_tensor(t, d, assumed_align=a)
        for t, d, a in zip(tensors, dtypes, alignments, strict=True)
    )
    operands = tuple(
        _to_kernel_tensor(t, d, assumed_align=a)
        for t, d, a in (
            (values["q_scales"], Uint8, 1),
            (values["active_width"], Int32, 4),
            (ids, Int32, 4),
            (counts, Int32, 4),
        )
    )
    return (*args, current_cuda_stream(), (*operands, Int32(score_width)))


def _hierarchical_arguments(values, views, width, ctas):
    from .mxfp4 import _ptr

    rows = values["q_mxfp4"].shape[0]
    page_table = values["page_table"]
    stride = 0 if page_table.shape[0] == 1 else page_table.stride(0)
    tensors = (
        values["q_mxfp4"],
        values["q_scales"],
        values["query_weights"],
        values["index_k_cache"],
        page_table,
        values["cache_lengths"],
        values["active_width"],
        values["output_indices"],
        values["output_scores"],
        views["block_indices"],
        views["block_values"],
        views["partial_indices"],
        views["partial_values"],
        views["partial_counts"],
        views["state"],
    )
    dtypes = (
        Uint8,
        Uint8,
        BFloat16,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Int32,
        Float32,
        Int32,
        Float32,
        Int32,
        Int32,
    )
    local = tuple(_ptr(t, d) for t, d in zip(tensors, dtypes, strict=True))
    local = (
        *local,
        Int32(rows),
        Int32(width),
        Int32(page_table.shape[1]),
        Int64(stride),
        Int64(values["index_k_cache"].stride(0)),
        Int64(values["index_k_cache"].shape[0]),
    )
    merge = None
    if ctas > 1:
        merge = (*local[5:14], Int32(rows))
    return local, merge


@dataclass(frozen=True)
class FusedMXFP4Programs:
    fused: object
    reset: object
    local: object
    merge: object
    sort: object
    quantize: object
    write: object
    facts: FrozenMapping
    quantize_rope: object = None

    @property
    def __b12x_dependencies__(self):
        return tuple(
            p
            for p in (
                self.fused,
                self.reset,
                self.local,
                self.merge,
                self.sort,
                self.quantize,
                self.write,
                self.quantize_rope,
            )
            if p is not None
        )

    @property
    def __b12x_programs__(self):
        return program_keys(self.__b12x_dependencies__)


def _request_meta_args(values):
    request_ids = values.get("request_ids")
    query_start_loc = values.get("query_start_loc")
    page_table = values["page_table"]
    if request_ids is not None:
        return request_ids, Int32(1), Int32(page_table.shape[0])
    if query_start_loc is not None:
        return query_start_loc, Int32(2), Int32(query_start_loc.shape[0] - 1)
    return values["cache_lengths"], Int32(0), Int32(page_table.shape[0])


def _multiquery_dense_arguments(values, views, width, ctas):
    from .mxfp4 import _ptr

    rows = values["q_mxfp4"].shape[0]
    page_table = values["page_table"]
    stride = 0 if page_table.shape[0] == 1 else page_table.stride(0)
    request_meta, request_mode, num_requests = _request_meta_args(values)
    tensors = (
        values["q_mxfp4"],
        values["q_scales"],
        values["query_weights"],
        values["index_k_cache"],
        page_table,
        request_meta,
        values["cache_lengths"],
        values["active_width"],
        values["output_indices"],
        values["output_scores"],
        views["partial_indices"],
        views["partial_values"],
        views["partial_counts"],
        views["state"],
    )
    dtypes = (
        Uint8,
        Uint8,
        BFloat16,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Int32,
        Uint16,
        Int32,
        Int32,
    )
    local = tuple(_ptr(t, d) for t, d in zip(tensors, dtypes, strict=True))
    local = (
        *local,
        Int32(rows),
        Int32(width),
        Int32(page_table.shape[1]),
        Int64(stride),
        Int64(values["index_k_cache"].stride(0)),
        Int64(values["index_k_cache"].shape[0]),
        request_mode,
        num_requests,
    )
    merge = None
    if ctas > 1:
        merge = (*local[8:13], Int32(rows))
    return local, merge


def _multiquery_hierarchical_arguments(values, views, width, ctas):
    from .mxfp4 import _ptr

    rows = values["q_mxfp4"].shape[0]
    page_table = values["page_table"]
    stride = 0 if page_table.shape[0] == 1 else page_table.stride(0)
    request_meta, request_mode, num_requests = _request_meta_args(values)
    block_vals = views["block_values_u16"]
    block_row_stride = Int64(block_vals.stride(0))
    tensors = (
        values["q_mxfp4"],
        values["q_scales"],
        values["query_weights"],
        values["index_k_cache"],
        page_table,
        request_meta,
        values["cache_lengths"],
        values["active_width"],
        values["output_indices"],
        values["output_scores"],
        views["partial_indices"],
        views["partial_values"],
        views["partial_counts"],
        block_vals,
        views["state"],
    )
    dtypes = (
        Uint8,
        Uint8,
        BFloat16,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Int32,
        Uint16,
        Int32,
        Uint16,
        Int32,
    )
    local = tuple(_ptr(t, d) for t, d in zip(tensors, dtypes, strict=True))
    local = (
        *local,
        Int32(rows),
        Int32(width),
        Int32(page_table.shape[1]),
        Int64(stride),
        Int64(values["index_k_cache"].stride(0)),
        Int64(values["index_k_cache"].shape[0]),
        block_row_stride,
        request_mode,
        num_requests,
    )
    merge_expand = (
        *local[6:14],
        _ptr(values["candidate_output"], Int32),
        _ptr(values["candidate_output_lengths"], Int32),
        Int32(rows),
        Int32(width),
        block_row_stride,
    )
    return local, merge_expand


def _compile_multiquery_dense(
    query,
    q_tile,
    ctas,
    facts,
    *,
    use_pdl: bool = False,
    weighted_split: bool = False,
    launch_ctas: int = 0,
    merge_splits: int = 1,
    specialize_shared_page_table: bool = False,
    specialize_pool_vec_aligned: bool = False,
    hoist_qs_scales: bool = True,
):
    from .mxfp4 import (
        MultiQueryFusedMXFP4,
        dsa_hier_prefilter_enabled,
        dsa_indexer_min_keys_per_cta,
        dsa_mq_exact_nwave_enabled,
        dsa_mq_nat_align_enabled,
        dsa_mq_pack4b_enabled,
        dsa_small_group_long_ctx_uncap_enabled,
    )

    min_keys_per_cta = dsa_indexer_min_keys_per_cta()
    prefilter = dsa_hier_prefilter_enabled()
    long_ctx_uncap = dsa_small_group_long_ctx_uncap_enabled()
    eff_sms = int(facts.get("effective_sms", 0) or 0)
    # Wave 32-3B: For q_tile >= 10 (heads <= 32), prefer pack4b (carry_cap=1664
    # at q_tile=11, 2-tile BAR.SYNC skip, 1x STS.32) whenever max_cta_span <= 65536
    # (up to 256K raw context at ctas=2), and fall back cleanly to carry5b
    # (24-bit carry, carry_cap=1328) beyond 256K where pack4b would overflow.
    pack4b_kw: dict[str, bool] = {}
    if (
        dsa_mq_exact_nwave_enabled()
        and int(q_tile) >= 10
        and int(query.num_q_heads) <= 32
        and dsa_mq_pack4b_enabled()
    ):
        width = int(query.max_page_table_width) * int(query.page_size)
        total_tiles16 = (width + 15) // 16
        max_cta_span = ((total_tiles16 + int(ctas) - 1) // int(ctas)) * 16
        if max_cta_span <= 65536:
            pack4b_kw = {"pack4b": True, "carry5b": False}
    obj = MultiQueryFusedMXFP4(
        query.num_q_heads,
        query.page_size,
        ctas,
        q_tile,
        use_pdl=use_pdl,
        min_keys_per_cta=min_keys_per_cta,
        prefilter=prefilter,
        weighted_split=weighted_split,
        launch_ctas=launch_ctas,
        merge_splits=merge_splits,
        specialize_shared_page_table=specialize_shared_page_table,
        specialize_pool_vec_aligned=specialize_pool_vec_aligned,
        hoist_qs_scales=hoist_qs_scales,
        long_ctx_uncap=long_ctx_uncap,
        **pack4b_kw,
        **({"sm_count": eff_sms} if eff_sms > 0 else {}),
    )
    dtypes = (
        Uint8,
        Uint8,
        BFloat16,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Int32,
        Uint16,
        Int32,
        Int32,
    )
    use_nat_align = bool(int(q_tile) >= 8 and dsa_mq_nat_align_enabled())
    align_by_dtype = {Int32: 4, Float32: 4, Uint16: 2, BFloat16: 2, Uint8: 1}
    pointers = tuple(
        make_ptr(
            d,
            256,
            cute.AddressSpace.gmem,
            assumed_align=align_by_dtype[d] if use_nat_align else 1,
        )
        for d in dtypes
    )
    base_key = (query.num_q_heads, query.page_size, ctas, q_tile, bool(use_pdl))
    local_spec_key = (
        *base_key,
        int(min_keys_per_cta),
        bool(obj.weighted_split),
        int(obj.launch_ctas),
        int(obj.merge_splits_active),
        bool(obj.specialize_shared_page_table),
        bool(obj.specialize_pool_vec_aligned),
        bool(obj.hoist_qs_scales),
        bool(obj.long_ctx_uncap),
        *(("pack4b",) if obj.pack4b else ()),
        *(("cut_f32",) if obj.cut_f32 else ()),
        *(("carry5b",) if obj.carry5b else ()),
        *(
            ("exact_2wave", int(obj.sm_count))
            if (obj.exact_2wave or obj.exact_nwave)
            else ()
        ),
        *(("exact_nwave",) if obj.exact_nwave else ()),
        *(("reverse_scan",) if obj.reverse_scan else ()),
        *(("kload_opt",) if obj.k_prefetch else ()),
        *(("kload_batch",) if obj.kload_batch else ()),
        *(("const_evict_false",) if obj.const_evict_false else ()),
        *(("nat_align",) if use_nat_align else ()),
        *(("fast_index",) if obj.fast_index else ()),
        *(("prune_dead_b2",) if obj.prune_dead_batch2 else ()),
        *(("decode_port_w309",) if obj.decode_port_w309 else ()),
    )
    merge_spec_key = (
        *base_key,
        bool(prefilter),
        int(obj.merge_splits_active),
        *(("nat_align",) if use_nat_align else ()),
        *(("fast_merge2",) if obj.fast_merge2 else ()),
    )
    local = b12x_compile(
        obj.local,
        *pointers,
        Int32(query.max_q_rows),
        Int32(1),
        Int32(1),
        Int64(1),
        Int64(query.page_size * 68),
        Int64(1),
        Int32(0),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "attention.indexer.mxfp4_multiquery_local", 22, local_spec_key
        ),
    )
    merge = None
    if ctas > 1:
        merge = b12x_compile(
            obj.merge,
            *pointers[8:13],
            Int32(query.max_q_rows),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.indexer.mxfp4_multiquery_merge", 14, merge_spec_key
            ),
        )
    return local, merge


def _compile_multiquery_hierarchical(
    query,
    q_tile,
    ctas,
    facts,
    *,
    use_pdl: bool = False,
    weighted_split: bool = False,
    launch_ctas: int = 0,
    p1_splits: int = 1,
    specialize_pool_vec_aligned: bool = False,
    hoist_qs_scales: bool = True,
):
    from .hierarchical_fused import (
        MultiQueryHierarchicalMXFP4,
        dsa_hier_merge_ballot_emit_enabled,
        dsa_hier_merge_split2_enabled,
        dsa_hier_prefilter_enabled,
    )
    from .mxfp4 import (
        dsa_indexer_min_keys_per_cta,
        dsa_small_group_long_ctx_uncap_enabled,
    )

    min_keys_per_cta = dsa_indexer_min_keys_per_cta()
    split2 = dsa_hier_merge_split2_enabled()
    ballot_emit = dsa_hier_merge_ballot_emit_enabled()
    prefilter = dsa_hier_prefilter_enabled()
    long_ctx_uncap = dsa_small_group_long_ctx_uncap_enabled()
    obj = MultiQueryHierarchicalMXFP4(
        query.num_q_heads,
        query.page_size,
        ctas,
        q_tile,
        use_pdl=use_pdl,
        min_keys_per_cta=min_keys_per_cta,
        split2=split2,
        ballot_emit=ballot_emit,
        prefilter=prefilter,
        weighted_split=weighted_split,
        launch_ctas=launch_ctas,
        p1_splits=p1_splits,
        long_ctx_uncap=long_ctx_uncap,
        specialize_pool_vec_aligned=specialize_pool_vec_aligned,
        hoist_qs_scales=hoist_qs_scales,
    )
    dtypes = (
        Uint8,
        Uint8,
        BFloat16,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Int32,
        Uint16,
        Int32,
        Uint16,
        Int32,
    )
    pointers = tuple(
        make_ptr(d, 256, cute.AddressSpace.gmem, assumed_align=1) for d in dtypes
    )
    base_key = (query.num_q_heads, query.page_size, ctas, q_tile, bool(use_pdl))
    local_spec_key = (
        *base_key,
        int(min_keys_per_cta),
        bool(obj.weighted_split),
        int(obj.launch_ctas),
        int(obj.p1_splits_active),
        bool(obj.long_ctx_uncap),
        bool(obj.specialize_pool_vec_aligned),
        bool(obj.hoist_qs_scales),
        *(("hier_port_w309",) if obj.hier_port_w309 else ()),
        *(("cut_f32",) if obj.cut_f32 else ()),
    )
    merge_spec_key = (
        *base_key,
        bool(split2),
        bool(ballot_emit),
        bool(prefilter),
        ("w26_p1", int(obj.p1_splits_active)),
    )
    local = b12x_compile(
        obj.local,
        *pointers,
        Int32(query.max_q_rows),
        Int32(1),
        Int32(1),
        Int64(1),
        Int64(query.page_size * 68),
        Int64(1),
        Int64(1),
        Int32(0),
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "attention.indexer.mxfp4_mq_hier_local", 20, local_spec_key
        ),
    )
    merge_expand = b12x_compile(
        obj.merge_expand,
        *pointers[6:14],
        make_ptr(Int32, 256, cute.AddressSpace.gmem, assumed_align=1),
        make_ptr(Int32, 256, cute.AddressSpace.gmem, assumed_align=1),
        Int32(query.max_q_rows),
        Int32(1),
        Int64(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "attention.indexer.mxfp4_mq_hier_merge_expand", 11, merge_spec_key
        ),
    )
    return local, merge_expand


def _compile_hierarchical(query, config, facts):
    from .hierarchical_fused import HierarchicalFusedMXFP4

    obj = HierarchicalFusedMXFP4(
        query.num_q_heads, query.page_size, config.mxfp4.ctas_per_row
    )
    dtypes = (
        Uint8,
        Uint8,
        BFloat16,
        Uint8,
        Int32,
        Int32,
        Int32,
        Int32,
        Float32,
        Int32,
        Float32,
        Int32,
        Float32,
        Int32,
        Int32,
    )
    pointers = tuple(
        make_ptr(d, 256, cute.AddressSpace.gmem, assumed_align=1) for d in dtypes
    )
    args = (
        *pointers,
        Int32(query.max_q_rows),
        Int32(1),
        Int32(1),
        Int64(1),
        Int64(query.page_size * 68),
        Int64(1),
        current_cuda_stream(),
    )
    local = b12x_compile(
        obj.local,
        *args,
        compile_spec=KernelCompileSpec.from_key(
            "attention.indexer.mxfp4_hierarchical_local", 5, (facts.to_dict(),)
        ),
    )
    merge = None
    if config.mxfp4.ctas_per_row > 1:
        merge = b12x_compile(
            obj.merge,
            *pointers[5:14],
            Int32(query.max_q_rows),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.indexer.mxfp4_hierarchical_merge", 3, (facts.to_dict(),)
            ),
        )
    return local, merge


def _fused_mxfp4_env_key(query_payload, config_payload, ordinal):
    del query_payload, config_payload
    from .mxfp4 import dsa_hier_prefilter_enabled, dsa_mq_merge_split_enabled

    return (
        dsa_hier_prefilter_enabled(),
        dsa_mq_merge_split_enabled(),
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_DSA_INDEXER_PDL"),
    )


@program_cache(scope="preparation", context_key=_fused_mxfp4_env_key)
def compile_fused_mxfp4(query_payload, config_payload, ordinal):
    """Compile selected programs from capacity metadata without live allocations."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.preparation.device import detect_device
    from ._tuning import DsaIndexerConfig, DsaIndexerQuery
    from .mxfp4 import (
        _compile,
        _FusedStateReset,
        dsa_mq_hoist_qs_enabled,
        dsa_mq_specialize_enabled,
    )
    from .fused_indexer import (
        _COOP_STATE_WORDS,
        _FUSED_COARSE1,
        _FUSED_STATE_ARRIVAL,
        dsa_fused_indexer_compact_smem_enabled,
    )

    query = DsaIndexerQuery(**dict(query_payload))
    config = DsaIndexerConfig.from_config(FrozenMapping(config_payload))
    detected = detect_device(torch.device("cuda", ordinal))
    caps = SimpleNamespace(
        device=torch.device("cuda", ordinal),
        max_q_rows=query.max_q_rows,
        max_candidates=query.max_candidates,
        max_page_table_width=query.max_page_table_width,
        page_size=query.page_size,
        candidate_topk_blocks=query.candidate_topk_blocks,
    )
    eff_sms = effective_device_sms(query, detected)
    kwargs = resolve_fused_mxfp4_kwargs(query, config, detected, sms=eff_sms)
    mq_dense = _multiquery_dense_spec(query, config, detected, sms=eff_sms)
    mq_hier = _multiquery_hierarchical_spec(query, config, detected, sms=eff_sms)
    mq_dispatch = None
    if query.candidate_topk_blocks and mq_hier is not None:
        mq_dispatch = _multiquery_dispatch_plan(
            query, detected, mq_hier[0], mq_hier[1], hierarchical=True, sms=eff_sms
        )
    elif (not query.candidate_topk_blocks) and mq_dense is not None:
        mq_dispatch = _multiquery_dispatch_plan(
            query, detected, mq_dense[0], mq_dense[1], hierarchical=False, sms=eff_sms
        )
    use_pdl = sm120_consumer_pdl_enabled(ordinal, env_var="B12X_DSA_INDEXER_PDL")
    mq_spec_enabled = dsa_mq_specialize_enabled()
    # Do not compile-time specialize shared_page_table: a plan prepared without request_ids
    # can be bound with multi-request request_ids (e.g. prefill18432 ragged chunks). Keep
    # pool_vec_aligned and hoist_qs_scales specialization which hold unconditionally.
    mq_spec_shared_pt = False
    mq_spec_pool_aligned = bool(mq_spec_enabled and _query_pool_vec_aligned(query))
    mq_hoist_qs = bool(dsa_mq_hoist_qs_enabled())
    facts_payload = {
        "constructor": FrozenMapping(kwargs),
        "effective_sms": eff_sms,
        "max_rows": query.max_q_rows,
        "hierarchical": bool(query.candidate_topk_blocks),
        "multiquery_dense": mq_dense,
        "multiquery_hierarchical": mq_hier,
        "multiquery_dispatch": mq_dispatch,
        "multiquery_specialize": (
            mq_spec_shared_pt,
            mq_spec_pool_aligned,
            mq_hoist_qs,
        ),
        "compact_smem_v2": dsa_fused_indexer_compact_smem_enabled(),
        "use_pdl": use_pdl,
    }
    if (not query.candidate_topk_blocks) and mq_dense is not None:
        facts_payload["multiquery_merge_splits"] = int(mq_dispatch[3])
    facts = FrozenMapping(facts_payload)
    fused = reset = local = merge = sort = None
    with torch.cuda.device(ordinal), FakeTensorMode(), compile_only_launches():
        if query.candidate_topk_blocks:
            if mq_hier is not None:
                q_tile, _, _ = mq_hier
                eff_ctas, weighted_split, launch_ctas, p1_splits = mq_dispatch
                local, merge = _compile_multiquery_hierarchical(
                    query,
                    q_tile,
                    eff_ctas,
                    facts,
                    use_pdl=use_pdl,
                    weighted_split=weighted_split,
                    launch_ctas=launch_ctas,
                    p1_splits=p1_splits,
                    specialize_pool_vec_aligned=mq_spec_pool_aligned,
                    hoist_qs_scales=mq_hoist_qs,
                )
            else:
                local, merge = _compile_hierarchical(query, config, facts)
                sort = _compile("sort", (2048, True), ordinal)
        elif mq_dense is not None:
            q_tile, _ = mq_dense
            eff_ctas, weighted_split, launch_ctas, merge_splits = mq_dispatch
            local, merge = _compile_multiquery_dense(
                query,
                q_tile,
                eff_ctas,
                facts,
                use_pdl=use_pdl,
                weighted_split=weighted_split,
                launch_ctas=launch_ctas,
                merge_splits=merge_splits,
                specialize_shared_page_table=mq_spec_shared_pt,
                specialize_pool_vec_aligned=mq_spec_pool_aligned,
                hoist_qs_scales=mq_hoist_qs,
            )
        else:
            from .kernel import _to_kernel_tensor

            def empty(shape, dtype):
                return torch.empty(shape, dtype=dtype, device=caps.device)

            rows, heads = query.max_q_rows, query.num_q_heads
            width = query.max_candidates or query.max_page_table_width * query.page_size
            values = dict(
                q_mxfp4=empty((rows, heads, 64), torch.uint8),
                q_scales=empty((rows, heads, 4), torch.uint8),
                query_weights=empty((rows, heads), torch.bfloat16),
                index_k_cache=empty((1, query.page_size * 68), torch.uint8),
                page_table=empty((rows, query.max_page_table_width), torch.int32),
                cache_lengths=empty((rows,), torch.int32),
                active_width=empty((1,), torch.int32),
                output_indices=empty((rows, 512), torch.int32),
                output_scores=empty((rows, 512), torch.float32),
                candidate_indices=empty((rows, query.max_candidates), torch.int32)
                if query.max_candidates
                else None,
                candidate_lengths=empty((rows,), torch.int32)
                if query.max_candidates
                else None,
            )
            from .fused_indexer import DSAFusedIndexerKernel

            kernel = DSAFusedIndexerKernel(**kwargs)
            layout = workspace_layout(
                caps,
                query,
                config,
                detected,
                sms=eff_sms,
                multiquery_dense=mq_dense,
                multiquery_hierarchical=mq_hier,
                kernel=kernel,
            )
            storage = empty((layout.nbytes,), torch.uint8)
            runtime = layout.bind(
                scratch=storage,
                page_table=values["page_table"],
                cache_lengths=values["cache_lengths"],
                active_width=values["active_width"],
                candidate_indices=values["candidate_indices"],
                candidate_lengths=values["candidate_lengths"],
                candidate_output=None,
                candidate_output_lengths=None,
            )
            fused = b12x_compile(
                kernel,
                *_ordinary_arguments(
                    values, runtime.scratch, width, config.mxfp4.ordered_output
                ),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.indexer.fused_indexer", 17, (facts.to_dict(),)
                ),
            )
            if kernel.merge_in_kernel and not kernel.self_reset:
                reset = b12x_compile(
                    _FusedStateReset(
                        rows,
                        kernel.state_words_per_group,
                        _FUSED_COARSE1,
                        _FUSED_STATE_ARRIVAL,
                        contiguous=kernel.state_words_per_group != _COOP_STATE_WORDS,
                    ),
                    _to_kernel_tensor(
                        runtime.scratch["merge_state"], Int32, assumed_align=16
                    ),
                    Int32(rows),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "attention.indexer.mxfp4_state_reset",
                        7,
                        (rows, kernel.state_words_per_group),
                    ),
                )
            if not config.mxfp4.ordered_output:
                sort = _compile("sort", (512, False), ordinal)
        quantize = _compile("quantize", (False, 64, use_pdl), ordinal)
        quantize_rope = _compile("quantize_rope", (use_pdl,), ordinal)
        write = _compile("quantize", (True, query.page_size, use_pdl), ordinal)
    return FusedMXFP4Programs(
        fused,
        reset,
        local,
        merge,
        sort,
        quantize,
        write,
        facts,
        quantize_rope=quantize_rope,
    )


@dataclass(frozen=True)
class FusedMXFP4Binding:
    state: object
    runtime: FusedMXFP4Runtime
    rows: int
    args: tuple
    merge_args: tuple | None
    sort_tensors: tuple | None
    output_indices: torch.Tensor
    owners: tuple


class MXFP4PreparedState:
    """Retain compiled programs and bind live buffers before graph capture."""

    def __init__(self, caps, query, config, device, programs):
        self.caps, self.query, self.config = caps, query, config
        self.programs = programs
        expected_sms = effective_device_sms(query, device)
        eff_sms = int(programs.facts.get("effective_sms", expected_sms))
        if eff_sms != expected_sms:
            raise ValueError(
                f"compiled MXFP4 effective SM budget ({eff_sms}) does not match "
                f"query SM budget ({expected_sms})"
            )
        self.multiquery_dense = programs.facts["multiquery_dense"]
        self.multiquery_hierarchical = programs.facts["multiquery_hierarchical"]
        self.multiquery_dispatch = programs.facts.get("multiquery_dispatch")
        if not caps.candidate_topk_blocks and self.multiquery_dense is not None:
            from .mxfp4 import multiquery_merge_splits

            if self.multiquery_dispatch is not None:
                eff_ctas = int(self.multiquery_dispatch[0])
            elif hasattr(query, "max_page_table_width") and hasattr(query, "page_size"):
                self.multiquery_dispatch = _multiquery_dispatch_plan(
                    query,
                    device,
                    self.multiquery_dense[0],
                    self.multiquery_dense[1],
                    hierarchical=False,
                    sms=eff_sms,
                )
                eff_ctas = int(self.multiquery_dispatch[0])
            else:
                eff_ctas = int(self.multiquery_dense[1])
            expected_merge_splits = multiquery_merge_splits(
                query.max_q_rows, eff_ctas, eff_sms
            )
            if "multiquery_merge_splits" in programs.facts:
                compiled_merge_splits = int(programs.facts["multiquery_merge_splits"])
            elif self.multiquery_dispatch is not None:
                compiled_merge_splits = int(self.multiquery_dispatch[3])
            else:
                compiled_merge_splits = expected_merge_splits
            if compiled_merge_splits != expected_merge_splits:
                raise ValueError(
                    f"compiled MXFP4 MultiQuery merge_splits ({compiled_merge_splits}) "
                    f"does not match live merge_splits ({expected_merge_splits})"
                )
        else:
            compiled_merge_splits = 1
        self.multiquery_merge_splits = compiled_merge_splits
        if self.multiquery_dispatch is None:
            if caps.candidate_topk_blocks and self.multiquery_hierarchical is not None:
                self.multiquery_dispatch = _multiquery_dispatch_plan(
                    query,
                    device,
                    self.multiquery_hierarchical[0],
                    self.multiquery_hierarchical[1],
                    hierarchical=True,
                    sms=eff_sms,
                )
        compiled_kwargs = programs.facts.get("constructor")
        compiled_kernel = None
        if not caps.candidate_topk_blocks and self.multiquery_dense is None:
            from .fused_indexer import DSAFusedIndexerKernel

            compiled_kernel = (
                DSAFusedIndexerKernel(**dict(compiled_kwargs))
                if compiled_kwargs is not None
                else _kernel(query, config, device, sms=eff_sms)
            )
        self.layout = workspace_layout(
            caps,
            query,
            config,
            device,
            sms=eff_sms,
            multiquery_dense=self.multiquery_dense,
            multiquery_hierarchical=self.multiquery_hierarchical,
            multiquery_merge_splits=compiled_merge_splits,
            kernel=compiled_kernel,
        )
        with torch.cuda.device(caps.device):
            load_programs(programs)
            if not caps.candidate_topk_blocks and self.multiquery_dense is None:
                from .fused_indexer import _check_mxfp4_cooperative_residency

                launcher = programs.fused
                if isinstance(launcher, DeferredCuTeKernel):
                    launcher = launcher._load()
                _check_mxfp4_cooperative_residency(
                    compiled_kernel,
                    launcher,
                    num_rows=caps.max_q_rows,
                    num_sms=eff_sms,
                )

    @property
    def inner(self):
        return self.layout

    @property
    def __b12x_dependencies__(self):
        return self.programs.__b12x_dependencies__

    @property
    def __b12x_programs__(self):
        return self.programs.__b12x_programs__

    @property
    def merge_state_numel(self) -> int:
        return self.layout.merge_state_numel()

    def bind(
        self,
        *,
        scratch,
        q_mxfp4,
        q_scales,
        query_weights,
        index_k_cache,
        page_table,
        cache_lengths,
        active_width,
        output_indices,
        output_scores=None,
        candidate_indices=None,
        candidate_lengths=None,
        candidate_output=None,
        candidate_output_lengths=None,
        score_width=None,
        request_ids=None,
        query_start_loc=None,
        persistent_merge_state: torch.Tensor | None = None,
        **_ignored,
    ):
        from .mxfp4 import bind_mxfp4

        compiled_self_reset = bool(self.programs.facts["constructor"]["self_reset"])
        uses_coop_merge_state = self.merge_state_numel > 0
        if (
            compiled_self_reset
            and uses_coop_merge_state
            and persistent_merge_state is None
        ):
            raise ValueError(
                "MXFP4 plan was prepared with persistent_merge_state; "
                "pass a pre-zeroed persistent_merge_state tensor to bind() "
                "to avoid ScratchArena UB"
            )
        if persistent_merge_state is not None and not uses_coop_merge_state:
            raise ValueError(
                "persistent_merge_state is not used by this MXFP4 plan "
                "(merge_state_numel == 0)"
            )
        if persistent_merge_state is not None and not compiled_self_reset:
            raise ValueError(
                "persistent_merge_state requires a plan prepared with "
                "Caps(..., persistent_merge_state=True) or persistent_merge_state "
                "in invocation metadata"
            )
        rows = q_mxfp4.shape[0]
        if query_weights.ndim == 3 and query_weights.shape[-1] == 1:
            query_weights = query_weights.view(rows, self.caps.num_q_heads)
        values = dict(
            q_mxfp4=q_mxfp4,
            q_scales=q_scales,
            query_weights=query_weights,
            index_k_cache=index_k_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=active_width,
            output_indices=output_indices,
            output_scores=output_scores,
            candidate_indices=candidate_indices,
            candidate_lengths=candidate_lengths,
            candidate_output=candidate_output,
            candidate_output_lengths=candidate_output_lengths,
            request_ids=request_ids,
            query_start_loc=query_start_loc,
        )
        runtime = bind_mxfp4(
            self,
            scratch=scratch,
            score_width=score_width,
            persistent_merge_state=persistent_merge_state,
            self_reset=compiled_self_reset,
            **values,
        )
        if output_scores is None:
            values["output_scores"] = runtime.scratch["selected_values"][:rows]
        fused = self.config.mxfp4
        if (
            self.multiquery_dense is None
            and fused.mxfp4_aligned_q
            and (q_mxfp4.data_ptr() % 4 or q_scales.data_ptr() % 4)
        ):
            raise ValueError(
                "aligned MXFP4 query loads require four-byte-aligned query and scales"
            )
        if fused.vector_output_pairs and (
            output_indices.data_ptr() % 8 or values["output_scores"].data_ptr() % 8
        ):
            raise ValueError(
                "paired MXFP4 output stores require eight-byte-aligned caller outputs"
            )
        merge_args = sort_tensors = None
        if self.caps.candidate_topk_blocks:
            if self.multiquery_hierarchical is not None:
                mq_spec = self.programs.facts.get("multiquery_specialize")
                if mq_spec is not None:
                    _, spec_pool_aligned, _ = mq_spec
                    if spec_pool_aligned and not hasattr(index_k_cache, "fake_mode"):
                        if (
                            index_k_cache.data_ptr() % 16 != 0
                            or index_k_cache.stride(0) % 16 != 0
                        ):
                            raise ValueError(
                                "pool_vec_aligned-specialized MultiQuery Hierarchical MXFP4 "
                                "plan requires 16-byte aligned index_k_cache base pointer and page stride"
                            )
                eff_ctas = (
                    self.multiquery_dispatch[0]
                    if self.multiquery_dispatch is not None
                    else self.multiquery_hierarchical[1]
                )
                args, merge_args = _multiquery_hierarchical_arguments(
                    values, runtime.scratch, runtime.score_width, eff_ctas
                )
            else:
                if request_ids is not None or query_start_loc is not None:
                    raise ValueError(
                        "explicit request mapping requires the multi-query MXFP4 path"
                    )
                args, merge_args = _hierarchical_arguments(
                    values, runtime.scratch, runtime.score_width, fused.ctas_per_row
                )
                sort_tensors = (
                    runtime.scratch["block_indices"],
                    runtime.scratch["block_values"],
                    candidate_output,
                    runtime.scratch["block_values"],
                    cache_lengths,
                    active_width,
                    candidate_output_lengths,
                )
        elif self.multiquery_dense is not None:
            mq_spec = self.programs.facts.get("multiquery_specialize")
            if mq_spec is not None:
                spec_shared_pt, spec_pool_aligned, _ = mq_spec
                if spec_shared_pt and (
                    request_ids is not None
                    or (page_table.shape[0] != 1 and page_table.stride(0) != 0)
                ):
                    raise ValueError(
                        "shared_page_table-specialized MultiQuery MXFP4 plan requires "
                        "a single-row/broadcast page_table without request_ids"
                    )
                if spec_pool_aligned and not hasattr(index_k_cache, "fake_mode"):
                    if (
                        index_k_cache.data_ptr() % 16 != 0
                        or index_k_cache.stride(0) % 16 != 0
                    ):
                        raise ValueError(
                            "pool_vec_aligned-specialized MultiQuery MXFP4 plan requires "
                            "16-byte aligned index_k_cache base pointer and page stride"
                        )
            eff_ctas = (
                self.multiquery_dispatch[0]
                if self.multiquery_dispatch is not None
                else self.multiquery_dense[1]
            )
            args, merge_args = _multiquery_dense_arguments(
                values, runtime.scratch, runtime.score_width, eff_ctas
            )
        else:
            if request_ids is not None or query_start_loc is not None:
                raise ValueError(
                    "explicit request mapping requires the multi-query MXFP4 path"
                )
            ctor_facts = self.programs.facts.get("constructor")
            if (
                ctor_facts is not None
                and ctor_facts.get("mxfp4_pool_vec_aligned")
                and not hasattr(index_k_cache, "fake_mode")
            ):
                if (
                    index_k_cache.data_ptr() % 16 != 0
                    or index_k_cache.stride(0) % 16 != 0
                ):
                    raise ValueError(
                        "pool_vec_aligned-specialized DSAFusedIndexer plan requires "
                        "16-byte aligned index_k_cache base pointer and page stride"
                    )
            args = _ordinary_arguments(
                values, runtime.scratch, runtime.score_width, fused.ordered_output
            )
            if not fused.ordered_output:
                sort_tensors = (
                    runtime.scratch["raw_indices"],
                    runtime.scratch["raw_values"],
                    output_indices,
                    values["output_scores"],
                    cache_lengths,
                    active_width,
                    cache_lengths,
                )
        owners = (*values.values(), *runtime.scratch.values())
        return FusedMXFP4Binding(
            self, runtime, rows, args, merge_args, sort_tensors, output_indices, owners
        )

    def run(self, binding):
        from .mxfp4 import _launch

        if binding.state is not self:
            raise ValueError("MXFP4 binding belongs to a different prepared state")
        with torch.cuda.device(self.caps.device):
            rows = binding.rows
            stream = current_cuda_stream()
            if self.caps.candidate_topk_blocks:
                run_compiled(self.programs.local, (*binding.args, stream))
                if self.programs.merge is not None:
                    run_compiled(self.programs.merge, (*binding.merge_args, stream))
                if self.programs.sort is not None:
                    _launch(
                        "sort",
                        (2048, True),
                        binding.sort_tensors,
                        (rows,),
                        launcher=self.programs.sort,
                    )
            elif self.multiquery_dense is not None:
                run_compiled(self.programs.local, (*binding.args, stream))
                if self.programs.merge is not None:
                    run_compiled(self.programs.merge, (*binding.merge_args, stream))
            else:
                if self.programs.reset is not None:
                    run_compiled(
                        self.programs.reset, (binding.args[12], Int32(rows), stream)
                    )
                run_compiled(
                    self.programs.fused, (*binding.args[:13], stream, binding.args[14])
                )
                if self.programs.sort is not None:
                    _launch(
                        "sort",
                        (512, False),
                        binding.sort_tensors,
                        (rows,),
                        launcher=self.programs.sort,
                    )
        return binding.output_indices

    def quantize_query(self, query, **kwargs):
        from .mxfp4 import _quantize_q_mxfp4

        launcher = (
            self.programs.quantize_rope
            if kwargs.get("angles") is not None
            else self.programs.quantize
        )
        return _quantize_q_mxfp4(query, **kwargs, launcher=launcher)

    def write_index_keys(self, keys, **kwargs):
        from .mxfp4 import _quantize_write_index_k_mxfp4

        return _quantize_write_index_k_mxfp4(
            keys, **kwargs, page_size=self.caps.page_size, launcher=self.programs.write
        )
