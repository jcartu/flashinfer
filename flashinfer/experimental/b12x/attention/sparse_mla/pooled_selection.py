"""Pooled-index selection transforms for paged sparse MLA."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._tuning import SparseMlaConfig, SparseMlaQuery, TUNING


@triton.jit(
    do_not_specialize=(
        "pool_stride",
        "block_table_stride",
        "output_stride",
        "num_requests",
        "max_num_blocks",
        "num_cache_blocks",
    )
)
def _expand_pooled_topk_to_physical_slots_kernel(
    pool_indices,
    last_token_positions,
    request_ids,
    block_table,
    output,
    active_counts,
    pool_stride,
    block_table_stride,
    output_stride,
    num_requests,
    max_num_blocks,
    num_cache_blocks,
    HISTORY_TOKENS: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_STRIDE_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pool_stride64 = pool_stride.to(tl.int64)
    block_table_stride64 = block_table_stride.to(tl.int64)
    output_stride64 = output_stride.to(tl.int64)
    num_requests64 = num_requests.to(tl.int64)
    max_num_blocks64 = max_num_blocks.to(tl.int64)
    num_cache_blocks64 = num_cache_blocks.to(tl.int64)
    tile = tl.program_id(1)
    column = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = column < OUTPUT_WIDTH

    sequence_length = tl.maximum(
        tl.load(last_token_positions + row).to(tl.int64) + 1, 0
    )
    complete_pools = sequence_length // POOL_SIZE
    selected_pools = tl.minimum(complete_pools, HISTORY_TOKENS // POOL_SIZE)
    selected_history_tokens = selected_pools * POOL_SIZE
    tail_start = complete_pools * POOL_SIZE
    history = column < selected_history_tokens
    pool_column = column // POOL_SIZE
    pool_offset = column % POOL_SIZE
    pool_id = tl.load(
        pool_indices + row * pool_stride64 + pool_column.to(tl.int64),
        mask=mask & history,
        other=-1,
    ).to(tl.int64)
    history_value = tl.where(pool_id >= 0, pool_id * POOL_SIZE + pool_offset, -1)
    tail_offset = column - selected_history_tokens
    tail_count = sequence_length - tail_start
    in_tail = (tail_offset >= 0) & (tail_offset < tail_count)
    logical_token = tl.where(
        history,
        history_value,
        tl.where(in_tail, tail_start + tail_offset, -1),
    )

    request = tl.load(request_ids + row).to(tl.int64)
    request_valid = (request >= 0) & (request < num_requests64)
    block_id = logical_token // BLOCK_SIZE
    in_block = logical_token - block_id * BLOCK_SIZE
    valid = request_valid & (logical_token >= 0) & (block_id < max_num_blocks64)
    page = tl.load(
        block_table + request * block_table_stride64 + block_id,
        # Keep the lane mask boolean when the interpreter broadcasts request_valid.
        mask=tl.where(valid, mask, False),
        other=-1,
    ).to(tl.int64)
    valid &= (page >= 0) & (page < num_cache_blocks64)
    physical_token = tl.where(
        valid,
        page * BLOCK_STRIDE_ROWS + in_block,
        -1,
    ).to(tl.int32)
    tl.store(
        output + row * output_stride64 + column.to(tl.int64), physical_token, mask=mask
    )

    active_count = tl.where(request_valid, selected_history_tokens + tail_count, 0).to(
        tl.int32
    )
    tl.store(active_counts + row, active_count, mask=tile == 0)


def _byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0 or tensor.is_meta or hasattr(tensor, "fake_mode"):
        return None
    ptr = tensor.data_ptr()
    if tensor.is_contiguous():
        return ptr, ptr + tensor.nbytes
    # Only the block table can have a non-dense row stride.
    elem = tensor.element_size()
    delta = (tensor.shape[0] - 1) * tensor.stride(0) * elem
    return ptr + min(0, delta), ptr + max(0, delta) + tensor.shape[1] * elem


def _overlaps(write_span, read_span, tensor: torch.Tensor) -> bool:
    if write_span is None or read_span is None:
        return False
    start, end = write_span
    low, high = read_span
    if start >= high or end <= low:
        return False
    if tensor.is_contiguous() or tensor.stride(0) == 0:
        return True
    # A contiguous write can fit entirely in the padding between table rows.
    step = abs(tensor.stride(0)) * tensor.element_size()
    offset = (start - low) % step
    return (
        offset < tensor.shape[1] * tensor.element_size() or offset + end - start > step
    )


def _validate_pooled_selection_args(
    pool_indices: torch.Tensor,
    last_token_positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    active_counts: torch.Tensor,
    *,
    pool_size: int,
    block_size: int,
    block_stride_rows: int,
    num_cache_blocks: int,
    check_storage: bool = True,
) -> tuple[int, int, int]:
    tensors = (
        pool_indices,
        request_ids,
        block_table,
        output,
        active_counts,
    )
    if any(tensor.dtype != torch.int32 for tensor in tensors):
        raise TypeError("pooled sparse-selection metadata must use int32 tensors")
    if last_token_positions.dtype != torch.int64:
        raise TypeError("last_token_positions must use int64")
    if pool_indices.ndim != 2 or int(pool_indices.shape[1]) < 1:
        raise ValueError("pool_indices must be a non-empty rank-two tensor")
    rows, pool_topk = map(int, pool_indices.shape)
    if rows >= 2**31:
        raise ValueError("pooled selection rows must fit in an int32 launch grid")
    if last_token_positions.shape != (rows,) or request_ids.shape != (rows,):
        raise ValueError("pooled selection metadata must have one entry per row")
    if block_table.ndim != 2 or min(map(int, block_table.shape)) < 1:
        raise ValueError("block_table must be a non-empty rank-two tensor")
    if any(
        type(value) is not int
        for value in (pool_size, block_size, block_stride_rows, num_cache_blocks)
    ):
        raise ValueError("pooled selection geometry must use integers")
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    output_width = pool_topk * pool_size + pool_size - 1
    if output.shape != (rows, output_width) or active_counts.shape != (rows,):
        raise ValueError(
            "pooled physical-selection outputs must have shapes "
            f"({rows}, {output_width}) and ({rows},)"
        )
    if block_size < 1 or block_stride_rows < block_size:
        raise ValueError("physical cache block geometry is invalid")
    max_physical_slot = (num_cache_blocks - 1) * block_stride_rows + block_size - 1
    if num_cache_blocks < 1 or max_physical_slot > torch.iinfo(torch.int32).max:
        raise ValueError("physical cache slots exceed the int32 index range")
    all_tensors = (*tensors, last_token_positions)
    if any(tensor.device != pool_indices.device for tensor in all_tensors):
        raise ValueError("pooled sparse-selection tensors must share one device")
    if not pool_indices.is_contiguous() or not output.is_contiguous():
        raise ValueError("pool_indices and output must be contiguous")
    if (
        not last_token_positions.is_contiguous()
        or not request_ids.is_contiguous()
        or not active_counts.is_contiguous()
    ):
        raise ValueError(
            "last_token_positions, request_ids and active_counts must be contiguous"
        )
    if int(block_table.shape[1]) > 1 and int(block_table.stride(1)) != 1:
        raise ValueError("block_table must have unit inner stride")
    if check_storage:
        output_span = _byte_span(output)
        counts_span = _byte_span(active_counts)
        if _overlaps(output_span, counts_span, active_counts):
            raise ValueError("output and active_counts must not overlap")
        for name, tensor in (
            ("pool_indices", pool_indices),
            ("last_token_positions", last_token_positions),
            ("request_ids", request_ids),
            ("block_table", block_table),
        ):
            span = _byte_span(tensor)
            if _overlaps(output_span, span, tensor) or _overlaps(
                counts_span, span, tensor
            ):
                raise ValueError(f"pooled selection outputs must not overlap {name}")
    if not pool_indices.is_meta and not pool_indices.is_cuda:
        raise ValueError("pooled selection requires CUDA tensors")
    return rows, pool_topk, output_width


def expand_pooled_topk_to_physical_slots(
    pool_indices: torch.Tensor,
    last_token_positions: torch.Tensor,
    request_ids: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    active_counts: torch.Tensor,
    *,
    pool_size: int,
    block_size: int,
    block_stride_rows: int,
    num_cache_blocks: int,
    plan: Plan | None = None,
) -> None:
    """Expand selected pools and the live tail into physical cache slots.

    The caller supplies request-relative pool IDs, contiguous metadata
    (``pool_indices``, ``last_token_positions``, ``request_ids``), a
    unit-inner-stride ``block_table``, and disjoint contiguous outputs
    (``output``, ``active_counts``). Selected pools and the live tail occupy one
    contiguous prefix of the output. The output width must cover every selected
    pool plus at most ``pool_size - 1`` unpooled tail tokens. Negative positions
    and out-of-range request IDs produce all -1 slots and a zero active count.
    Physical-slot arithmetic uses 64 bits and the result is an int32 index.
    """
    rows, pool_topk, output_width = _validate_pooled_selection_args(
        pool_indices,
        last_token_positions,
        request_ids,
        block_table,
        output,
        active_counts,
        pool_size=pool_size,
        block_size=block_size,
        block_stride_rows=block_stride_rows,
        num_cache_blocks=num_cache_blocks,
        # Prepared calls validate real addresses inside _PooledSelectionState.run.
        check_storage=plan is None,
    )
    if plan is not None:
        from ._ops import pooled_selection

        pooled_selection(
            pool_indices,
            last_token_positions,
            request_ids,
            block_table,
            output,
            active_counts,
            pool_size,
            block_size,
            block_stride_rows,
            num_cache_blocks,
            plan.handle,
        )
    elif rows:
        if pool_indices.is_meta or hasattr(pool_indices, "fake_mode"):
            raise ValueError("eager pooled selection requires concrete CUDA tensors")
        block_cols = 128
        _expand_pooled_topk_to_physical_slots_kernel[
            (rows, triton.cdiv(output_width, block_cols))
        ](
            pool_indices,
            last_token_positions,
            request_ids,
            block_table,
            output,
            active_counts,
            int(pool_indices.stride(0)),
            int(block_table.stride(0)),
            int(output.stride(0)),
            int(block_table.shape[0]),
            int(block_table.shape[1]),
            num_cache_blocks,
            HISTORY_TOKENS=pool_topk * pool_size,
            OUTPUT_WIDTH=output_width,
            POOL_SIZE=pool_size,
            BLOCK_SIZE=block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            BLOCK_COLS=block_cols,
            num_warps=4,
        )


@dataclass(frozen=True)
class _CompilePointer:
    dtype: torch.dtype

    def data_ptr(self):
        return 8 if self.dtype == torch.int64 else 4


@program_cache(scope="preparation")
def compile_pooled_selection(query_payload, ordinal):
    """Compile pooled selection from planned metadata, without cache contents."""
    query = SparseMlaQuery(**dict(query_payload))
    i32, i64 = _CompilePointer(torch.int32), _CompilePointer(torch.int64)
    with torch.cuda.device(ordinal):
        return _expand_pooled_topk_to_physical_slots_kernel.warmup(
            i32,
            i64,
            i32,
            i32,
            i32,
            i32,
            query.pool_topk,
            query.max_page_table_width,
            query.max_width,
            max(2, query.max_q_rows),
            query.max_page_table_width,
            query.num_cache_blocks,
            HISTORY_TOKENS=query.pool_topk * query.pool_size,
            OUTPUT_WIDTH=query.max_width,
            POOL_SIZE=query.pool_size,
            BLOCK_SIZE=query.page_size,
            BLOCK_STRIDE_ROWS=query.physical_block_size,
            BLOCK_COLS=128,
            num_warps=4,
            grid=(1, 1, 1),
        )


@dataclass(frozen=True)
class _PooledSelectionState:
    query: SparseMlaQuery
    program: object

    def run(
        self,
        pool_indices,
        positions,
        request_ids,
        block_table,
        output,
        active_counts,
        *,
        pool_size,
        block_size,
        block_stride_rows,
        num_cache_blocks,
    ):
        rows, pool_topk, _ = _validate_pooled_selection_args(
            pool_indices,
            positions,
            request_ids,
            block_table,
            output,
            active_counts,
            pool_size=pool_size,
            block_size=block_size,
            block_stride_rows=block_stride_rows,
            num_cache_blocks=num_cache_blocks,
        )
        q = self.query
        if (pool_size, pool_topk, block_size, block_stride_rows) != (
            q.pool_size,
            q.pool_topk,
            q.page_size,
            q.physical_block_size,
        ):
            raise ValueError("pooled selection geometry differs from preparation")
        if (
            rows > q.max_q_rows
            or block_table.shape[1] > q.max_page_table_width
            or not 0 < num_cache_blocks <= q.num_cache_blocks
        ):
            raise ValueError("pooled selection exceeds prepared capacity")
        if rows:
            self.program[(rows, triton.cdiv(q.max_width, 128), 1)](
                pool_indices,
                positions,
                request_ids,
                block_table,
                output,
                active_counts,
                int(pool_indices.stride(0)),
                int(block_table.stride(0)),
                int(output.stride(0)),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                num_cache_blocks,
                q.pool_topk * q.pool_size,
                q.max_width,
                q.pool_size,
                q.page_size,
                q.physical_block_size,
                128,
            )


def plan_pooled_selection(
    *,
    device,
    max_rows: int,
    page_size: int,
    max_page_table_width: int,
    num_cache_blocks: int,
    pool_size: int = 4,
    pool_topk: int = 512,
    block_stride_rows: int | None = None,
    override: SparseMlaConfig | None = None,
) -> Plan:
    """Declare the pool-to-physical-slot transform before graph capture.

    The plan owns the compiled program but no scratch or cache storage. Prepare
    its request, then pass the plan to ``expand_pooled_topk_to_physical_slots``.
    Live row counts do not specialize the compiled program.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("pooled selection requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if any(
        type(value) is not int or value <= 0
        for value in (
            max_rows,
            page_size,
            max_page_table_width,
            num_cache_blocks,
            pool_size,
            pool_topk,
        )
    ):
        raise ValueError("pooled-selection capacities must be positive integers")
    stride = page_size if block_stride_rows is None else block_stride_rows
    if type(stride) is not int or stride < page_size:
        raise ValueError("physical cache block geometry is invalid")
    max_slot = (num_cache_blocks - 1) * stride + page_size - 1
    if max_slot > torch.iinfo(torch.int32).max:
        raise ValueError("physical cache slots exceed the int32 index range")
    query = SparseMlaQuery(
        mode="selection",
        dtype="int32",
        kv_dtype="int32",
        num_q_heads=0,
        qk_head_dim=0,
        v_head_dim=0,
        max_q_rows=max_rows,
        max_width=pool_topk * pool_size + pool_size - 1,
        page_size=page_size,
        model_type=2,
        head_major_output=False,
        scale_format=0,
        cache_record_bytes=0,
        fp8_rope=False,
        latent_scale_per_token=False,
        has_attention_sink=False,
        cache_layout="paged",
        operation="pooled_selection",
        slot_dtype="int32",
        prefill_mg_enabled=False,
        max_page_table_width=max_page_table_width,
        physical_block_size=stride,
        num_cache_blocks=num_cache_blocks,
        pool_size=pool_size,
        pool_topk=pool_topk,
    )
    payload = query.to_dict()
    payload.pop("autotune_effort", None)

    def _materialize(_selection, detected) -> _PooledSelectionState:
        program = compile_pooled_selection(payload, detected.ordinal)
        load_programs(program)
        return _PooledSelectionState(query, program)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.attention.sparse_mla.pooled_selection:compile_pooled_selection",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=_materialize,
        _device=device,
    )


__all__ = ["expand_pooled_topk_to_physical_slots", "plan_pooled_selection"]
