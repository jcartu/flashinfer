"""Metadata stages for draft-round selection reuse inside the QSA operation."""

from __future__ import annotations

import torch
from b12x._lib.compile_plan import launch_triton as _launch_triton
import triton
import triton.language as tl


@torch.library.custom_op("b12x::qsa_validate_draft_buffers", mutates_args=("mutable",))
def validate_buffers(mutable: list[torch.Tensor], inputs: list[torch.Tensor]) -> None:
    """Check addresses before writes, outside Dynamo's symbolic tracing.

    The mutation annotation orders validation before consumers of these buffers.
    The check launches no GPU work and does not change buffer contents.
    """
    from ._contract import _require_mutation_alias_contract

    _require_mutation_alias_contract(
        mutable=tuple((f"draft buffer {i}", t) for i, t in enumerate(mutable)),
        read_only=tuple((f"draft input {i}", t) for i, t in enumerate(inputs)),
    )


@validate_buffers.register_fake
def _validate_fake(mutable: list[torch.Tensor], inputs: list[torch.Tensor]) -> None:
    return None


@triton.jit(do_not_specialize=["rows", "enabled"])
def _record_kernel(
    positions,
    saved_positions,
    saved_rows,
    selection,
    saved_selection,
    rows,
    enabled,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    active = (row < rows) & (enabled != 0)
    tl.store(saved_positions + row, tl.load(positions + row, active, other=-1), active)
    offset = row * tl.full((), WIDTH, tl.int64) + column
    value = tl.load(selection + offset, active & (column < WIDTH), other=-1)
    tl.store(saved_selection + offset, value, active & (column < WIDTH))
    if tl.program_id(0) == 0:
        tl.store(saved_rows, rows, enabled != 0)


@torch.library.custom_op("b12x::qsa_reset_draft_anchors", mutates_args=("storage",))
def reset_anchors(storage: torch.Tensor, count_offset: int) -> None:
    from ._contract import _scratch_view

    _scratch_view(
        storage, offset_bytes=count_offset, shape=(1,), dtype=torch.int32
    ).zero_()


@reset_anchors.register_fake
def _reset_fake(storage: torch.Tensor, count_offset: int) -> None:
    return None


@torch.library.custom_op(
    "b12x::qsa_record_draft_anchors",
    mutates_args=("storage",),
)
def record_anchors(
    positions: torch.Tensor,
    selection: torch.Tensor,
    storage: torch.Tensor,
    source_capacity: int,
    width: int,
    enabled: bool,
) -> None:
    from ._contract import DraftSelectionPlan

    state = DraftSelectionPlan(storage.device, source_capacity, width).bind(
        storage=storage
    )
    rows = int(positions.shape[0])
    _launch_triton(
        _record_kernel,
        (rows,),
        positions,
        state.logical_positions,
        state.num_source_rows,
        selection,
        state.selected_positions,
        rows,
        int(enabled),
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
    )


@record_anchors.register_fake
def _record_fake(
    positions: torch.Tensor,
    selection: torch.Tensor,
    storage: torch.Tensor,
    source_capacity: int,
    width: int,
    enabled: bool,
) -> None:
    return None


@triton.jit(do_not_specialize=["rows", "source_capacity", "max_requests"])
def _prepare_kernel(
    source_positions,
    source_selection,
    source_rows,
    num_source_rows,
    request_ids,
    query_positions,
    selected,
    rows,
    source_capacity,
    max_requests,
    WIDTH: tl.constexpr,
    TAIL: tl.constexpr,
    DCP_SIZE: tl.constexpr,
    DCP_RANK: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    request = tl.load(request_ids + row, row < rows, other=-1).to(tl.int64)
    mapped = (request >= 0) & (request < max_requests)
    source = tl.load(source_rows + request, mapped, other=-1).to(tl.int64)
    source_valid = (
        mapped
        & (source >= 0)
        & (source < source_capacity)
        & (source < tl.load(num_source_rows))
    )
    anchor = tl.load(source_positions + source, source_valid, other=-1)
    position = tl.load(query_positions + row, row < rows, other=-1)
    start = anchor + 1
    valid = (
        source_valid & (anchor >= 0) & (position >= start) & (position < start + TAIL)
    )
    original = tl.load(
        source_selection + source * tl.full((), WIDTH, tl.int64) + column,
        valid & (column < WIDTH),
        other=-1,
    )
    tail = start + column - WIDTH
    if DCP_SIZE == 1:
        value = tl.where(
            column < WIDTH,
            original,
            tl.where(valid & (tail <= position), tail, -1),
        )
    else:
        stripe = tail // CP_INTERLEAVE
        owner = stripe % DCP_SIZE
        local_tail = (stripe // DCP_SIZE) * CP_INTERLEAVE + tail % CP_INTERLEAVE
        value = tl.where(
            column < WIDTH,
            original,
            tl.where(
                valid & (tail <= position) & (owner == DCP_RANK),
                local_tail,
                -1,
            ),
        )
    tl.store(
        selected + row * tl.full((), WIDTH + TAIL, tl.int64) + column,
        value,
        column < WIDTH + TAIL,
    )


@torch.library.custom_op("b12x::qsa_prepare_draft_selection", mutates_args=("scratch",))
def prepare_selection(
    storage: torch.Tensor,
    source_capacity: int,
    width: int,
    source_rows: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    scratch: torch.Tensor,
    selected_offset: int,
    max_requests: int,
    tail: int,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    cp_kv_cache_interleave_size: int = 1,
) -> None:
    from ._contract import DraftSelectionPlan, _scratch_view

    state = DraftSelectionPlan(storage.device, source_capacity, width).bind(
        storage=storage
    )
    selected = _scratch_view(
        scratch,
        offset_bytes=selected_offset,
        shape=(max_requests, width + tail),
        dtype=torch.int32,
    )
    rows = int(query_positions.shape[0])
    _launch_triton(
        _prepare_kernel,
        (rows,),
        state.logical_positions,
        state.selected_positions,
        source_rows,
        state.num_source_rows,
        request_ids,
        query_positions,
        selected,
        rows,
        source_capacity,
        max_requests,
        WIDTH=width,
        TAIL=tail,
        DCP_SIZE=dcp_size,
        DCP_RANK=dcp_rank,
        CP_INTERLEAVE=cp_kv_cache_interleave_size,
        BLOCK=triton.next_power_of_2(width + tail),
        num_warps=4,
    )


@prepare_selection.register_fake
def _prepare_fake(
    storage: torch.Tensor,
    source_capacity: int,
    width: int,
    source_rows: torch.Tensor,
    request_ids: torch.Tensor,
    query_positions: torch.Tensor,
    scratch: torch.Tensor,
    selected_offset: int,
    max_requests: int,
    tail: int,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    cp_kv_cache_interleave_size: int = 1,
) -> None:
    return None


def build_anchor_union_selection(
    anchor_selection: torch.Tensor,
    anchor_positions: torch.Tensor,
    query_positions: torch.Tensor,
    group_row_starts: torch.Tensor,
    group_row_counts: torch.Tensor,
    *,
    tail_width: int,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    cp_kv_cache_interleave_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a shared-KV union selection and per-query causal mask for verify groups.

    Pure vectorized device tensor ops (zero D2H syncs, CUDA-graph capture safe).
    For each request group ``g`` with anchor position ``anchor`` and up to
    ``W`` verify queries at positions ``[anchor .. anchor + tail_width]``,
    all queries in the group share the exact same union KV index row
    ``[anchor_selection[g, :K], anchor + 1 .. anchor + tail_width]`` while a
    boolean ``causal_mask[row, K + tail_width]`` masks future draft tokens
    ``pos > query_positions[row]`` and invalid ``-1`` slots.

    Groups must cover disjoint row ranges (as produced by
    ``build_request_query_groups``); a row claimed by several groups maps to
    one of them. For rows with ``query_positions`` in
    ``[anchor + 1 .. anchor + tail_width]``, ``where(causal_mask, union, -1)``
    equals the per-row selection of ``_prepare_kernel``, including its DCP
    stripe ownership and local-position mapping.
    """
    if anchor_selection.ndim != 2:
        raise ValueError("anchor_selection must be 2D [num_groups, width]")
    tail = int(tail_width)
    if tail < 0:
        raise ValueError(f"tail_width must be non-negative, got {tail_width}")
    dcp_sz = int(dcp_size)
    dcp_rk = int(dcp_rank)
    interleave = int(cp_kv_cache_interleave_size)
    if dcp_sz < 1 or not (0 <= dcp_rk < dcp_sz):
        raise ValueError("invalid DCP rank/size")
    if interleave < 1:
        raise ValueError("cp_kv_cache_interleave_size must be positive")
    num_groups, width = map(int, anchor_selection.shape)
    if query_positions.ndim != 1:
        raise ValueError("query_positions must be 1D [rows]")
    if (
        anchor_positions.shape != (num_groups,)
        or group_row_starts.shape != (num_groups,)
        or group_row_counts.shape != (num_groups,)
    ):
        raise ValueError(
            "anchor_positions, group_row_starts, and group_row_counts must have shape [num_groups]"
        )
    dev = anchor_selection.device
    for name, tensor in (
        ("anchor_positions", anchor_positions),
        ("query_positions", query_positions),
        ("group_row_starts", group_row_starts),
        ("group_row_counts", group_row_counts),
    ):
        if tensor.device != dev:
            raise ValueError(f"{name} must be on device {dev}, got {tensor.device}")
    rows = int(query_positions.shape[0])
    union_width = width + tail
    union_indices = torch.full(
        (num_groups, union_width), -1, dtype=torch.int32, device=dev
    )
    causal_mask = torch.zeros((rows, union_width), dtype=torch.bool, device=dev)
    if num_groups == 0 or rows == 0:
        return union_indices, causal_mask

    anchor_i32 = anchor_selection.to(dtype=torch.int32)
    anchor_pos = anchor_positions.to(dtype=torch.int32)
    starts = group_row_starts.to(dtype=torch.int32)
    counts = group_row_counts.to(dtype=torch.int32)
    q_pos = query_positions.to(dtype=torch.int32)
    active_g = anchor_pos >= 0

    if dev.type == "cpu":
        active_starts = starts[active_g]
        active_counts = counts[active_g]
        if (
            (active_starts < 0).any()
            or (active_counts < 0).any()
            or ((active_starts + active_counts) > rows).any()
        ):
            raise ValueError(f"group slice out of bounds for {rows} rows")

    union_indices[:, :width] = torch.where(active_g[:, None], anchor_i32, -1)

    if tail > 0:
        t = torch.arange(tail, dtype=torch.int32, device=dev)
        logical = anchor_pos[:, None] + 1 + t[None, :]
        if dcp_sz == 1:
            tail_indices = torch.where(active_g[:, None], logical, -1)
            tail_logical = tail_indices
        else:
            stripe = torch.div(logical, interleave, rounding_mode="floor")
            owner = stripe.remainder(dcp_sz)
            owned = active_g[:, None] & (owner == dcp_rk)
            local_pos = torch.div(
                stripe, dcp_sz, rounding_mode="floor"
            ) * interleave + logical.remainder(interleave)
            tail_indices = torch.where(owned, local_pos, -1)
            tail_logical = torch.where(owned, logical, -1)
        union_indices[:, width:] = tail_indices
    else:
        tail_logical = torch.empty((num_groups, 0), dtype=torch.int32, device=dev)

    # Map each query row to its owning group purely on device in O((R + G) log G).
    valid_group = active_g & (counts > 0) & (starts >= 0) & (starts < rows)
    eff_starts = torch.where(valid_group, starts, rows)
    order = torch.argsort(eff_starts, stable=True)
    sorted_starts = eff_starts[order]
    sorted_ends = (starts + counts).clamp(max=rows)[order]
    sorted_valid = valid_group[order]

    row_idx = torch.arange(rows, dtype=torch.int32, device=dev)
    pos = torch.searchsorted(sorted_starts, row_idx, right=True) - 1
    pos_clamped = pos.clamp(min=0)
    g_idx = order[pos_clamped]
    has_group = (
        (pos >= 0) & sorted_valid[pos_clamped] & (row_idx < sorted_ends[pos_clamped])
    )

    row_anchor = anchor_pos[g_idx]
    row_active = (
        has_group
        & (row_anchor >= 0)
        & (q_pos >= row_anchor)
        & (q_pos < row_anchor + 1 + tail)
    )
    base_valid = (anchor_i32 >= 0)[g_idx]
    causal_mask[:, :width] = row_active[:, None] & base_valid
    if tail > 0:
        row_tail_logical = tail_logical[g_idx]
        causal_mask[:, width:] = (
            row_active[:, None]
            & (row_tail_logical >= 0)
            & (row_tail_logical <= q_pos[:, None])
        )
    return union_indices, causal_mask
