# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multi-token 3-axis MRoPE bridge between QSA raw-ring state and IsoIndex bit-plane pools.

This bridge preserves exact ``b12x.attention.qsa`` semantics for chunked prefill,
speculative verification, and 3-axis interleaved MRoPE while keeping the upstream
``repne/isoindex`` CuTeDSL kernels in ``_upstream_qsa.py`` untouched for 1-file drop-in
updates.

Full credit for IsoIndex belongs to Antonio Fiumano (``repne`` / ``repne_00603_12051``,
https://github.com/repne/isoindex, Apache-2.0).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _round_fp32_to_bf16(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["raw_key_row_stride"])
def _extract_completed_groups_kernel(
    raw_index_key,
    query_positions,
    rope_positions,
    request_ids,
    query_start_loc,
    raw_state_slot_ids,
    raw_k_ring,
    raw_rope_positions,
    key_norm_weight,
    rope_cos,
    rope_sin,
    compressed_block_table,
    out_k_comp,
    out_slot_mapping,
    rope_position_rows,
    rope_position_row_stride,
    rope_position_axis_stride,
    rope_cos_row_stride,
    rope_sin_row_stride,
    raw_state_slot_stride,
    raw_k_slot_stride,
    raw_k_ring_stride,
    raw_rope_slot_stride,
    raw_rope_ring_stride,
    compressed_table_stride,
    eps,
    raw_key_row_stride,
    INDEX_HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    RING_CAPACITY: tl.constexpr,
    COMPRESSED_PAGE_SIZE: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    MROPE_INTERLEAVED: tl.constexpr,
    MROPE_SECTION_0: tl.constexpr,
    MROPE_SECTION_1: tl.constexpr,
    ROPE_IS_BF16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Extract newly completed 4-token compressed index keys and physical IsoIndex group slots.

    Non-closing or inactive rows write ``-1`` to ``out_slot_mapping[row]``, which
    ``IsoIndexPackKernel`` skips safely inside CUDA graphs.
    """
    row = tl.program_id(0)
    request = tl.load(request_ids + row).to(tl.int64)
    position = tl.load(query_positions + row).to(tl.int64)
    real_request = (request >= 0) & (position >= 0)
    state_slot = tl.load(
        raw_state_slot_ids + request * raw_state_slot_stride,
        mask=real_request,
        other=-1,
    ).to(tl.int64)
    complete = ((position + 1) % COMPRESS_RATIO) == 0
    if real_request & complete & (state_slot >= 0):
        group_id = position // COMPRESS_RATIO
        logical_page = group_id // COMPRESSED_PAGE_SIZE
        page_offset = group_id % COMPRESSED_PAGE_SIZE
        table_offset = (request * compressed_table_stride + logical_page).to(tl.int64)
        physical_page = tl.load(compressed_block_table + table_offset).to(tl.int64)
        if physical_page >= 0:
            request_start = tl.load(query_start_loc + request).to(tl.int64)
            current_first = tl.load(query_positions + request_start).to(tl.int64)
            group_first = position - COMPRESS_RATIO + 1
            dims = tl.arange(0, BLOCK_D)
            dim_mask = dims < INDEX_HEAD_DIM
            half_rotary = ROTARY_DIM // 2
            partner_dim = tl.where(
                dims < half_rotary, dims + half_rotary, dims - half_rotary
            )
            total = tl.zeros((BLOCK_D,), tl.float32)
            partner_total = tl.zeros((BLOCK_D,), tl.float32)
            for offset in tl.static_range(0, COMPRESS_RATIO):
                source_position = group_first + offset
                from_current = source_position >= current_first
                current_row = request_start + source_position - current_first
                current = tl.load(
                    raw_index_key + current_row * raw_key_row_stride + dims,
                    mask=from_current & dim_mask,
                    other=0.0,
                ).to(tl.float32)
                current_partner = tl.load(
                    raw_index_key + current_row * raw_key_row_stride + partner_dim,
                    mask=from_current & (dims < ROTARY_DIM),
                    other=0.0,
                ).to(tl.float32)
                ring_slot = source_position % RING_CAPACITY
                key_base = (
                    state_slot * raw_k_slot_stride + ring_slot * raw_k_ring_stride
                ).to(tl.int64)
                prior = tl.load(
                    raw_k_ring + key_base + dims,
                    mask=(~from_current) & dim_mask,
                    other=0.0,
                ).to(tl.float32)
                prior_partner = tl.load(
                    raw_k_ring + key_base + partner_dim,
                    mask=(~from_current) & (dims < ROTARY_DIM),
                    other=0.0,
                ).to(tl.float32)
                total += tl.where(from_current, current, prior)
                partner_total += tl.where(from_current, current_partner, prior_partner)

            pooled = (total / COMPRESS_RATIO).to(tl.bfloat16)
            pooled_fp32 = pooled.to(tl.float32)
            variance = tl.sum(pooled_fp32 * pooled_fp32, axis=0) / INDEX_HEAD_DIM
            inv_rms = tl.rsqrt(variance + eps)
            weight = tl.load(key_norm_weight + dims, mask=dim_mask, other=0.0).to(
                tl.float32
            )
            normalized = (
                (pooled_fp32 * inv_rms * (1.0 + weight)).to(tl.bfloat16).to(tl.float32)
            )

            in_rotary = dims < ROTARY_DIM
            pair = dims % half_rotary
            partner_pooled = (partner_total / COMPRESS_RATIO).to(tl.bfloat16).to(
                tl.float32
            )
            partner_weight = tl.load(
                key_norm_weight + partner_dim,
                mask=in_rotary,
                other=0.0,
            ).to(tl.float32)
            partner = (
                (partner_pooled * inv_rms * (1.0 + partner_weight))
                .to(tl.bfloat16)
                .to(tl.float32)
            )

            if POSITION_AXES == 1:
                axis = tl.zeros((BLOCK_D,), tl.int32)
            elif MROPE_INTERLEAVED:
                is_height = (pair % 3 == 1) & (pair < 3 * MROPE_SECTION_1)
                is_width = (pair % 3 == 2) & (
                    pair < 3 * (ROTARY_DIM // 2 - MROPE_SECTION_0 - MROPE_SECTION_1)
                )
                axis = tl.where(is_height, 1, tl.where(is_width, 2, 0))
            else:
                axis = tl.where(
                    pair < MROPE_SECTION_0,
                    0,
                    tl.where(pair < MROPE_SECTION_0 + MROPE_SECTION_1, 1, 2),
                )

            first_from_current = group_first >= current_first
            first_current_row = request_start + group_first - current_first
            first_ring_slot = group_first % RING_CAPACITY
            rope_base = (
                state_slot * raw_rope_slot_stride
                + first_ring_slot * raw_rope_ring_stride
            ).to(tl.int64)
            current_rope = tl.load(
                rope_positions
                + first_current_row * rope_position_row_stride
                + axis * rope_position_axis_stride,
                mask=first_from_current & in_rotary,
                other=0,
            ).to(tl.int64)
            ring_rope = tl.load(
                raw_rope_positions + rope_base + axis,
                mask=(~first_from_current) & in_rotary,
                other=0,
            ).to(tl.int64)
            first_rope_position = tl.where(first_from_current, current_rope, ring_rope)
            valid_position = (first_rope_position >= 0) & (
                first_rope_position < rope_position_rows
            )
            cosine = tl.load(
                rope_cos + first_rope_position * rope_cos_row_stride + pair,
                mask=in_rotary & valid_position,
                other=1.0,
            ).to(tl.float32)
            sine = tl.load(
                rope_sin + first_rope_position * rope_sin_row_stride + pair,
                mask=in_rotary & valid_position,
                other=0.0,
            ).to(tl.float32)
            rotated_partner = tl.where(dims < half_rotary, -partner, partner)
            if ROPE_IS_BF16:
                direct_product = _round_fp32_to_bf16(normalized * cosine)
                partner_product = _round_fp32_to_bf16(rotated_partner * sine)
                rotated = _round_fp32_to_bf16(direct_product + partner_product)
            else:
                rotated = normalized * cosine + rotated_partner * sine
            representative = tl.where(in_rotary, rotated, normalized)

            tl.store(
                out_k_comp + row * INDEX_HEAD_DIM + dims,
                representative.to(tl.bfloat16),
                mask=dim_mask,
            )
            slot = (physical_page * COMPRESSED_PAGE_SIZE + page_offset).to(tl.int32)
            tl.store(out_slot_mapping + row, slot)
            return
    tl.store(out_slot_mapping + row, tl.full((), -1, tl.int32))


def launch_extract_completed_groups(
    *,
    raw_index_key: torch.Tensor,
    query_positions: torch.Tensor,
    rope_positions: torch.Tensor,
    request_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    raw_state_slot_ids: torch.Tensor,
    raw_k_ring: torch.Tensor,
    raw_rope_positions: torch.Tensor,
    key_norm_weight: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    compressed_block_table: torch.Tensor,
    out_k_comp: torch.Tensor,
    out_slot_mapping: torch.Tensor,
    page_size_groups: int,
    rms_norm_eps: float = 1e-6,
    position_axes: int = 3,
    mrope_sections: tuple[int, int, int] = (11, 11, 10),
    mrope_interleaved: bool = True,
) -> None:
    """Launch ``_extract_completed_groups_kernel`` into caller-owned scratch buffers."""
    rows = int(raw_index_key.shape[0])
    if rows <= 0:
        return
    section0 = int(mrope_sections[0]) if position_axes == 3 else 0
    section1 = int(mrope_sections[1]) if position_axes == 3 else 0
    _extract_completed_groups_kernel[(rows,)](
        raw_index_key,
        query_positions,
        rope_positions,
        request_ids,
        query_start_loc,
        raw_state_slot_ids,
        raw_k_ring,
        raw_rope_positions,
        key_norm_weight,
        rope_cos,
        rope_sin,
        compressed_block_table,
        out_k_comp,
        out_slot_mapping,
        int(rope_cos.shape[0]),
        int(rope_positions.stride(0)),
        int(rope_positions.stride(1)) if rope_positions.ndim == 2 else 0,
        int(rope_cos.stride(0)),
        int(rope_sin.stride(0)),
        int(raw_state_slot_ids.stride(0)),
        int(raw_k_ring.stride(0)),
        int(raw_k_ring.stride(1)),
        int(raw_rope_positions.stride(0)),
        int(raw_rope_positions.stride(1)),
        int(compressed_block_table.stride(0)),
        float(rms_norm_eps),
        int(raw_index_key.stride(0)),
        INDEX_HEAD_DIM=128,
        ROTARY_DIM=64,
        COMPRESS_RATIO=4,
        RING_CAPACITY=int(raw_k_ring.shape[1]),
        COMPRESSED_PAGE_SIZE=int(page_size_groups),
        POSITION_AXES=int(position_axes),
        MROPE_INTERLEAVED=bool(mrope_interleaved),
        MROPE_SECTION_0=section0,
        MROPE_SECTION_1=section1,
        ROPE_IS_BF16=(rope_cos.dtype == torch.bfloat16),
        BLOCK_D=128,
        num_warps=4,
    )
