# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unfused PyTorch oracle for the experimental paged NVFP4 writer."""

from __future__ import annotations

import torch


def _norm_rope(x, weight, cos, sin, eps):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps) * weight.float()
    a, b = y.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


def quantize_block16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return packed E2M1 and E4M3 scale bytes for the last dimension."""
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1)
    # A scalar CUDA divisor can become a multiply by a rounded reciprocal.
    sf = (amax / amax.new_tensor(6.0)).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf = torch.maximum(sf.view(torch.uint8), (amax > 0).to(torch.uint8))
    scale = sf.view(torch.float8_e4m3fn).float()
    values = blocks / torch.where(scale == 0, 1.0, scale).unsqueeze(-1)
    mag = values.abs()
    # Alternate open and closed midpoint comparisons for ties to even.
    code = (mag > 0.25).byte() + (mag >= 0.75) + (mag > 1.25) + (mag >= 1.75)
    code = code + (mag > 2.5) + (mag >= 3.5) + (mag > 5.0)
    code = (code | ((values < 0).byte() << 3)).flatten(-2)
    return code[..., ::2] | (code[..., 1::2] << 4), sf


def _scatter(x, data, scales, slots):
    packed, sf = quantize_block16(x)
    page, offset = slots // data.shape[1], slots % data.shape[1]
    data[page, offset] = packed
    scales = scales.view(torch.uint8)
    if scales.ndim == 4:
        scales[page, offset] = sf
    else:
        scales[slots % 32, (slots // 32) % 4, slots // 128] = sf.unflatten(
            -1, (-1, 4)
        ).transpose(1, 3)


@torch.no_grad()
def fused_qk_norm_rope_nvfp4_kv_write_reference(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor | None = None,
    block_tables: torch.Tensor | None = None,
    batch_indices: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Update only live rows. Boolean indexing here is not for graph capture."""
    pos = positions.long()
    live = (pos >= 0) & (pos < cos_sin_cache.shape[0])
    cos, sin = cos_sin_cache[pos[live], None].chunk(2, dim=-1)
    q_out[live] = _norm_rope(q[live], q_weight, cos, sin, eps)
    rotated_k = _norm_rope(k[live], k_weight, cos, sin, eps)
    page_size = k_cache.shape[1]
    if slot_mapping is not None:
        slots = slot_mapping[live]
    else:
        if batch_indices is None:
            batch_indices = torch.arange(pos.numel(), device=pos.device)
            if block_tables.shape[0] == 1:
                batch_indices.zero_()
        batch = batch_indices[live].long()
        logical = pos[live] // page_size
        valid = (
            (batch >= 0)
            & (batch < block_tables.shape[0])
            & (logical < block_tables.shape[1])
        )
        page = block_tables[batch[valid], logical[valid]].long()
        slots = torch.full_like(logical, -1)
        slots[valid] = page * page_size + pos[live][valid] % page_size
    keep = (slots >= 0) & (slots < k_cache.shape[0] * page_size)
    physical = slots[keep]
    _scatter(rotated_k[keep], k_cache, k_scales, physical)
    _scatter(v[live][keep], v_cache, v_scales, physical)
    return q_out
