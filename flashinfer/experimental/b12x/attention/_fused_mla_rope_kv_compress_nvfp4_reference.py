# SPDX-License-Identifier: Apache-2.0

"""Torch oracle for the combined NVFP4 MLA page writer, not a dispatch path."""

from __future__ import annotations

import torch


def _pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = x.view(-1, 36, 16)
    scales = (
        (blocks.abs().amax(dim=2) / x.new_tensor(6.0))
        .clamp_max(448)
        .to(torch.float8_e4m3fn)
    )
    divisor = scales.float().unsqueeze(-1)
    q = torch.where(divisor == 0, 0.0, blocks / divisor)
    # Midpoints round to the even magnitude code, including 0.25 -> 0.
    a = q.abs()
    code = (a > 0.25).to(torch.uint8)
    code += a >= 0.75
    code += a > 1.25
    code += a >= 1.75
    code += a > 2.5
    code += a >= 3.5
    code += a > 5.0
    code |= ((q < 0) & (code != 0)).to(torch.uint8) << 3
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.view(-1, 288), scales.view(torch.uint8)


def canonical_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Compare packed E2M1 values ignoring only the sign bit of zero."""
    low, high = packed & 15, packed >> 4
    return low.masked_fill(low == 8, 0) | (high.masked_fill(high == 8, 0) << 4)


@torch.no_grad()
def fused_mla_rope_kv_compress_nvfp4_reference(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    out: torch.Tensor,
    out_sf: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> None:
    """Write live, unique slots only. Preserve all other bytes, including padding."""
    pages, page_size, _ = out.shape
    live = (
        (slot_mapping >= 0)
        & (slot_mapping < pages * page_size)
        & (positions >= 0)
        & (positions < cos_sin_cache.shape[0])
    )
    slots = slot_mapping[live]
    x = c_kv[live].float()
    # The pairwise tree fixes the reduction order at quantization boundaries.
    sums = x.square()
    while sums.shape[1] > 1:
        sums = sums[:, 0::2] + sums[:, 1::2]
    rms = (sums / x.new_tensor(512.0) + eps).sqrt()
    latent = (x * (x.new_tensor(1.0) / rms) * weight.float()).bfloat16()

    cos, sin = cos_sin_cache[positions[live]].chunk(2, dim=1)
    pairs = k_rope[live].float().view(-1, 32, 2)
    a, b = pairs.unbind(dim=2)
    rotated = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=2)
    combined = torch.cat((latent, rotated.flatten(1).bfloat16()), dim=1)
    packed, scales = _pack(combined.float())
    page, offset = slots // page_size, slots % page_size
    out[page, offset] = packed
    sf = out_sf.view(torch.uint8)
    if sf.ndim == 3:
        sf[page, offset] = scales
    else:
        row = slots[:, None]
        group = torch.arange(36, device=slots.device)
        sf[row % 32, row // 32 % 4, row // 128, group % 4, group // 4, 0] = scales
