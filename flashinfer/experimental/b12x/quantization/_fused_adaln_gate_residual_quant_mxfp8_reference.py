# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch oracle for gated residual, norm, AdaLN, and MXFP8 quantization."""

from __future__ import annotations

import torch

from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.reference import pow2_ceil_ue8m0_torch, swizzle_block_scale
from b12x.quantization._fused_adaln_gate_residual_quant_mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_K_TILE,
    MXFP8_ROW_TILE,
    _validate_eps,
    _validate_hidden_size,
    _validate_scale_layout,
    _validate_swizzled_scale_tensor,
    mxfp8_scale_shape,
)


def _pow2_ceil_ue8m0_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ratio = amax.float() * (1.0 / FLOAT8_E4M3_MAX)
    _, raw_byte = pow2_ceil_ue8m0_torch(ratio)
    scale_u8 = raw_byte.to(torch.int32).clamp(max=254).to(torch.uint8)
    scale_u8 = torch.where(amax == 0, torch.zeros_like(scale_u8), scale_u8)
    inv_bits = torch.where(
        scale_u8 == 254,
        torch.full_like(scale_u8, 0x00400000, dtype=torch.int32),
        (254 - scale_u8.to(torch.int32)).clamp(min=0) << 23,
    )
    inv_scale = inv_bits.view(torch.float32)
    return scale_u8, torch.where(scale_u8 == 0, 0.0, inv_scale)


def _broadcast_rows(value: torch.Tensor | None, rows: int) -> torch.Tensor | None:
    if value is None or value.shape[0] == rows:
        return value
    return value.repeat_interleave(rows // value.shape[0], dim=0)


def fused_adaln_gate_residual_quant_mxfp8_reference(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    bias_1d: torch.Tensor | None = None,
    norm_mode: str = "rms",
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    eps: float = 1.0e-6,
    scale_layout: str = "linear",
    scale_dtype: torch.dtype = torch.uint8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``residual_out, values, scales`` using an FP32 normalization path."""
    if residual.ndim != 2 or sublayer.shape != residual.shape:
        raise ValueError("residual and sublayer must have matching [M, D] shapes")
    rows, width = int(residual.shape[0]), _validate_hidden_size(int(residual.shape[1]))
    eps = _validate_eps(eps)
    if norm_mode not in ("rms", "layer"):
        raise ValueError("norm_mode must be rms or layer")
    if scale_layout not in ("linear", "swizzled"):
        raise ValueError("scale_layout must be linear or swizzled")
    if scale_dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("scale_dtype must be uint8 or float8_e8m0fnu")
    if (next_scale is None) != (next_shift is None):
        raise ValueError("next_scale and next_shift must be supplied together")
    if rows == 0:
        return (
            torch.empty_like(residual),
            torch.empty((0, width), dtype=torch.float8_e4m3fn, device=residual.device),
            torch.empty(
                mxfp8_scale_shape(0, width, scale_layout=scale_layout),
                dtype=scale_dtype,
                device=residual.device,
            ),
        )

    h = residual.float() + gate.float().repeat_interleave(
        rows // gate.shape[0], dim=0
    ) * (sublayer.float() + (bias_1d.float() if bias_1d is not None else 0.0))
    residual_out = h.to(residual.dtype)
    if norm_mode == "rms":
        y = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
    else:
        anchor = h[:, :1]
        shifted = h - anchor
        shifted_mean = shifted.mean(dim=-1, keepdim=True)
        centered = shifted - shifted_mean
        variance = centered.square().mean(dim=-1, keepdim=True).clamp_min(0)
        y = centered * torch.rsqrt(variance + eps)
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    if next_scale is not None:
        y = y * (1.0 + _broadcast_rows(next_scale.float(), rows))
        y = y + _broadcast_rows(next_shift.float(), rows)

    groups = width // MXFP8_BLOCK_SIZE
    blocked = y.reshape(rows, groups, MXFP8_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1)
    scale_u8, inv_scale = _pow2_ceil_ue8m0_ref(amax)
    values = (
        (blocked * inv_scale.unsqueeze(-1))
        .clamp(-FLOAT8_E4M3_MAX, FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(rows, width)
        .contiguous()
    )
    if scale_layout == "swizzled":
        scale_u8 = swizzle_block_scale(scale_u8)
    return residual_out, values, scale_u8.view(scale_dtype)


def dequantize_mxfp8_reference(
    values: torch.Tensor, scales: torch.Tensor, *, scale_layout: str = "linear"
) -> torch.Tensor:
    """Decode values and UE8M0 scales to FP32, including canonical MMA views."""
    if not isinstance(values, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise TypeError("values and scales must be torch.Tensor instances")
    if values.ndim != 2:
        raise ValueError("values must have shape [M, D]")
    rows, width = int(values.shape[0]), _validate_hidden_size(int(values.shape[1]))
    layout = _validate_scale_layout(scale_layout)
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("scales must have dtype uint8 or float8_e8m0fnu")
    if scales.device != values.device:
        raise ValueError("values and scales must be on the same device")
    groups = width // MXFP8_BLOCK_SIZE
    scales_u8 = scales.view(torch.uint8)
    if layout == "linear":
        if tuple(scales_u8.shape) != (rows, groups):
            raise ValueError(f"linear scales must have shape {(rows, groups)}")
        if rows == 0:
            return torch.empty((0, width), dtype=torch.float32, device=values.device)
    else:
        _validate_swizzled_scale_tensor(scales_u8, num_rows=rows, hidden_size=width)
        if rows == 0:
            return torch.empty((0, width), dtype=torch.float32, device=values.device)
        m_tiles = (rows + MXFP8_ROW_TILE - 1) // MXFP8_ROW_TILE
        k_tiles = (groups + MXFP8_K_TILE - 1) // MXFP8_K_TILE
        if tuple(scales_u8.shape) == (32, 4, m_tiles, 4, k_tiles, 1):
            scales_u8 = scales_u8.permute(5, 2, 1, 0, 4, 3)
        else:
            scales_u8 = scales_u8.reshape(m_tiles, k_tiles, 32, 4, 4).permute(
                0, 3, 2, 1, 4
            )
        scales_u8 = scales_u8.contiguous().reshape(
            m_tiles * MXFP8_ROW_TILE, k_tiles * MXFP8_K_TILE
        )[:rows, :groups]
    scale_bits = scales_u8.to(torch.int32) << 23
    scale_f32 = torch.where(scales_u8 == 0, 0.0, scale_bits.view(torch.float32))
    return (
        values.float().reshape(rows, groups, MXFP8_BLOCK_SIZE) * scale_f32.unsqueeze(-1)
    ).reshape(rows, width)


__all__ = [
    "dequantize_mxfp8_reference",
    "fused_adaln_gate_residual_quant_mxfp8_reference",
]
