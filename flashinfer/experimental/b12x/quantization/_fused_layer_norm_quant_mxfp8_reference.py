# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU/GPU PyTorch reference and dequantization oracles for fused LayerNorm -> MXFP8.

Kept separate from ``_fused_layer_norm_quant_mxfp8`` so edits to reference or
dequantization helpers do not invalidate ``b12x`` disk compile-cache keys.
"""

from __future__ import annotations

import torch

from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.reference import pow2_ceil_ue8m0_torch, swizzle_block_scale
from b12x.quantization._fused_layer_norm_quant_mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_K_TILE,
    MXFP8_ROW_TILE,
    _require_dtype,
    _validate_eps,
    _validate_hidden_size,
    _validate_scale_layout,
    mxfp8_scale_shape,
)


def _swizzle_scales_ref(linear_sf_u8: torch.Tensor) -> torch.Tensor:
    """Swizzle ``[M, G]`` uint8 scales into 128x4 MMA layout ``[M_pad, K_pad]``."""
    return swizzle_block_scale(linear_sf_u8)


def _pow2_ceil_ue8m0_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact reference matching ``pow2_ceil_ue8m0`` with zero-block ``ue8m0 == 0``."""
    ratio = amax.to(torch.float32) * (1.0 / FLOAT8_E4M3_MAX)
    _, raw_byte = pow2_ceil_ue8m0_torch(ratio)
    scale_u8 = raw_byte.to(torch.int32).clamp(max=254).to(torch.uint8)
    scale_u8 = torch.where(amax == 0.0, torch.zeros_like(scale_u8), scale_u8)
    inv_bits = torch.where(
        scale_u8 == 254,
        torch.full_like(scale_u8, 0x00400000, dtype=torch.int32),
        (254 - scale_u8.to(torch.int32)).clamp(min=0) << 23,
    )
    inv_scale = inv_bits.view(torch.float32)
    inv_scale = torch.where(scale_u8 == 0, torch.zeros_like(inv_scale), inv_scale)
    return scale_u8, inv_scale


def fused_layer_norm_quant_mxfp8_reference(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    return_residual_out: bool = False,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "linear",
    scale_dtype: torch.dtype = torch.uint8,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Exact CPU/GPU FP32 anchor-shifted reference for fused LayerNorm -> MXFP8."""
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M, N], got {tuple(x.shape)}")
    dtype = _require_dtype(x.dtype, "x.dtype")
    m, n = int(x.shape[0]), _validate_hidden_size(int(x.shape[1]))
    eps_f = _validate_eps(eps)
    layout = _validate_scale_layout(scale_layout)
    if scale_dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError(
            f"scale_dtype must be torch.uint8 or torch.float8_e8m0fnu, got {scale_dtype!r}"
        )
    if return_residual_out and residual is None:
        raise ValueError("return_residual_out=True requires residual")

    if m == 0:
        out_q = torch.empty((0, n), dtype=torch.float8_e4m3fn, device=x.device)
        out_sf = torch.empty(
            mxfp8_scale_shape(0, n, scale_layout=layout),
            dtype=scale_dtype,
            device=x.device,
        )
        if return_residual_out:
            return out_q, out_sf, torch.empty((0, n), dtype=dtype, device=x.device)
        return out_q, out_sf

    h = x.to(torch.float32)
    if residual is not None:
        h = h + residual.to(torch.float32)
    res_out = h.to(dtype) if return_residual_out else None

    # Anchor-shifted FP32 mean and variance: zero catastrophic cancellation on DC/constant rows.
    anchor = h[:, :1]
    shifted = h - anchor
    d_mean = shifted.mean(dim=-1, keepdim=True)
    centered = shifted - d_mean
    var = (centered * centered).mean(dim=-1, keepdim=True).clamp_min(0.0)
    rstd = 1.0 / torch.sqrt(var + eps_f)
    y = centered * rstd

    if weight is not None:
        y = y * weight.to(torch.float32).unsqueeze(0)
    if bias is not None:
        y = y + bias.to(torch.float32).unsqueeze(0)
    if scale is not None:
        cond_rows = int(scale.shape[0])
        if m % cond_rows != 0:
            raise ValueError(
                f"num_rows ({m}) must be divisible by AdaLN batch size ({cond_rows})"
            )
        seq_len = m // cond_rows
        sc = scale.to(torch.float32)
        if seq_len > 1:
            sc = sc.repeat_interleave(seq_len, dim=0)
        y = y * (1.0 + sc)
    if shift is not None:
        cond_rows = int(shift.shape[0])
        if m % cond_rows != 0:
            raise ValueError(
                f"num_rows ({m}) must be divisible by AdaLN batch size ({cond_rows})"
            )
        seq_len = m // cond_rows
        sh = shift.to(torch.float32)
        if seq_len > 1:
            sh = sh.repeat_interleave(seq_len, dim=0)
        y = y + sh

    groups = n // MXFP8_BLOCK_SIZE
    blocked = y.reshape(m, groups, MXFP8_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1)
    sf_u8, inv_scale = _pow2_ceil_ue8m0_ref(amax)
    q = (
        (blocked * inv_scale.unsqueeze(-1))
        .clamp(-FLOAT8_E4M3_MAX, FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(m, n)
        .contiguous()
    )
    out_sf_u8 = (
        _swizzle_scales_ref(sf_u8) if layout == "swizzled" else sf_u8.contiguous()
    )
    out_sf = out_sf_u8 if scale_dtype is torch.uint8 else out_sf_u8.view(scale_dtype)
    if return_residual_out:
        assert res_out is not None
        return q, out_sf, res_out
    return q, out_sf


def dequantize_mxfp8_reference(
    q: torch.Tensor,
    sf: torch.Tensor,
    *,
    scale_layout: str = "linear",
) -> torch.Tensor:
    """Dequantize MXFP8 ``(q, sf)`` to FP32 with ``ue8m0 == 0`` decoded as ``0.0``."""
    m, n = int(q.shape[0]), _validate_hidden_size(int(q.shape[1]))
    layout = _validate_scale_layout(scale_layout)
    groups = n // MXFP8_BLOCK_SIZE
    if m == 0:
        return torch.empty((0, n), dtype=torch.float32, device=q.device)
    sf_u8 = sf.view(torch.uint8)
    if layout == "swizzled":
        m_tiles = (m + MXFP8_ROW_TILE - 1) // MXFP8_ROW_TILE
        k_tiles = (groups + MXFP8_K_TILE - 1) // MXFP8_K_TILE
        if tuple(sf_u8.shape) == (32, 4, m_tiles, 4, k_tiles, 1):
            sf_u8 = (
                sf_u8.permute(5, 2, 1, 0, 4, 3)
                .contiguous()
                .reshape(m_tiles * MXFP8_ROW_TILE, k_tiles * MXFP8_K_TILE)[:m, :groups]
                .contiguous()
            )
        else:
            sf_u8 = (
                sf_u8.reshape(m_tiles, k_tiles, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .contiguous()
                .reshape(m_tiles * MXFP8_ROW_TILE, k_tiles * MXFP8_K_TILE)[:m, :groups]
                .contiguous()
            )
    scale_bits = sf_u8.to(torch.int32) << 23
    scale_f32 = torch.where(
        sf_u8 == 0,
        torch.zeros_like(scale_bits, dtype=torch.float32),
        scale_bits.view(torch.float32),
    )
    return (
        q.to(torch.float32).reshape(m, groups, MXFP8_BLOCK_SIZE)
        * scale_f32.unsqueeze(-1)
    ).reshape(m, n)


__all__ = [
    "dequantize_mxfp8_reference",
    "fused_layer_norm_quant_mxfp8_reference",
]
