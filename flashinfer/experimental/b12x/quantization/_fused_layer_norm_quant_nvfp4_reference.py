# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch FP64-norm + native quantize_block_fp4 reference oracles (CPU & GPU).

Kept separate from ``_fused_layer_norm_quant_nvfp4`` so edits to reference or
dequantization helpers do not invalidate ``b12x`` disk compile-cache keys.
"""

from __future__ import annotations

import torch

from b12x._lib.intrinsics.constants import FLOAT4_E2M1_MAX, FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x._lib.intrinsics.math import align_up
from b12x.quantization._fused_layer_norm_quant_nvfp4 import (
    MMA_TILE_K_SF,
    MMA_TILE_M,
    SF_BLOCK_SIZE,
    SUPPORTED_DTYPES,
    SUPPORTED_SCALE_DTYPES,
    SUPPORTED_SCALE_LAYOUTS,
    _FP4_MAG_LUT,
    _require_valid_eps,
    scale_storage_shape,
)


def _quantize_nvfp4_blocks_torch(
    y_f32: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    scale_layout: str = "swizzled",
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match ``b12x._lib.intrinsics.quantization.quantize_block_fp4`` threshold rules."""
    m, n = int(y_f32.shape[0]), int(y_f32.shape[1])
    num_blocks = n // SF_BLOCK_SIZE
    device = y_f32.device
    if m == 0:
        s_shape = scale_storage_shape(0, n, scale_layout=scale_layout)
        return (
            torch.empty((0, n // 2), dtype=torch.uint8, device=device),
            torch.empty(s_shape, dtype=scale_dtype, device=device),
        )

    blocks = y_f32.reshape(m, num_blocks, SF_BLOCK_SIZE)
    block_max = blocks.abs().amax(dim=-1)
    gs = global_scale.to(torch.float32).reshape(())

    scale_float = (block_max * gs / FLOAT4_E2M1_MAX).clamp(max=FLOAT8_E4M3_MAX)
    scale_fp8 = scale_float.to(torch.float8_e4m3fn)
    quantized_scale = scale_fp8.to(torch.float32)

    active = (quantized_scale != 0.0) & (gs != 0.0)
    value_scale = torch.where(
        active, quantized_scale / gs, torch.zeros_like(quantized_scale)
    ).unsqueeze(-1)

    mag = blocks.abs()
    nib = torch.zeros_like(mag, dtype=torch.uint8)
    nib = torch.where((mag > value_scale * 0.25) & (mag < value_scale * 0.75), 1, nib)
    nib = torch.where((mag >= value_scale * 0.75) & (mag <= value_scale * 1.25), 2, nib)
    nib = torch.where((mag > value_scale * 1.25) & (mag < value_scale * 1.75), 3, nib)
    nib = torch.where((mag >= value_scale * 1.75) & (mag <= value_scale * 2.5), 4, nib)
    nib = torch.where((mag > value_scale * 2.5) & (mag < value_scale * 3.5), 5, nib)
    nib = torch.where((mag >= value_scale * 3.5) & (mag <= value_scale * 5.0), 6, nib)
    nib = torch.where(mag > value_scale * 5.0, 7, nib)

    nib = torch.where(active.unsqueeze(-1), nib, torch.zeros_like(nib))
    sign_bit = ((blocks < 0.0) & (nib != 0)).to(torch.uint8) << 3
    encoded = (nib | sign_bit).reshape(m, n // 2, 2)
    packed = (encoded[..., 0] | (encoded[..., 1] << 4)).contiguous()

    if scale_layout == "swizzled":
        scales_out = swizzle_block_scale(scale_fp8)
    else:
        scales_out = scale_fp8.contiguous()
    if scale_dtype == torch.uint8:
        scales_out = scales_out.view(torch.uint8)
    return packed, scales_out


def fused_layer_norm_quant_nvfp4_reference(
    *,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """FP64 LayerNorm + native block-16 NVFP4 reference returning ``(fp4, scales, residual_out)``."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2D tensor [M, N]")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x must have dtype in {SUPPORTED_DTYPES}, got {x.dtype}")
    if scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise ValueError(
            f"scale_dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}"
        )
    m, n = int(x.shape[0]), int(x.shape[1])
    eps_f = _require_valid_eps(eps)
    scale_storage_shape(m, n, scale_layout=scale_layout)
    if global_scale.dtype != torch.float32 or tuple(global_scale.shape) not in (
        (1,),
        (),
    ):
        raise ValueError("global_scale must be float32 with shape (1,) or ()")

    if m == 0:
        s_shape = scale_storage_shape(0, n, scale_layout=scale_layout)
        res_out = (
            torch.empty((0, n), dtype=x.dtype, device=x.device)
            if residual is not None
            else None
        )
        return (
            torch.empty((0, n // 2), dtype=torch.uint8, device=x.device),
            torch.empty(s_shape, dtype=scale_dtype, device=x.device),
            res_out,
        )

    h_f64 = x.to(torch.float64)
    res_out: torch.Tensor | None = None
    if residual is not None:
        if residual.shape != x.shape or residual.dtype != x.dtype:
            raise ValueError("residual must match x shape and dtype")
        h_f64 = h_f64 + residual.to(torch.float64)
        res_out = h_f64.to(torch.float32).to(x.dtype)

    mean = h_f64.mean(dim=-1, keepdim=True)
    centered = h_f64 - mean
    var = centered.square().mean(dim=-1, keepdim=True)
    y = centered / torch.sqrt(var + eps_f)

    if weight is not None:
        if weight.shape != (n,):
            raise ValueError(
                f"weight must have shape ({n},), got {tuple(weight.shape)}"
            )
        y = y * weight.to(torch.float64).unsqueeze(0)
    if bias is not None:
        if bias.shape != (n,):
            raise ValueError(f"bias must have shape ({n},), got {tuple(bias.shape)}")
        y = y + bias.to(torch.float64).unsqueeze(0)

    if scale is not None:
        if scale.ndim != 2 or scale.shape[1] != n or m % int(scale.shape[0]) != 0:
            raise ValueError(
                f"scale shape {tuple(scale.shape)} incompatible with ({m}, {n})"
            )
        seq_len = m // int(scale.shape[0])
        scale_row = scale.to(torch.float64).repeat_interleave(seq_len, dim=0)
        y = y * (1.0 + scale_row)
    if shift is not None:
        if shift.ndim != 2 or shift.shape[1] != n or m % int(shift.shape[0]) != 0:
            raise ValueError(
                f"shift shape {tuple(shift.shape)} incompatible with ({m}, {n})"
            )
        seq_len = m // int(shift.shape[0])
        shift_row = shift.to(torch.float64).repeat_interleave(seq_len, dim=0)
        y = y + shift_row

    packed, scales = _quantize_nvfp4_blocks_torch(
        y.to(torch.float32),
        global_scale,
        scale_layout=scale_layout,
        scale_dtype=scale_dtype,
    )
    return packed, scales, res_out


def dequantize_nvfp4(
    out_fp4: torch.Tensor,
    out_scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    scale_layout: str = "swizzled",
) -> torch.Tensor:
    """Independent FP64 NVFP4 dequantizer using explicit MMA 128x4 scale indexing."""
    if scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(f"unsupported scale_layout {scale_layout!r}")
    packed_u8 = out_fp4.view(torch.uint8)
    m, half_n = int(packed_u8.shape[0]), int(packed_u8.shape[1])
    n = half_n * 2
    num_blocks = n // SF_BLOCK_SIZE
    device = packed_u8.device
    if m == 0:
        return torch.empty((0, n), dtype=torch.float64, device=device)

    lut = torch.tensor(_FP4_MAG_LUT, dtype=torch.float64, device=device)
    lo_nib = (packed_u8 & 0x0F).to(torch.int64)
    hi_nib = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    lo_val = lut[lo_nib & 0x07] * torch.where((lo_nib & 0x08) != 0, -1.0, 1.0)
    hi_val = lut[hi_nib & 0x07] * torch.where((hi_nib & 0x08) != 0, -1.0, 1.0)
    fp4_vals = torch.stack((lo_val, hi_val), dim=-1).reshape(
        m, num_blocks, SF_BLOCK_SIZE
    )

    scale_u8_flat = out_scales.view(torch.uint8).reshape(-1)
    if scale_layout == "swizzled":
        cols_padded = align_up(num_blocks, MMA_TILE_K_SF)
        k_tiles = cols_padded // MMA_TILE_K_SF
        rows_idx = torch.arange(m, dtype=torch.int64, device=device).unsqueeze(1)
        cols_idx = torch.arange(num_blocks, dtype=torch.int64, device=device).unsqueeze(
            0
        )
        row_tile = rows_idx // MMA_TILE_M
        row_in_tile = rows_idx % MMA_TILE_M
        im = row_in_tile // 32
        om = row_in_tile % 32
        ktile = cols_idx // MMA_TILE_K_SF
        ik = cols_idx % MMA_TILE_K_SF
        flat_idx = (row_tile * k_tiles + ktile) * 512 + om * 16 + im * 4 + ik
        linear_scale_u8 = scale_u8_flat[flat_idx]
    else:
        linear_scale_u8 = scale_u8_flat.reshape(m, num_blocks)

    scale_f64 = linear_scale_u8.view(torch.float8_e4m3fn).to(torch.float64)
    gs_f64 = global_scale.to(torch.float64).reshape(())
    safe_gs = torch.where(gs_f64 == 0.0, torch.ones_like(gs_f64), gs_f64)
    eff_scale = torch.where(
        gs_f64 == 0.0, torch.zeros_like(scale_f64), scale_f64 / safe_gs
    )
    dequant = fp4_vals * eff_scale.unsqueeze(-1)
    return dequant.reshape(m, n)


__all__ = [
    "dequantize_nvfp4",
    "fused_layer_norm_quant_nvfp4_reference",
]
