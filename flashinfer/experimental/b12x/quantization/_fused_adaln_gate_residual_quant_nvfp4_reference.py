# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch reference and dequantization oracles for fused AdaLN gate + residual + norm -> NVFP4.

Kept in a separate leaf module outside ``_fused_adaln_gate_residual_quant_nvfp4``
so edits to reference or dequantization helpers never invalidate b12x kernel
source-dependency fingerprints or compile-cache keys.
"""

from __future__ import annotations

import torch

from b12x._lib.intrinsics.constants import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    _FP4_MAG_LUT,
)
from b12x._lib.intrinsics.math import align_up
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.quantization._fused_adaln_gate_residual_quant_nvfp4 import (
    MMA_TILE_K_SF,
    MMA_TILE_M,
    SF_BLOCK_SIZE,
    SUPPORTED_DTYPES,
    SUPPORTED_NORM_MODES,
    SUPPORTED_SCALE_DTYPES,
    SUPPORTED_SCALE_LAYOUTS,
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
    """Match SM120 ``div.rn.f32`` + ``cvt.rn.satfinite.e2m1x2.f32`` + zero-sign canonicalization."""
    m, d = int(y_f32.shape[0]), int(y_f32.shape[1])
    num_blocks = d // SF_BLOCK_SIZE
    device = y_f32.device
    if m == 0:
        s_shape = scale_storage_shape(0, d, scale_layout=scale_layout)
        return (
            torch.empty((0, d // 2), dtype=torch.uint8, device=device),
            torch.empty(s_shape, dtype=scale_dtype, device=device),
        )

    blocks = y_f32.to(torch.float32).reshape(m, num_blocks, SF_BLOCK_SIZE)
    block_max = blocks.abs().amax(dim=-1)
    gs = global_scale.to(torch.float32).reshape(())

    nonzero_block = (block_max != 0.0) & (gs != 0.0)
    scale_float = torch.where(
        nonzero_block,
        (block_max * gs / FLOAT4_E2M1_MAX).clamp(max=FLOAT8_E4M3_MAX),
        torch.zeros_like(block_max),
    )
    scale_fp8 = scale_float.to(torch.float8_e4m3fn)
    quantized_scale = scale_fp8.to(torch.float32)

    active = nonzero_block & (quantized_scale != 0.0)
    safe_value_scale = torch.where(
        active, quantized_scale / gs, torch.ones_like(quantized_scale)
    ).unsqueeze(-1)
    # IEEE FP32 division matching div_rn_f32(y, value_scale) + cvt.rn.satfinite.e2m1x2.f32.
    scaled = torch.where(active.unsqueeze(-1), blocks / safe_value_scale, 0.0)
    mag = scaled.abs()

    nib = torch.zeros_like(mag, dtype=torch.uint8)
    nib = torch.where((mag > 0.25) & (mag < 0.75), 1, nib)
    nib = torch.where((mag >= 0.75) & (mag <= 1.25), 2, nib)
    nib = torch.where((mag > 1.25) & (mag < 1.75), 3, nib)
    nib = torch.where((mag >= 1.75) & (mag <= 2.5), 4, nib)
    nib = torch.where((mag > 2.5) & (mag < 3.5), 5, nib)
    nib = torch.where((mag >= 3.5) & (mag <= 5.0), 6, nib)
    nib = torch.where(mag > 5.0, 7, nib)

    nib = torch.where(active.unsqueeze(-1), nib, torch.zeros_like(nib))
    sign_bit = ((scaled < 0.0) & (nib != 0)).to(torch.uint8) << 3
    encoded = (nib | sign_bit).reshape(m, d // 2, 2)
    packed = (encoded[..., 0] | (encoded[..., 1] << 4)).contiguous()

    if scale_layout == "swizzled":
        scales_out = swizzle_block_scale(scale_fp8)
    else:
        scales_out = scale_fp8.contiguous()
    if scale_dtype == torch.uint8:
        scales_out = scales_out.view(torch.uint8)
    return packed, scales_out


def fused_adaln_gate_residual_quant_nvfp4_reference(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    global_scale: torch.Tensor,
    bias_1d: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    norm_mode: str = "layer",
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 gated-residual + LayerNorm/RMSNorm + AdaLN + block-16 NVFP4 reference.

    Returns ``(residual_out, out_fp4, out_scales)``.
    """
    if not isinstance(residual, torch.Tensor) or residual.ndim != 2:
        raise ValueError("residual must be a 2D tensor [M, D]")
    if residual.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"residual must have dtype in {SUPPORTED_DTYPES}, got {residual.dtype}"
        )
    if norm_mode not in SUPPORTED_NORM_MODES:
        raise ValueError(
            f"norm_mode must be one of {SUPPORTED_NORM_MODES}, got {norm_mode!r}"
        )
    if scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise ValueError(
            f"scale_dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}"
        )
    m, d = int(residual.shape[0]), int(residual.shape[1])
    eps_f = _require_valid_eps(eps)
    scale_storage_shape(m, d, scale_layout=scale_layout)
    if sublayer.shape != residual.shape or sublayer.dtype != residual.dtype:
        raise ValueError("sublayer must match residual shape and dtype")
    if global_scale.dtype != torch.float32 or tuple(global_scale.shape) not in (
        (1,),
        (),
    ):
        raise ValueError("global_scale must be float32 with shape (1,) or ()")
    if gate.ndim != 2 or int(gate.shape[1]) != d:
        raise ValueError(f"gate must be 2D [B, {d}], got shape {tuple(gate.shape)}")
    if m > 0 and (int(gate.shape[0]) <= 0 or m % int(gate.shape[0]) != 0):
        raise ValueError(f"gate batch dim {gate.shape[0]} must divide M={m} evenly")

    if m == 0:
        s_shape = scale_storage_shape(0, d, scale_layout=scale_layout)
        return (
            torch.empty((0, d), dtype=residual.dtype, device=residual.device),
            torch.empty((0, d // 2), dtype=torch.uint8, device=residual.device),
            torch.empty(s_shape, dtype=scale_dtype, device=residual.device),
        )

    sub_f32 = sublayer.to(torch.float32)
    if bias_1d is not None:
        if bias_1d.shape != (d,):
            raise ValueError(
                f"bias_1d must have shape ({d},), got {tuple(bias_1d.shape)}"
            )
        sub_f32 = sub_f32 + bias_1d.to(torch.float32).unsqueeze(0)

    gate_b = int(gate.shape[0])
    gate_f32 = gate.to(torch.float32)
    if gate_b != m:
        gate_f32 = gate_f32.repeat_interleave(m // gate_b, dim=0)

    h_f32 = residual.to(torch.float32) + gate_f32 * sub_f32
    residual_out = h_f32.to(residual.dtype)

    if norm_mode == "layer":
        shifted = h_f32 - h_f32[:, :1]
        centered = shifted - shifted.mean(dim=-1, keepdim=True)
        var = centered.square().mean(dim=-1, keepdim=True)
        y = centered / torch.sqrt(var + eps_f)
    else:
        mean_sq = h_f32.square().mean(dim=-1, keepdim=True)
        y = h_f32 / torch.sqrt(mean_sq + eps_f)

    if weight is not None:
        if weight.shape != (d,):
            raise ValueError(
                f"weight must have shape ({d},), got {tuple(weight.shape)}"
            )
        y = y * weight.to(torch.float32).unsqueeze(0)
    if bias is not None:
        if bias.shape != (d,):
            raise ValueError(f"bias must have shape ({d},), got {tuple(bias.shape)}")
        y = y + bias.to(torch.float32).unsqueeze(0)

    if next_scale is not None:
        if (
            next_scale.ndim != 2
            or int(next_scale.shape[1]) != d
            or int(next_scale.shape[0]) == 0
            or m % int(next_scale.shape[0]) != 0
        ):
            raise ValueError(
                f"next_scale shape {tuple(next_scale.shape)} incompatible with ({m}, {d})"
            )
        sc_f32 = next_scale.to(torch.float32)
        if int(next_scale.shape[0]) != m:
            sc_f32 = sc_f32.repeat_interleave(m // int(next_scale.shape[0]), dim=0)
        y = y * (1.0 + sc_f32)
    if next_shift is not None:
        if (
            next_shift.ndim != 2
            or int(next_shift.shape[1]) != d
            or int(next_shift.shape[0]) == 0
            or m % int(next_shift.shape[0]) != 0
        ):
            raise ValueError(
                f"next_shift shape {tuple(next_shift.shape)} incompatible with ({m}, {d})"
            )
        sh_f32 = next_shift.to(torch.float32)
        if int(next_shift.shape[0]) != m:
            sh_f32 = sh_f32.repeat_interleave(m // int(next_shift.shape[0]), dim=0)
        y = y + sh_f32

    packed, scales = _quantize_nvfp4_blocks_torch(
        y,
        global_scale,
        scale_layout=scale_layout,
        scale_dtype=scale_dtype,
    )
    return residual_out, packed, scales


def dequantize_nvfp4_reference(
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
    m, half_d = int(packed_u8.shape[0]), int(packed_u8.shape[1])
    d = half_d * 2
    num_blocks = d // SF_BLOCK_SIZE
    device = packed_u8.device
    if m == 0:
        return torch.empty((0, d), dtype=torch.float64, device=device)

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
    return dequant.reshape(m, d)


__all__ = [
    "dequantize_nvfp4_reference",
    "fused_adaln_gate_residual_quant_nvfp4_reference",
]
