# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU/GPU PyTorch reference and dequantization oracles for fused LayerNorm -> MXFP6.

Kept separate from ``_fused_layer_norm_quant_mxfp6`` so edits to reference or
dequantization helpers do not invalidate ``b12x`` disk compile-cache keys.
"""

from __future__ import annotations

import torch

from b12x._lib.fp6 import (
    FLOAT6_E3M2_MAX,
    _decode_fp6_e3m2,
    pack_fp6_codes_tensor,
    unpack_fp6_packed_tensor,
    unswizzle_mxfp6_scales,
)
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.quantization._fused_layer_norm_quant_mxfp6 import (
    MXFP6_BLOCK_SIZE,
    _require_dtype,
    _validate_eps,
    _validate_hidden_size,
    _validate_scale_layout,
    _validate_swizzled_scale_tensor,
    mxfp6_packed_cols,
    mxfp6_scale_shape,
)

# Positive E3M2 representable magnitudes (codes 0..31 in ascending order).
_E3M2_POS_VALUES = tuple(_decode_fp6_e3m2(i) for i in range(32))
# Full 64-entry E3M2 decode LUT (codes 0..63).
_E3M2_DECODE_VALUES = tuple(_decode_fp6_e3m2(i) for i in range(64))


def _swizzle_scales_ref(linear_sf_u8: torch.Tensor) -> torch.Tensor:
    """Swizzle ``[M, G]`` uint8 scales into 128x4 MMA layout ``[M_pad, K_pad]``."""
    return swizzle_block_scale(linear_sf_u8)


def _ue8m0_from_amax_ref(amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact UE8M0 block scale matching ``fp6_block_ue8m0_exact`` and ``b12x._lib.fp6``.

    Computes ``ceil(log2(amax / 28.0)) + 127`` with zero-block ``ue8m0 == 0``
    and exact FP32 reciprocal ``2^(127 - ue)`` (0.0 for ``ue == 0``).
    """
    amax_f32 = amax.to(torch.float32).clamp(min=0.0)
    ratio = amax_f32 / FLOAT6_E3M2_MAX
    bits = ratio.view(torch.int32)
    expf = (bits >> 23) & 0xFF
    mant = bits & 0x007FFFFF
    raw_ue = expf + (mant != 0).to(torch.int32)
    scale_u8 = raw_ue.clamp(0, 254).to(torch.uint8)
    scale_u8 = torch.where(ratio <= 0.0, torch.zeros_like(scale_u8), scale_u8)

    inv_bits = torch.where(
        scale_u8 == 254,
        torch.full_like(scale_u8, 0x00400000, dtype=torch.int32),
        (254 - scale_u8.to(torch.int32)).clamp(min=0) << 23,
    )
    inv_scale = inv_bits.view(torch.float32)
    inv_scale = torch.where(scale_u8 == 0, torch.zeros_like(inv_scale), inv_scale)
    return scale_u8, inv_scale


def _e3m2_midpoints(device: torch.device) -> torch.Tensor:
    pos = torch.tensor(_E3M2_POS_VALUES, dtype=torch.float32, device=device)
    mids = 0.5 * (pos[:-1] + pos[1:])
    # torch.bucketize(..., right=False) sends exact boundary values to the lower
    # index. For odd lower indices (i = 1, 3, ..., 30), ties must round UP to the
    # even upper index (i + 1), so nudge odd-index midpoints 1 ULP toward zero.
    odd_mask = (torch.arange(mids.numel(), device=device) & 1) == 1
    zero = torch.zeros_like(mids)
    return torch.where(odd_mask, torch.nextafter(mids, zero), mids)


def _quantize_e3m2_rne_codes(x_f32: torch.Tensor, mids_rne=None) -> torch.Tensor:
    """Round to the nearest even E3M2 code, saturating at 28 in magnitude."""
    if mids_rne is None:
        mids_rne = _e3m2_midpoints(x_f32.device)
    sign_bit = torch.signbit(x_f32).to(torch.uint8) << 5
    mag = x_f32.abs().clamp(max=FLOAT6_E3M2_MAX)
    mag_code = torch.bucketize(mag, mids_rne, right=False).to(torch.uint8)
    # Preserve +0 / -0 sign bit consistent with IEEE signbit, or zero for 0.0.
    return (sign_bit | mag_code).to(torch.uint8)


def fused_layer_norm_quant_mxfp6_reference(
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
    """Exact CPU/GPU FP32 anchor-shifted reference for fused LayerNorm -> MXFP6."""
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
        out_q = torch.empty(
            (0, mxfp6_packed_cols(n)), dtype=torch.uint8, device=x.device
        )
        out_sf = torch.empty(
            mxfp6_scale_shape(0, n, scale_layout=layout),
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
        if cond_rows <= 0 or m % cond_rows != 0:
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
        if cond_rows <= 0 or m % cond_rows != 0:
            raise ValueError(
                f"num_rows ({m}) must be divisible by AdaLN batch size ({cond_rows})"
            )
        seq_len = m // cond_rows
        sh = shift.to(torch.float32)
        if seq_len > 1:
            sh = sh.repeat_interleave(seq_len, dim=0)
        y = y + sh

    groups = n // MXFP6_BLOCK_SIZE
    blocked = y.reshape(m, groups, MXFP6_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1)
    sf_u8, inv_scale = _ue8m0_from_amax_ref(amax)
    scaled = (blocked * inv_scale.unsqueeze(-1)).reshape(m, n)
    codes = _quantize_e3m2_rne_codes(scaled)
    q = pack_fp6_codes_tensor(codes).contiguous()
    out_sf_u8 = (
        _swizzle_scales_ref(sf_u8) if layout == "swizzled" else sf_u8.contiguous()
    )
    out_sf = out_sf_u8 if scale_dtype is torch.uint8 else out_sf_u8.view(scale_dtype)
    if return_residual_out:
        assert res_out is not None
        return q, out_sf, res_out
    return q, out_sf


def dequantize_mxfp6_reference(
    q: torch.Tensor,
    sf: torch.Tensor,
    *,
    hidden_size: int | None = None,
    scale_layout: str = "linear",
) -> torch.Tensor:
    """Dequantize packed MXFP6 E3M2 ``(q, sf)`` to FP32 with ``ue8m0 == 0`` as ``0.0``."""
    if q.ndim != 2:
        raise ValueError(f"q must be rank-2 [M, 3*N//4], got {tuple(q.shape)}")
    m = int(q.shape[0])
    packed_cols = int(q.shape[1])
    if packed_cols % 3 != 0:
        raise ValueError(f"q packed columns must be divisible by 3, got {packed_cols}")
    inferred_n = (packed_cols // 3) * 4
    n = _validate_hidden_size(inferred_n if hidden_size is None else hidden_size)
    if mxfp6_packed_cols(n) != packed_cols:
        raise ValueError(
            f"q packed columns ({packed_cols}) do not match hidden_size ({n})"
        )
    layout = _validate_scale_layout(scale_layout)
    groups = n // MXFP6_BLOCK_SIZE
    if m == 0:
        return torch.empty((0, n), dtype=torch.float32, device=q.device)

    sf_u8 = sf.view(torch.uint8)
    if layout == "swizzled":
        _validate_swizzled_scale_tensor(sf_u8, num_rows=m, hidden_size=n)
        sf_u8 = unswizzle_mxfp6_scales(sf_u8, m, groups)
    elif tuple(sf_u8.shape) != (m, groups):
        raise ValueError(
            f"sf linear shape must be {(m, groups)}, got {tuple(sf_u8.shape)}"
        )

    codes = unpack_fp6_packed_tensor(q, n).to(torch.long)
    lut = torch.tensor(_E3M2_DECODE_VALUES, dtype=torch.float32, device=q.device)
    vals = lut[codes].reshape(m, groups, MXFP6_BLOCK_SIZE)
    scale_bits = sf_u8.to(torch.int32) << 23
    scale_f32 = torch.where(
        sf_u8 == 0,
        torch.zeros_like(scale_bits, dtype=torch.float32),
        scale_bits.view(torch.float32),
    )
    return (vals * scale_f32.unsqueeze(-1)).reshape(m, n)


__all__ = [
    "dequantize_mxfp6_reference",
    "fused_layer_norm_quant_mxfp6_reference",
]
