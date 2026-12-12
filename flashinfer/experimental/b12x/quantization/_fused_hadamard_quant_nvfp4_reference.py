# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU/GPU PyTorch reference and dequantization oracles for fused Hadamard -> NVFP4.

Kept separate from ``_fused_hadamard_quant_nvfp4`` so edits to reference,
inverse-WHT, or dequantization helpers do not invalidate ``b12x`` disk
compile-cache keys.
"""

from __future__ import annotations

import math

import torch

from b12x._lib.intrinsics.constants import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    _FP4_MAG_LUT,
)
from b12x._lib.intrinsics.reference import (
    fp4_quantize_values_torch,
    swizzle_block_scale,
)
from b12x.quantization._fused_hadamard_quant_nvfp4 import (
    NVFP4_BLOCK_SIZE,
    NVFP4_K_TILE,
    NVFP4_ROW_TILE,
    SUPPORTED_OUT_DTYPES,
    SUPPORTED_SCALE_DTYPES,
    _require_dtype,
    _validate_block_size,
    _validate_eps,
    _validate_global_scale_float,
    _validate_hidden_size,
    _validate_scale_layout,
    _validate_swizzled_scale_tensor,
    nvfp4_packed_cols,
    nvfp4_scale_shape,
)

# Full 16-entry signed E2M1 decode LUT (nibbles 0..15).
_E2M1_DECODE_VALUES = tuple(_FP4_MAG_LUT) + tuple(-v for v in _FP4_MAG_LUT)


def walsh_hadamard_transform_reference(
    x: torch.Tensor, *, block_size: int
) -> torch.Tensor:
    """Exact normalized radix-2 Walsh-Hadamard Transform along the last dimension."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    b = _validate_block_size(block_size)
    if x.ndim < 1:
        raise ValueError(f"x must have rank >= 1, got shape {tuple(x.shape)}")
    n = int(x.shape[-1])
    if n % b != 0:
        raise ValueError(f"last dim ({n}) must be divisible by block_size ({b})")
    lead = x.shape[:-1]
    if x.numel() == 0:
        return torch.empty(x.shape, dtype=torch.float32, device=x.device)

    y = x.to(torch.float32).reshape(*lead, n // b, b)
    stages = int(round(math.log2(b)))
    for stage in range(stages):
        stride = 1 << stage
        y = y.reshape(*lead, n // b, b // (2 * stride), 2, stride)
        a = y[..., 0, :]
        c = y[..., 1, :]
        y = torch.stack((a + c, a - c), dim=-2).reshape(*lead, n // b, b)
    return (y * (1.0 / math.sqrt(float(b)))).reshape(*lead, n)


def _pack_e2m1_nibbles(quantized: torch.Tensor) -> torch.Tensor:
    mags = quantized.abs()
    codes = torch.zeros_like(quantized, dtype=torch.uint8)
    for code, mag in enumerate(_FP4_MAG_LUT):
        codes = torch.where(mags == mag, torch.full_like(codes, code), codes)
    sign_bit = (quantized < 0).to(torch.uint8) << 3
    nibbles = codes | sign_bit
    pairs = nibbles.reshape(quantized.shape[0], quantized.shape[1] // 2, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()


def _unswizzle_nvfp4_scales(
    sf_u8: torch.Tensor, rows: int, groups: int
) -> torch.Tensor:
    m_tiles = (rows + NVFP4_ROW_TILE - 1) // NVFP4_ROW_TILE
    k_tiles = (groups + NVFP4_K_TILE - 1) // NVFP4_K_TILE
    if sf_u8.ndim == 6:
        orig = (
            sf_u8.permute(5, 2, 1, 0, 4, 3)
            .contiguous()
            .reshape(1, m_tiles * NVFP4_ROW_TILE, k_tiles * NVFP4_K_TILE)
        )
        return orig[0, :rows, :groups].contiguous()
    sw = sf_u8.reshape(m_tiles, k_tiles, 32, 4, 4)
    orig = (
        sw.permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(m_tiles * NVFP4_ROW_TILE, k_tiles * NVFP4_K_TILE)
    )
    return orig[:rows, :groups].contiguous()


def _resolve_global_scale_ref(
    global_scale: torch.Tensor | float | None, device: torch.device
) -> torch.Tensor:
    if global_scale is None:
        return torch.tensor(1.0, dtype=torch.float32, device=device)
    if isinstance(global_scale, torch.Tensor):
        if global_scale.dtype is not torch.float32:
            raise TypeError(
                f"global_scale tensor must be float32, got {global_scale.dtype}"
            )
        if global_scale.ndim > 1 or int(global_scale.numel()) != 1:
            raise ValueError(
                f"global_scale tensor must have 1 element, got shape {tuple(global_scale.shape)}"
            )
        return global_scale.reshape(()).to(device=device, dtype=torch.float32)
    val = _validate_global_scale_float(global_scale)
    return torch.tensor(val, dtype=torch.float32, device=device)


def fused_hadamard_quant_nvfp4_reference(
    x: torch.Tensor,
    *,
    block_size: int = 64,
    residual: torch.Tensor | None = None,
    apply_rms_norm: bool = False,
    weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    global_scale: torch.Tensor | float | None = None,
    eps: float = 1.0e-6,
    out_dtype: torch.dtype = torch.uint8,
    scale_layout: str = "swizzled",
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    return_residual_out: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """FP32 reference oracle matching ``fused_hadamard_quant_nvfp4``."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M, N], got shape {tuple(x.shape)}")
    dtype = _require_dtype(x.dtype, "x.dtype")
    b = _validate_block_size(block_size)
    m, n = int(x.shape[0]), _validate_hidden_size(int(x.shape[1]), block_size=b)
    eps_f = _validate_eps(eps)
    layout = _validate_scale_layout(scale_layout)
    if out_dtype not in SUPPORTED_OUT_DTYPES:
        raise TypeError(
            f"out_dtype must be one of {SUPPORTED_OUT_DTYPES}, got {out_dtype!r}"
        )
    if scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise TypeError(
            f"scale_dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}"
        )
    if return_residual_out and residual is None:
        raise ValueError("return_residual_out=True requires residual")
    if weight is not None and not apply_rms_norm:
        raise ValueError("weight requires apply_rms_norm=True")

    gs = _resolve_global_scale_ref(global_scale, x.device)

    if m == 0:
        q0 = torch.empty((0, nvfp4_packed_cols(n)), dtype=out_dtype, device=x.device)
        sf0 = torch.empty(
            nvfp4_scale_shape(0, n, scale_layout=layout),
            dtype=scale_dtype,
            device=x.device,
        )
        if return_residual_out:
            return q0, sf0, torch.empty((0, n), dtype=dtype, device=x.device)
        return q0, sf0

    h = x.to(torch.float32)
    res_out: torch.Tensor | None = None
    if residual is not None:
        if tuple(residual.shape) != (m, n):
            raise ValueError(
                f"residual shape must be {(m, n)}, got {tuple(residual.shape)}"
            )
        h = h + residual.to(torch.float32)
        if return_residual_out:
            res_out = h.to(dtype)

    if apply_rms_norm:
        mean_sq = (h * h).mean(dim=-1, keepdim=True)
        rstd = 1.0 / torch.sqrt(mean_sq + eps_f)
        y = h * rstd
        if weight is not None:
            if tuple(weight.shape) != (n,):
                raise ValueError(
                    f"weight shape must be {(n,)}, got {tuple(weight.shape)}"
                )
            y = y * weight.to(torch.float32).unsqueeze(0)
    else:
        y = h

    if signs is not None:
        s_f32 = signs.to(torch.float32)
        if tuple(s_f32.shape) == (b,):
            s_f32 = s_f32.repeat(n // b)
        elif tuple(s_f32.shape) != (n,):
            raise ValueError(
                f"signs shape must be {(n,)} or {(b,)}, got {tuple(signs.shape)}"
            )
        y = y * s_f32.unsqueeze(0)

    y = walsh_hadamard_transform_reference(y, block_size=b)

    groups = n // NVFP4_BLOCK_SIZE
    blocked = y.reshape(m, groups, NVFP4_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1, keepdim=True)
    scale_f32 = torch.clamp(gs * (amax / FLOAT4_E2M1_MAX), max=FLOAT8_E4M3_MAX)
    scale_fp8 = scale_f32.to(torch.float8_e4m3fn)
    qscale = scale_fp8.to(torch.float32)
    val_scale = qscale / gs
    safe_div = torch.where(
        (qscale != 0.0) & (gs != 0.0),
        blocked / torch.where(val_scale != 0.0, val_scale, torch.ones_like(val_scale)),
        torch.zeros_like(blocked),
    )
    clipped = torch.clamp(safe_div, -FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX).reshape(m, n)
    quantized = fp4_quantize_values_torch(clipped)
    q_u8 = _pack_e2m1_nibbles(quantized)
    out_q = q_u8 if out_dtype is torch.uint8 else q_u8.view(out_dtype)

    sf_fp8_lin = scale_fp8.squeeze(-1).contiguous()
    if layout == "swizzled":
        sf_fp8 = swizzle_block_scale(sf_fp8_lin)
    else:
        sf_fp8 = sf_fp8_lin
    out_sf = sf_fp8 if scale_dtype is torch.float8_e4m3fn else sf_fp8.view(torch.uint8)
    if return_residual_out:
        assert res_out is not None
        return out_q, out_sf, res_out
    return out_q, out_sf


def dequantize_nvfp4_reference(
    q: torch.Tensor,
    sf: torch.Tensor,
    *,
    global_scale: torch.Tensor | float | None = None,
    scale_layout: str = "swizzled",
    invert_hadamard_block_size: int | None = None,
    signs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize packed NVFP4 ``(q, sf)`` to FP32, optionally applying inverse WHT + signs."""
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"q must be a torch.Tensor, got {type(q).__name__}")
    if not isinstance(sf, torch.Tensor):
        raise TypeError(f"sf must be a torch.Tensor, got {type(sf).__name__}")
    if q.device != sf.device:
        raise ValueError(f"q and sf must share device, got {q.device} vs {sf.device}")
    if q.dtype not in SUPPORTED_OUT_DTYPES:
        raise TypeError(f"q dtype must be one of {SUPPORTED_OUT_DTYPES}, got {q.dtype}")
    if sf.dtype not in SUPPORTED_SCALE_DTYPES:
        raise TypeError(
            f"sf dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {sf.dtype}"
        )
    if q.ndim != 2:
        raise ValueError(f"q must be rank-2 [M, N // 2], got {tuple(q.shape)}")
    m = int(q.shape[0])
    packed_cols = int(q.shape[1])
    n = _validate_hidden_size(packed_cols * 2, block_size=NVFP4_BLOCK_SIZE)
    layout = _validate_scale_layout(scale_layout)
    groups = n // NVFP4_BLOCK_SIZE
    gs = _resolve_global_scale_ref(global_scale, q.device)

    sf_u8 = sf.view(torch.uint8)
    if layout == "swizzled":
        _validate_swizzled_scale_tensor(sf_u8, num_rows=m, hidden_size=n)
    else:
        if not sf_u8.is_contiguous():
            raise ValueError("linear sf must be contiguous")
        if tuple(sf_u8.shape) != (m, groups):
            raise ValueError(
                f"linear sf shape must be {(m, groups)}, got {tuple(sf_u8.shape)}"
            )

    if invert_hadamard_block_size is not None:
        _validate_hidden_size(n, block_size=invert_hadamard_block_size)

    if m == 0:
        return torch.empty((0, n), dtype=torch.float32, device=q.device)

    if layout == "swizzled":
        sf_u8 = _unswizzle_nvfp4_scales(sf_u8, m, groups)

    q_u8 = q.view(torch.uint8)
    lo = (q_u8 & 0x0F).to(torch.long)
    hi = ((q_u8 >> 4) & 0x0F).to(torch.long)
    nibbles = torch.stack((lo, hi), dim=-1).reshape(m, groups, NVFP4_BLOCK_SIZE)
    lut = torch.tensor(_E2M1_DECODE_VALUES, dtype=torch.float32, device=q.device)
    vals = lut[nibbles]
    scale_f32 = sf_u8.view(torch.float8_e4m3fn).to(torch.float32) / gs
    out = (vals * scale_f32.unsqueeze(-1)).reshape(m, n)

    if invert_hadamard_block_size is not None:
        out = walsh_hadamard_transform_reference(
            out, block_size=invert_hadamard_block_size
        )
        if signs is not None:
            s_f32 = signs.to(device=out.device, dtype=torch.float32)
            if tuple(s_f32.shape) == (invert_hadamard_block_size,):
                s_f32 = s_f32.repeat(n // invert_hadamard_block_size)
            elif tuple(s_f32.shape) != (n,):
                raise ValueError(
                    f"signs shape must be {(n,)} or {(invert_hadamard_block_size,)}, "
                    f"got {tuple(signs.shape)}"
                )
            out = out * s_f32.unsqueeze(0)
    return out


__all__ = [
    "dequantize_nvfp4_reference",
    "fused_hadamard_quant_nvfp4_reference",
    "walsh_hadamard_transform_reference",
]
