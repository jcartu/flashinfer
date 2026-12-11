# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-PyTorch reference and scale-swizzle helpers for FusedRmsNormMxfp6Kernel.

Kept in a sibling module so edits to reference or verification helpers do not
invalidate the CuTe-DSL source fingerprint disk cache of
``_fused_rmsnorm_mxfp6.py``.
"""

from __future__ import annotations

import torch

from b12x._lib.intrinsics.math import align_up
from b12x.quantization.mxfp6._fused_rmsnorm_mxfp6 import (
    FusedRmsNormMxfp6Outputs,
    _FMT_MAX,
    _GS_NUMERATOR,
    _SF_VEC_SIZE,
    _TILE_M,
    _require_bool,
    _require_float,
    _require_fmt,
    _require_int,
)


def _fp6_pos_lut_cpu(fmt: str) -> torch.Tensor:
    """32 positive (code 0..31) FP6 magnitudes on CPU."""
    vals = []
    if fmt == "e3m2":
        for bits in range(32):
            exp = (bits >> 2) & 0x7
            mant = bits & 0x3
            if exp == 0:
                vals.append((2.0 ** (1 - 3)) * (mant / 4.0))
            else:
                vals.append((2.0 ** (exp - 3)) * (1.0 + mant / 4.0))
    else:
        for bits in range(32):
            exp = (bits >> 3) & 0x3
            mant = bits & 0x7
            if exp == 0:
                vals.append((2.0 ** (1 - 1)) * (mant / 8.0))
            else:
                vals.append((2.0 ** (exp - 1)) * (1.0 + mant / 8.0))
    return torch.tensor(vals, dtype=torch.float32)


def _encode_fp6_f32_vectorized(x_f32: torch.Tensor, fmt: str) -> torch.Tensor:
    """Vectorized IEEE round-to-nearest-even satfinite FP6 code encoder.

    Matches SM120 ``cvt.rn.satfinite.{e3m2,e2m3}x2.f32`` bit-for-bit on finite
    float32 inputs, including sign-bit preservation on negative zero and
    round-half-to-even tie breaking.
    """
    fmt_max = float(_FMT_MAX[fmt])
    lut = _fp6_pos_lut_cpu(fmt).to(device=x_f32.device)
    bits_u32 = x_f32.contiguous().view(torch.int32)
    sign_bit = ((bits_u32 >> 31) & 1).to(torch.uint8) << 5
    mag = x_f32.abs().clamp(max=fmt_max)
    # 31 midpoints between consecutive positive FP6 values (strictly increasing).
    mids = 0.5 * (lut[:-1] + lut[1:])
    # Count how many midpoints mag strictly exceeds -> base index in [0..31].
    gt_count = (mag.unsqueeze(-1) > mids).sum(dim=-1)
    # Exact tie with mids[idx]: round-to-even chooses the even code.
    # For midpoint between code k and k+1:
    # - if k is odd, k+1 is even -> bump index from k to k+1
    # - if k is even, k is even -> keep k
    is_tie = mag.unsqueeze(-1) == mids
    odd_lower = (torch.arange(31, device=x_f32.device) & 1) == 1
    bump = (is_tie & odd_lower).any(dim=-1).to(gt_count.dtype)
    mag_code = (gt_count + bump).to(torch.uint8)
    return sign_bit | mag_code


def _ue8m0_exact_torch(
    block_max: torch.Tensor,
    gs_quant: torch.Tensor,
    fmt_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized bit-exact match for ``fp6_block_ue8m0_exact`` + ``ue8m0_output_scale_exact``."""
    t = (block_max.to(torch.float32) * gs_quant.to(torch.float32)).to(torch.float32)
    # Double division cast to f32 is provably equal to IEEE div.rn.f32.
    ratio = (t.double() / float(fmt_max)).to(torch.float32)
    ratio_bits = ratio.contiguous().view(torch.int32)
    expf = (ratio_bits & 0x7F800000) >> 23
    mant = ratio_bits & 0x007FFFFF
    raw = expf + (mant != 0).to(torch.int32)
    ue = raw.clamp(0, 255)
    ue = torch.where(ratio <= 0.0, torch.zeros_like(ue), ue)
    ue = torch.where(gs_quant == 0.0, torch.zeros_like(ue), ue)

    ef = (254 - ue).clamp(0, 255)
    powf = (ef << 23).to(torch.int32).view(torch.float32)
    inv_scale = torch.where(
        ue == 0,
        torch.zeros_like(powf),
        powf * gs_quant.to(torch.float32),
    )
    return ue.to(torch.uint8), inv_scale


def swizzle_mxfp6_scales_flat(scales_row_major: torch.Tensor) -> torch.Tensor:
    """Swizzle row-major ``(M, K // 32)`` UE8M0 bytes into flat blockscaled SFA layout."""
    if scales_row_major.ndim != 2 or scales_row_major.dtype != torch.uint8:
        raise ValueError("scales_row_major must be 2D uint8 (M, K // 32)")
    m, num_blocks = int(scales_row_major.shape[0]), int(scales_row_major.shape[1])
    rows_pad = align_up(m, _TILE_M)
    cols_pad = align_up(num_blocks, 4)
    padded = torch.zeros(
        (rows_pad, cols_pad), dtype=torch.uint8, device=scales_row_major.device
    )
    padded[:m, :num_blocks] = scales_row_major
    return (
        padded.view(rows_pad // 128, 4, 32, cols_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )


def fused_rmsnorm_mxfp6_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    fmt: str = "e3m2",
    residual: torch.Tensor | None = None,
    per_row_gs: bool = True,
    global_scale: torch.Tensor | None = None,
    w_gscale: torch.Tensor | None = None,
    pad_rows: bool = True,
) -> FusedRmsNormMxfp6Outputs:
    """Pure-PyTorch reference matching :class:`FusedRmsNormMxfp6Kernel` bit-for-bit."""
    fmt = _require_fmt(fmt)
    per_row_gs = _require_bool(per_row_gs, "per_row_gs")
    pad_rows = _require_bool(pad_rows, "pad_rows")
    _require_float(eps, "eps", min_value=0.0)
    if per_row_gs and global_scale is not None:
        raise ValueError("global_scale must be None when per_row_gs=True")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (M, K), got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    _require_int(k, "hidden_size", min_value=_SF_VEC_SIZE, multiple_of=_SF_VEC_SIZE)

    if residual is not None:
        h_bf16 = (x.to(torch.float32) + residual.to(torch.float32)).to(torch.bfloat16)
        residual_out: torch.Tensor | None = h_bf16
    else:
        h_bf16 = x.to(torch.bfloat16)
        residual_out = None

    h64 = h_bf16.to(torch.float64)
    mean_sq64 = h64.square().mean(dim=-1, keepdim=True)
    inv_rms64 = 1.0 / torch.sqrt(mean_sq64 + float(eps))
    normed = (
        (h64 * inv_rms64 * weight.to(torch.float64).unsqueeze(0))
        .to(torch.float32)
        .to(torch.bfloat16)
    )

    num_blocks = k // _SF_VEC_SIZE
    if per_row_gs:
        amax_r = normed.abs().amax(dim=1, keepdim=True).to(torch.float32)
        gs_r = (
            float(_GS_NUMERATOR[fmt]) / amax_r.clamp_min(1e-6).to(torch.float64)
        ).to(torch.float32)
        inv_gs_out: torch.Tensor | None = (
            (1.0 / gs_r.to(torch.float64)).to(torch.float32).to(torch.bfloat16).view(m)
        )
        q_in = (normed.to(torch.float32) * gs_r).to(torch.bfloat16).to(torch.float32)
        gs_quant = torch.ones((1, 1), dtype=torch.float32, device=x.device)
    else:
        inv_gs_out = None
        q_in = normed.to(torch.float32)
        if global_scale is not None:
            gs_quant = global_scale.reshape(1, 1).to(torch.float32)
        else:
            gs_quant = torch.ones((1, 1), dtype=torch.float32, device=x.device)

    alpha_out: torch.Tensor | None
    if w_gscale is not None:
        prod = (gs_quant.reshape(1) * w_gscale.reshape(1).to(torch.float32)).to(
            torch.float64
        )
        alpha_out = (1.0 / prod).to(torch.float32)
    else:
        alpha_out = None

    blocks = q_in.view(m, num_blocks, _SF_VEC_SIZE)
    block_max = blocks.abs().amax(dim=-1)
    ue, inv_scale = _ue8m0_exact_torch(block_max, gs_quant, float(_FMT_MAX[fmt]))
    scaled = blocks * inv_scale.unsqueeze(-1)
    codes_raw = _encode_fp6_f32_vectorized(scaled, fmt).view(m, k)
    zero_mask = (
        (inv_scale == 0.0)
        .unsqueeze(-1)
        .expand(m, num_blocks, _SF_VEC_SIZE)
        .reshape(m, k)
    )
    codes_raw = torch.where(zero_mask, torch.zeros_like(codes_raw), codes_raw)

    if pad_rows:
        rows_pad = align_up(m, _TILE_M)
        codes = torch.zeros((rows_pad, k), dtype=torch.uint8, device=x.device)
        codes[:m] = codes_raw
    else:
        codes = codes_raw.contiguous()

    scales = swizzle_mxfp6_scales_flat(ue)
    return FusedRmsNormMxfp6Outputs(
        codes=codes,
        scales=scales,
        normed_out=normed,
        residual_out=residual_out,
        alpha_out=alpha_out,
        inv_gs_out=inv_gs_out,
    )


__all__ = [
    "_encode_fp6_f32_vectorized",
    "_fp6_pos_lut_cpu",
    "_ue8m0_exact_torch",
    "fused_rmsnorm_mxfp6_reference",
    "swizzle_mxfp6_scales_flat",
]
