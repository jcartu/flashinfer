# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch reference and vectorized dequantizer for ``FusedActMxfp6Kernel``.

Kept in a dedicated leaf module so ``callable_sources(FusedActMxfp6Kernel, ...)``
tracks only runtime kernel sources and excludes test/benchmark reference code.
"""

from __future__ import annotations

import functools

import torch

from b12x._lib.fp6 import (
    _decode_fp6_e3m2,
    expand_mxfp6_packed_to_bytes,
    pack_fp6_codes_tensor,
    unswizzle_mxfp6_scales,
)
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.quantization._fused_act_mxfp6 import (
    GATED_ACTIVATIONS,
    GELU_TANH_COEFF,
    GELU_TANH_SATURATION_BOUND,
    GELU_TANH_SQRT_2_OVER_PI,
    MXFP6_BLOCK_SIZE,
    MXFP6_E3M2_MAX,
    SUPPORTED_ACTIVATIONS,
    SUPPORTED_GATE_LAYOUTS,
    SUPPORTED_INPUT_DTYPES,
    SUPPORTED_SCALE_LAYOUTS,
    _INT32_MAX,
    _require_strict_int,
    mxfp6_output_shapes,
)


@functools.lru_cache(maxsize=1)
def _e3m2_positive_tables_cpu() -> tuple[torch.Tensor, torch.Tensor]:
    """Return sorted 32 non-negative FP6 E3M2 values and full 64-entry decode LUT."""
    pos_vals = torch.tensor(
        [_decode_fp6_e3m2(code) for code in range(32)],
        dtype=torch.float32,
        device="cpu",
    )
    full_lut = torch.tensor(
        [_decode_fp6_e3m2(code) for code in range(64)],
        dtype=torch.float32,
        device="cpu",
    )
    return pos_vals, full_lut


def _gelu_tanh_reference_f32(x: torch.Tensor) -> torch.Tensor:
    """Overflow-safe FP32 tanh-approx GELU matching ``FusedActMxfp6Kernel``."""
    x_safe = x.clamp(-GELU_TANH_SATURATION_BOUND, GELU_TANH_SATURATION_BOUND)
    u = GELU_TANH_SQRT_2_OVER_PI * (x_safe + GELU_TANH_COEFF * x_safe * x_safe * x_safe)
    mid = x * torch.sigmoid(2.0 * u)
    out = torch.where(x >= GELU_TANH_SATURATION_BOUND, x, mid)
    out = torch.where(x <= -GELU_TANH_SATURATION_BOUND, torch.zeros_like(out), out)
    return out


def _apply_activation_reference_f32(
    x: torch.Tensor,
    *,
    activation: str,
    gate_layout: str,
) -> torch.Tensor:
    xf = x.float()
    if activation in GATED_ACTIVATIONS:
        width = xf.shape[1] // 2
        if gate_layout == "w13":
            up, gate = xf[:, :width], xf[:, width:]
        else:
            gate, up = xf[:, :width], xf[:, width:]
        if activation == "silu_and_mul":
            return torch.nn.functional.silu(gate) * up
        return _gelu_tanh_reference_f32(gate) * up
    if activation == "gelu_tanh":
        return _gelu_tanh_reference_f32(xf)
    v = torch.clamp(xf, min=0.0)
    return v * v


def _ue8m0_exact_from_amax_f32(block_max: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch mirror of ``b12x._lib.fp6.fp6_block_ue8m0_exact`` (gs=1, max=28)."""
    ratio = block_max.float() / float(MXFP6_E3M2_MAX)
    bits = ratio.view(torch.int32)
    expf = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ue_i32 = expf + (mant != 0).to(torch.int32)
    ue_i32 = ue_i32.clamp(0, 255)
    ue_i32 = torch.where(ratio <= 0.0, torch.zeros_like(ue_i32), ue_i32)
    return ue_i32.to(torch.uint8)


def _encode_e3m2_rn_satfinite_codes(
    scaled: torch.Tensor, *, nonzero_mask: torch.Tensor
) -> torch.Tensor:
    """Vectorized round-to-nearest-even FP6 E3M2 encoder matching PTX ``cvt.rn.satfinite``."""
    pos_vals_cpu, _ = _e3m2_positive_tables_cpu()
    pos_vals = pos_vals_cpu.to(device=scaled.device)
    abs_clamped = scaled.abs().clamp(max=float(MXFP6_E3M2_MAX))
    midpoints = 0.5 * (pos_vals[:-1] + pos_vals[1:])
    idx_hi = torch.bucketize(abs_clamped.contiguous(), midpoints, right=False)
    idx_lo = torch.bucketize(abs_clamped.contiguous(), midpoints, right=True)
    # Exact tie occurs where idx_hi != idx_lo: round half to even (even code LSB).
    is_tie = idx_hi != idx_lo
    tie_even = torch.where((idx_hi & 1) == 0, idx_hi, idx_lo)
    mag_code = torch.where(is_tie, tie_even, idx_hi).to(torch.uint8)
    sign_bit = torch.signbit(scaled).to(torch.uint8) << 5
    codes = mag_code | sign_bit
    return torch.where(nonzero_mask, codes, torch.zeros_like(codes))


def fused_act_mxfp6_reference(
    x: torch.Tensor,
    *,
    activation: str = "silu_and_mul",
    gate_layout: str = "w13",
    scale_layout: str = "linear",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch CPU/GPU reference for ``fused_act_mxfp6``."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError(f"x must be a rank-2 tensor, got {type(x).__name__}")
    if x.dtype not in SUPPORTED_INPUT_DTYPES:
        raise ValueError(
            f"x must have dtype in {SUPPORTED_INPUT_DTYPES}, got {x.dtype}"
        )
    if type(activation) is not str or activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    if type(gate_layout) is not str or gate_layout not in SUPPORTED_GATE_LAYOUTS:
        raise ValueError(
            f"gate_layout must be one of {SUPPORTED_GATE_LAYOUTS}, got {gate_layout!r}"
        )
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, got {scale_layout!r}"
        )

    m = int(x.shape[0])
    in_cols = int(x.shape[1])
    if activation in GATED_ACTIVATIONS:
        if in_cols % 2 != 0:
            raise ValueError(
                f"gated activation {activation!r} requires even inner dim 2*I, got {in_cols}"
            )
        width = in_cols // 2
    else:
        width = in_cols

    packed_shape, scale_shape = mxfp6_output_shapes(m, width, scale_layout=scale_layout)
    if m == 0:
        return (
            torch.empty(packed_shape, dtype=torch.uint8, device=x.device),
            torch.empty(scale_shape, dtype=torch.uint8, device=x.device),
        )

    activated = _apply_activation_reference_f32(
        x, activation=activation, gate_layout=gate_layout
    )
    num_blocks = width // MXFP6_BLOCK_SIZE
    blocks = activated.reshape(m, num_blocks, MXFP6_BLOCK_SIZE)
    block_max = blocks.abs().amax(dim=-1)
    ue = _ue8m0_exact_from_amax_f32(block_max)

    ue_i32 = ue.to(torch.int32)
    inv_scale = torch.where(
        ue_i32 == 0,
        torch.zeros_like(block_max),
        torch.exp2((127 - ue_i32).to(torch.float32)),
    )
    scaled = blocks * inv_scale.unsqueeze(-1)
    nonzero_mask = (ue != 0).unsqueeze(-1).expand_as(blocks)
    codes = _encode_e3m2_rn_satfinite_codes(scaled, nonzero_mask=nonzero_mask)
    packed = pack_fp6_codes_tensor(codes.reshape(m, width)).contiguous()

    if scale_layout == "linear":
        scales = ue.contiguous()
    else:
        scales = swizzle_block_scale(ue.view(torch.float8_e8m0fnu)).view(torch.uint8)
    return packed, scales


def dequantize_mxfp6(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    intermediate_size: int,
    scale_layout: str = "linear",
) -> torch.Tensor:
    """Vectorized FP32 dequantizer for packed MXFP6 E3M2 codes and UE8M0 scales."""
    width = _require_strict_int(
        "intermediate_size",
        intermediate_size,
        min_value=MXFP6_BLOCK_SIZE,
        max_value=_INT32_MAX // 2,
    )
    if width % MXFP6_BLOCK_SIZE != 0:
        raise ValueError(
            f"intermediate_size must be divisible by {MXFP6_BLOCK_SIZE}, got {width}"
        )
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    m = int(packed.shape[0])
    if m == 0:
        return torch.empty((0, width), dtype=torch.float32, device=packed.device)
    num_blocks = width // MXFP6_BLOCK_SIZE
    codes = expand_mxfp6_packed_to_bytes(packed, width)
    _, full_lut_cpu = _e3m2_positive_tables_cpu()
    lut = full_lut_cpu.to(device=packed.device)
    vals = lut[codes.to(torch.int64)]

    scales_u8 = scales.view(torch.uint8)
    if scale_layout == "swizzled":
        scale_rows = unswizzle_mxfp6_scales(scales_u8, m, num_blocks)
    else:
        scale_rows = scales_u8.reshape(m, num_blocks)
    ue = scale_rows.to(torch.int32)
    block_scale = torch.where(
        ue == 0,
        torch.zeros((m, num_blocks), dtype=torch.float32, device=packed.device),
        torch.exp2((ue - 127).to(torch.float32)),
    )
    return vals * block_scale.repeat_interleave(MXFP6_BLOCK_SIZE, dim=1)


__all__ = [
    "dequantize_mxfp6",
    "fused_act_mxfp6_reference",
]
