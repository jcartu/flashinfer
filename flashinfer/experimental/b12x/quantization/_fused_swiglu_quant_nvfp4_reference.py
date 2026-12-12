# SPDX-License-Identifier: Apache-2.0
"""Torch oracle for the experimental gated NVFP4 quantizer."""

import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.reference import as_grouped_scale_view, swizzle_block_scale


def canonicalize_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Ignore the sign of zero, but no other sign bits, when comparing bytes."""
    lo = packed & 15
    hi = packed >> 4
    return torch.where(lo == 8, 0, lo) | (torch.where(hi == 8, 0, hi) << 4)


@torch.no_grad()
def fused_swiglu_quant_nvfp4_reference(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    activation: str = "swiglu",
    input_layout: str = "split",
    sf_layout: str = "mma",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize the unfused activation, then round scales and E2M1 codes."""
    if x.ndim != 2 or not x.shape[1] or x.shape[1] % 32:
        raise ValueError("x must have shape [M, 2*N] with N a positive multiple of 16")
    if input_layout == "split":
        gate, up = x.chunk(2, dim=1)
    elif input_layout == "interleaved":
        gate, up = x[:, ::2], x[:, 1::2]
    else:
        raise ValueError("input_layout must be 'split' or 'interleaved'")
    if activation == "swiglu":
        y = F.silu(gate)
    elif activation == "geglu":
        y = F.gelu(gate, approximate="tanh")
    else:
        raise ValueError("activation must be 'swiglu' or 'geglu'")
    m, n = gate.shape
    blocks = (y * up).float().reshape(m, n // 16, 16)
    # Keep both operands on device. CUDA tensor/scalar division can multiply
    # by a rounded reciprocal and move an E4M3 or E2M1 midpoint off its tie.
    one = blocks.new_tensor(1.0)
    scale = global_scale.reshape(()).clamp_min(0)
    amax = blocks.abs().amax(dim=-1)
    sf = (
        ((amax / blocks.new_tensor(6.0)) * scale).clamp_max(448).to(torch.float8_e4m3fn)
    )
    effective = sf.float() * (one / scale)
    inv = torch.where((scale == 0) | (effective == 0), 0.0, one / effective)
    values = (blocks * inv.unsqueeze(-1)).reshape(m, n)
    mag = values.abs()
    # At each midpoint choose the code whose least significant bit is zero.
    codes = (mag > 0.25).to(torch.uint8)
    for threshold in (0.75, 1.75, 3.5):
        codes += mag >= threshold
    for threshold in (1.25, 2.5, 5.0):
        codes += mag > threshold
    codes |= ((values < 0) & (codes != 0)).to(torch.uint8) << 3
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    if sf_layout == "mma":
        storage = swizzle_block_scale(sf.view(torch.uint8))
        sf = as_grouped_scale_view(storage.view(1, -1), m, n)
    elif sf_layout != "linear":
        raise ValueError("sf_layout must be 'linear' or 'mma'")
    return packed, sf
