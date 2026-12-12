# SPDX-License-Identifier: Apache-2.0
"""Dense numerical oracles, independent of the compiled kernel and its cache."""

import torch


def _nearest(x, levels):
    mid = (levels[:-1] + levels[1:]) * 0.5
    index = torch.bucketize(x.contiguous(), mid)
    # bucketize returns the lower level on a tie. Advance odd lower codes.
    index += ((index % 2 == 1) & (x == mid[index.clamp_max(mid.numel() - 1)])).long()
    return levels[index]


def nvfp4_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """Round rows to E2M1 with FP outer and E4M3 inner scales, ties to even."""
    if x.shape[-1] % 16:
        raise ValueError("NVFP4 requires groups of 16 channels")
    if not x.numel():
        return torch.empty_like(x)
    blocks = x.unflatten(-1, (-1, 16))
    peak = blocks.abs().amax(-1, keepdim=True)
    # Use a device tensor divisor so CUDA executes IEEE division rather than
    # PyTorch's CPU-scalar reciprocal multiplication, matching the kernel.
    outer = peak.amax(-2, keepdim=True) / x.new_tensor(2688)
    outer = torch.where(outer > 0, outer, 1)
    scales = peak / (outer * 6)
    if x.dtype == torch.float64:
        # Avoid double rounding through float32 near E4M3 midpoints.
        codes = torch.arange(127, device=x.device, dtype=torch.uint8)
        inner = _nearest(scales, codes.view(torch.float8_e4m3fn).double())
    else:
        inner = scales.to(torch.float8_e4m3fn).to(x.dtype)
    unit = outer * inner
    ratio = blocks.abs() / torch.where(unit > 0, unit, 1)
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    return (_nearest(ratio, levels).copysign(blocks) * unit).flatten(-2)


def sage3_reference(
    q, k, v, *, key_valid=None, softmax_scale=None, dtype=torch.float64, bf16_pv=False
):
    """Dense FP64/FP32 attention after QK roundtrip, optionally rounding PV tiles."""
    if not q.numel() or not k.numel():
        return torch.zeros_like(q, dtype=dtype)
    q, k, v = (x.transpose(1, 2).to(dtype) for x in (q, k, v))
    if key_valid is None:
        valid = torch.ones(
            (k.size(0), 1, k.size(2), 1), dtype=torch.bool, device=k.device
        )
    else:
        valid = key_valid[:, None, :, None].bool()
    k = k.masked_fill(~valid, 0)
    mean = k.sum(2, keepdim=True) / valid.sum(2, keepdim=True).clamp_min(1)
    k = nvfp4_roundtrip((k - mean).masked_fill(~valid, 0))
    v = v.masked_fill(~valid, 0)
    group = q.size(1) // k.size(1)
    if group != 1:
        k, v = (x.repeat_interleave(group, dim=1) for x in (k, v))
    scale = q.size(-1) ** -0.5 if softmax_scale is None else softmax_scale
    logits = (nvfp4_roundtrip(q) @ k.transpose(-1, -2)) * scale
    logits.masked_fill_(~valid.transpose(-1, -2), -torch.inf)
    if not bf16_pv:
        prob = torch.softmax(logits, -1).masked_fill(~valid.transpose(-1, -2), 0)
    else:
        # Express each tile's rounded probabilities in the final maximum's
        # frame. The denominator uses unrounded probabilities throughout.
        tiles = logits.split(32, -1)
        prefix = torch.stack([t.amax(-1) for t in tiles]).cummax(0).values.unsqueeze(-1)
        maximum = prefix[-1].masked_fill(prefix[-1].isneginf(), 0)
        weights = []
        for tile, peak in zip(tiles, prefix, strict=True):
            shift = peak.masked_fill(peak.isneginf(), 0)
            local = (tile - shift).exp().bfloat16().to(dtype)
            weights.append(local * (peak - maximum).exp())
        prob = torch.cat(weights, -1) / (logits - maximum).exp().sum(
            -1, keepdim=True
        ).clamp_min(1)
    return (prob @ v).transpose(1, 2)
