# SPDX-License-Identifier: Apache-2.0
"""Materialized Torch oracle for the two NVFP4 attention products."""

import torch
from torch.nn.functional import pad


def _e2m1(x):
    # The even code wins exact midpoint ties, including both signed zeros.
    a = x.abs()
    code = (a > 0.25).long()
    code += a >= 0.75
    code += a > 1.25
    code += a >= 1.75
    code += a > 2.5
    code += a >= 3.5
    code += a > 5.0
    return code | (x.signbit().long() << 3)


def _roundtrip(x):
    blocks = x.float().unflatten(-1, (-1, 16))
    scale = blocks.abs().amax(-1, keepdim=True) / blocks.new_tensor(6.0)
    scale = scale.clamp_max(448).to(torch.float8_e4m3fn).float()
    codes = _e2m1(blocks / scale.clamp_min(2.0**-9))
    levels = blocks.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = levels[codes & 7]
    return (torch.where(codes >= 8, -values, values) * scale).flatten(-2)


@torch.no_grad()
def reference(q, k, v, *, key_valid=None):
    """Use global normalization and independently quantized 64-key tiles."""
    n = k.shape[-2]
    if not n or not q.numel():
        return torch.zeros_like(q)
    if key_valid is None:
        key_valid = torch.ones((k.shape[0], n), device=k.device, dtype=torch.bool)
    extra = (-n) % 64
    valid = pad(key_valid, (0, extra), value=False)[:, None, :]
    k, v = (
        pad(t.float(), (0, 0, 0, extra)).masked_fill(~valid[..., None], 0)
        for t in (k, v)
    )
    logits = (_roundtrip(q) @ _roundtrip(k).transpose(-1, -2)) * q.shape[-1] ** -0.5
    logits = logits.masked_fill(~valid.unsqueeze(-2), -torch.inf).unflatten(
        -1, (-1, 64)
    )
    peak = logits.amax(-1, keepdim=True)
    peak = torch.where(peak.isfinite(), peak, -1.0e30)
    prob = (logits - peak).exp()
    weight = (peak - peak.amax(-2, keepdim=True)).exp()
    denom = (prob * weight).sum((-2, -1)).clamp_min(1).unsqueeze(-1)
    p_range = prob.new_tensor(448.0 * 6.0)
    p = (_roundtrip(prob * p_range) * weight / p_range).flatten(-2)
    vt = _roundtrip(v.transpose(-1, -2))
    return ((p @ vt.transpose(-1, -2)) / denom).to(q.dtype)
