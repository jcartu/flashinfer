# SPDX-License-Identifier: Apache-2.0
"""Independent Torch reference for the experimental paged FP8 writer."""

import torch


def _rotate(x, weight, cos, sin, eps, is_neox):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight.float()
    if is_neox:
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)


@torch.no_grad()
def fused_qk_norm_rope_fp8_kv_write_reference(
    q,
    k,
    v,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    *,
    out_q,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps=1e-6,
    is_neox=True,
):
    """Write valid rows only, preserving padding, unmapped slots and scales."""
    valid = (positions >= 0) & (positions < cos_sin_cache.size(0))
    cos, sin = cos_sin_cache[positions[valid]].unsqueeze(1).chunk(2, dim=-1)
    out_q[valid] = _rotate(q[valid], q_weight, cos, sin, eps, is_neox).to(q.dtype)
    slots = slot_mapping[valid]
    page_size = k_cache.size(1)
    live = (slots >= 0) & (slots < k_cache.size(0) * page_size)
    slots = slots[live]
    page = slots // page_size
    offset = slots % page_size
    keys = _rotate(k[valid][live], k_weight, cos[live], sin[live], eps, is_neox)
    for x, cache, scale in (
        (keys, k_cache, k_scale),
        (v[valid][live].float(), v_cache, v_scale),
    ):
        if scale.ndim == 3:
            peak = x.abs().amax(dim=-1).clamp_min_(1e-6)
            divisor = peak / peak.new_tensor(448.0)
            scale[page, offset] = divisor
        else:
            divisor = scale
        payload = (x / divisor.unsqueeze(-1)).clamp_(-448, 448).to(torch.float8_e4m3fn)
        # Advanced indexing of FP8 tensors is not available on every backend.
        cache.view(torch.uint8)[page, offset] = payload.view(torch.uint8)
    return out_q
