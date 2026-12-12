# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Isolated pure-PyTorch reference oracles for SM120 SageAttention2++ diffusion attention.

Kept in a separate leaf module (excluded from kernel ``__all__`` and
``callable_sources``) so edits to reference oracles never invalidate compiled
CuTe-DSL cache keys.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_STAGE_ROWS = 32
_INT8_MAX = 127.0
_FP8_E4M3_MAX = 448.0
_P_FP8_SCALE = 4.0


def sdpa_fp32_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    key_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 non-causal bidirectional attention reference for ``[B, S, H, D]`` tensors."""
    bsz, seq_q, h_q, head_dim = q.shape
    _, seq_k, h_kv, _ = k.shape
    scale = (
        (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
    )
    if bsz == 0 or seq_q == 0:
        return torch.empty((bsz, seq_q, h_q, head_dim), dtype=q.dtype, device=q.device)
    if seq_k == 0:
        return torch.zeros((bsz, seq_q, h_q, head_dim), dtype=q.dtype, device=q.device)

    qf = q.permute(0, 2, 1, 3).to(torch.float32)  # [B, H_q, S_q, D]
    kf = k.permute(0, 2, 1, 3).to(torch.float32)  # [B, H_kv, S_k, D]
    vf = v.permute(0, 2, 1, 3).to(torch.float32)  # [B, H_kv, S_k, D]
    if h_q != h_kv:
        rep = h_q // h_kv
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if key_valid is not None:
        mask = key_valid.to(torch.bool)[:, None, None, :]  # [B, 1, 1, S_k]
        scores = scores.masked_fill(~mask, float("-inf"))
        all_masked = ~mask.any(dim=-1, keepdim=True)
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    else:
        probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf).permute(0, 2, 1, 3).contiguous()
    return out.to(q.dtype)


def sage2_diffusion_attn_quantized_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float | None = None,
    key_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-faithful algorithmic PyTorch oracle matching the SM120 SageAttention2++ pipeline.

    Models:
      1. Per-head K-mean and V-mean smoothing over valid keys.
      2. Per-row symmetric INT8 quantization of Q (``[-127, 127]``).
      3. Per-32-row block symmetric INT8 quantization of ``K - mu_k``.
      4. Per-channel (per-head-dim) E4M3 FP8 quantization of ``V - mu_v``.
      5. INT32-accumulated INT8 QK dot products -> FP32 softmax -> E4M3 P*4.0 ->
         FP16-accumulated per-32-row tile PV -> FP32 cross-tile O -> ``* s_v + mu_v``.
    """
    bsz, seq_q, h_q, head_dim = q.shape
    _, seq_k, h_kv, _ = k.shape
    scale = (
        (1.0 / math.sqrt(head_dim)) if softmax_scale is None else float(softmax_scale)
    )
    if bsz == 0 or seq_q == 0:
        return torch.empty((bsz, seq_q, h_q, head_dim), dtype=q.dtype, device=q.device)
    if seq_k == 0:
        return torch.zeros((bsz, seq_q, h_q, head_dim), dtype=q.dtype, device=q.device)

    qf = q.permute(0, 2, 1, 3).to(torch.float32)  # [B, H_q, S_q, D]
    kf = k.permute(0, 2, 1, 3).to(torch.float32)  # [B, H_kv, S_k, D]
    vf = v.permute(0, 2, 1, 3).to(torch.float32)  # [B, H_kv, S_k, D]

    # 1. Per-head K/V smoothing over valid keys.
    if key_valid is not None:
        valid_b = key_valid.to(torch.bool)  # [B, S_k]
        valid_f = valid_b[:, None, :, None].to(torch.float32)
        cnt = valid_f.sum(dim=2, keepdim=True)  # [B, 1, 1, 1]
        has_valid = cnt > 0
        safe_cnt = torch.where(has_valid, cnt, torch.ones_like(cnt))
        mu_k = (kf * valid_f).sum(dim=2, keepdim=True) / safe_cnt
        mu_v = (vf * valid_f).sum(dim=2, keepdim=True) / safe_cnt
        mu_k = torch.where(has_valid, mu_k, torch.zeros_like(mu_k))
        mu_v = torch.where(has_valid, mu_v, torch.zeros_like(mu_v))
        k_smooth = (kf - mu_k) * valid_f
        v_smooth = (vf - mu_v) * valid_f
    else:
        mu_k = kf.mean(dim=2, keepdim=True)
        mu_v = vf.mean(dim=2, keepdim=True)
        k_smooth = kf - mu_k
        v_smooth = vf - mu_v

    # Per-channel V scale (E4M3).
    amax_v = v_smooth.abs().amax(dim=2, keepdim=True)  # [B, H_kv, 1, D]
    s_v = torch.where(amax_v > 0.0, amax_v / _FP8_E4M3_MAX, torch.ones_like(amax_v))
    inv_s_v = torch.where(
        amax_v > 0.0, _FP8_E4M3_MAX / amax_v, torch.zeros_like(amax_v)
    )
    v_fp8 = (
        (v_smooth * inv_s_v)
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    v_dq = v_fp8.to(torch.float32)

    # Pad K and V along seq_k to multiple of 32.
    num_k_tiles = (seq_k + _STAGE_ROWS - 1) // _STAGE_ROWS
    seq_k_pad = num_k_tiles * _STAGE_ROWS
    pad_len = seq_k_pad - seq_k
    if pad_len > 0:
        k_smooth = F.pad(k_smooth, (0, 0, 0, pad_len))
        v_dq = F.pad(v_dq, (0, 0, 0, pad_len))

    # Per-32-row block INT8 quantization of K - mu_k.
    k_blocks = k_smooth.view(bsz, h_kv, num_k_tiles, _STAGE_ROWS, head_dim)
    amax_k = k_blocks.abs().amax(dim=(-2, -1), keepdim=True)
    s_k = torch.where(amax_k > 0.0, amax_k / _INT8_MAX, torch.ones_like(amax_k))
    inv_s_k = torch.where(amax_k > 0.0, _INT8_MAX / amax_k, torch.zeros_like(amax_k))
    k_i8 = torch.round(k_blocks * inv_s_k).clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)

    # Per-row INT8 quantization of Q.
    amax_q = qf.abs().amax(dim=-1, keepdim=True)  # [B, H_q, S_q, 1]
    s_q = torch.where(amax_q > 0.0, amax_q / _INT8_MAX, torch.ones_like(amax_q))
    inv_s_q = torch.where(amax_q > 0.0, _INT8_MAX / amax_q, torch.zeros_like(amax_q))
    q_i8 = torch.round(qf * inv_s_q).clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)

    if h_q != h_kv:
        rep = h_q // h_kv
        k_i8 = k_i8.repeat_interleave(rep, dim=1)
        s_k = s_k.repeat_interleave(rep, dim=1)
        v_dq = v_dq.repeat_interleave(rep, dim=1)
        s_v = s_v.repeat_interleave(rep, dim=1)
        mu_v = mu_v.repeat_interleave(rep, dim=1)

    # Tile-by-tile online softmax + per-tile FP16-acc PV matching Stage 2.
    q_f32 = q_i8.to(torch.float32)  # exact integers representable in float32
    o_acc = torch.zeros(
        (bsz, h_q, seq_q, head_dim), dtype=torch.float32, device=q.device
    )
    m_acc = torch.full(
        (bsz, h_q, seq_q, 1), float("-inf"), dtype=torch.float32, device=q.device
    )
    d_acc = torch.zeros((bsz, h_q, seq_q, 1), dtype=torch.float32, device=q.device)

    for t in range(num_k_tiles):
        kt = k_i8[:, :, t, :, :].to(torch.float32)  # [B, H_q, 32, D]
        st = torch.matmul(q_f32, kt.transpose(-2, -1))  # exact int32 dot product
        st = st * (s_q * s_k[:, :, t, :, :] * scale)

        # Mask out tail keys and key_valid == False.
        t_start = t * _STAGE_ROWS
        t_end = min(t_start + _STAGE_ROWS, seq_k)
        tile_mask = torch.zeros(
            (bsz, 1, 1, _STAGE_ROWS), dtype=torch.bool, device=q.device
        )
        if t_end > t_start:
            valid_len = t_end - t_start
            if key_valid is not None:
                tile_mask[:, 0, 0, :valid_len] = key_valid[:, t_start:t_end].to(
                    torch.bool
                )
            else:
                tile_mask[:, :, :, :valid_len] = True
        st = st.masked_fill(~tile_mask, float("-inf"))

        m_tile = st.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m_acc, m_tile)
        has_mass = torch.isfinite(m_new)
        rescale = torch.where(
            (m_new > m_acc) & torch.isfinite(m_acc),
            torch.exp(m_acc - m_new),
            torch.ones_like(m_new),
        )
        o_acc = o_acc * rescale
        d_acc = d_acc * rescale
        p_tile = torch.where(has_mass, torch.exp(st - m_new), torch.zeros_like(st))
        d_acc = d_acc + p_tile.sum(dim=-1, keepdim=True)
        m_acc = m_new

        p_fp8 = (
            (p_tile * _P_FP8_SCALE).clamp(0.0, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        )
        vt = v_dq[:, :, t_start : t_start + _STAGE_ROWS, :]  # [B, H_q, 32, D]
        pv_f16 = (
            torch.matmul(p_fp8.to(torch.float32), vt)
            .to(torch.float16)
            .to(torch.float32)
        )
        o_acc = o_acc + pv_f16

    has_finite = (d_acc > 0.0) & torch.isfinite(m_acc)
    inv_d = torch.where(
        has_finite,
        (1.0 / _P_FP8_SCALE) / d_acc.clamp(min=1e-38),
        torch.zeros_like(d_acc),
    )
    out = torch.where(has_finite, o_acc * inv_d * s_v + mu_v, torch.zeros_like(o_acc))
    return out.permute(0, 2, 1, 3).contiguous().to(q.dtype)


__all__ = [
    "sage2_diffusion_attn_quantized_reference",
    "sdpa_fp32_reference",
]
