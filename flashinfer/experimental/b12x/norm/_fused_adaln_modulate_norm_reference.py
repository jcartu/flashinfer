# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-PyTorch FP32 reference oracle for ``b12x.norm._fused_adaln_modulate_norm``.

Kept in a sibling module outside the CuTe kernel file so test-oracle edits do not
invalidate ``b12x`` ``SourceDependencies`` disk-cache fingerprints.
"""

from __future__ import annotations

import torch

from b12x.norm._fused_adaln_modulate_norm import (
    SUPPORTED_GATE_ACTIVATIONS,
    SUPPORTED_NORM_TYPES,
    _check_tensor_layout,
    _infer_batch_and_seq,
    _require_eps,
    _resolve_modulation_tensor,
)


def _broadcast_mod_to_3d(
    tensor: torch.Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    f32 = tensor.float()
    if f32.ndim == 1:
        return f32.view(1, 1, hidden_size).expand(batch_size, seq_len, hidden_size)
    if f32.ndim == 2:
        return f32.unsqueeze(1).expand(batch_size, seq_len, hidden_size)
    return f32.expand(batch_size, seq_len, hidden_size)


def fused_adaln_modulate_norm_reference(
    x: torch.Tensor,
    *,
    norm_type: str = "layernorm",
    weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    gate_activation: str = "none",
    eps: float = 1e-6,
    tokens_per_batch: int | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated -> BF16 PyTorch reference (CPU and GPU)."""
    if type(norm_type) is not str or norm_type not in SUPPORTED_NORM_TYPES:
        raise ValueError(
            f"norm_type must be one of {SUPPORTED_NORM_TYPES}, got {norm_type!r}"
        )
    if (
        type(gate_activation) is not str
        or gate_activation not in SUPPORTED_GATE_ACTIVATIONS
    ):
        raise ValueError(
            f"gate_activation must be one of {SUPPORTED_GATE_ACTIVATIONS}, "
            f"got {gate_activation!r}"
        )
    eps_f = _require_eps(eps)
    if (residual is None) != (gate is None):
        raise ValueError(
            "residual and gate must be provided together (both None or both tensors)"
        )

    batch_size, seq_len, total_tokens, hidden_size = _infer_batch_and_seq(
        x,
        scale=scale,
        shift=shift,
        gate=gate,
        tokens_per_batch=tokens_per_batch,
    )
    device = x.device
    if x.dtype != torch.bfloat16:
        raise ValueError(f"x must have dtype torch.bfloat16, got {x.dtype}")
    if weight is not None:
        if weight.ndim != 1 or weight.shape != (hidden_size,):
            raise ValueError(
                f"weight must have shape ({hidden_size},), got {tuple(weight.shape)}"
            )
        _check_tensor_layout(
            "weight", weight, device=device, dtypes=(torch.bfloat16, torch.float32)
        )
    if residual is not None:
        if residual.shape != x.shape:
            raise ValueError(
                f"residual shape {tuple(residual.shape)} must match x shape {tuple(x.shape)}"
            )
        _check_tensor_layout(
            "residual", residual, device=device, dtypes=(torch.bfloat16,)
        )

    _resolve_modulation_tensor(
        "scale",
        scale,
        batch_size=batch_size,
        hidden_size=hidden_size,
        device=device,
    )
    _resolve_modulation_tensor(
        "shift",
        shift,
        batch_size=batch_size,
        hidden_size=hidden_size,
        device=device,
    )
    _resolve_modulation_tensor(
        "gate",
        gate,
        batch_size=batch_size,
        hidden_size=hidden_size,
        device=device,
    )

    if total_tokens == 0:
        return torch.empty(x.shape, dtype=torch.bfloat16, device=device)

    x_3d = x.reshape(batch_size, seq_len, hidden_size).float()
    if norm_type == "layernorm":
        mean = x_3d.mean(dim=-1, keepdim=True)
        centered = x_3d - mean
        var = (centered * centered).mean(dim=-1, keepdim=True)
        y = centered * torch.rsqrt(var + eps_f)
    else:
        mean_sq = (x_3d * x_3d).mean(dim=-1, keepdim=True)
        y = x_3d * torch.rsqrt(mean_sq + eps_f)

    if weight is not None:
        y = y * weight.float().view(1, 1, hidden_size)

    sc_3d = _broadcast_mod_to_3d(
        scale, batch_size=batch_size, seq_len=seq_len, hidden_size=hidden_size
    )
    sh_3d = _broadcast_mod_to_3d(
        shift, batch_size=batch_size, seq_len=seq_len, hidden_size=hidden_size
    )
    if sc_3d is not None:
        y = y * (1.0 + sc_3d)
    if sh_3d is not None:
        y = y + sh_3d

    if residual is not None:
        assert gate is not None
        gt_3d = _broadcast_mod_to_3d(
            gate, batch_size=batch_size, seq_len=seq_len, hidden_size=hidden_size
        )
        assert gt_3d is not None
        if gate_activation == "tanh":
            gt_3d = torch.tanh(gt_3d)
        y = residual.reshape(batch_size, seq_len, hidden_size).float() + gt_3d * y

    return y.to(torch.bfloat16).reshape(x.shape).contiguous()


__all__ = [
    "fused_adaln_modulate_norm_reference",
]
