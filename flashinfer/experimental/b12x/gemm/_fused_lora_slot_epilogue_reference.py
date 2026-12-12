"""Independent FP32 reference oracle for fused dynamic LoRA slot epilogue."""

from __future__ import annotations

import torch

SUPPORTED_RANKS: tuple[int, ...] = (4, 8, 16, 32, 64)
MAX_FEATURES: int = 65536
MAX_SLOTS: int = 1024
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)


def fused_lora_slot_epilogue_reference(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_indices: torch.Tensor,
    lora_scales: torch.Tensor,
) -> torch.Tensor:
    """Compute y = base_out + scale * ((x @ A[slot].T) @ B[slot]) in FP32.

    Rows whose slot index falls outside ``[0, num_slots)`` or whose scale is
    exact ``0.0`` preserve ``base_out`` bit-for-bit without reading ``x``,
    ``lora_a``, or ``lora_b`` (preventing ``0.0 * NaN`` contamination from
    uninitialized or swapping adapter slots).
    """
    if base_out.ndim != 2:
        raise ValueError(f"base_out must be rank-2 [M, N], got {tuple(base_out.shape)}")
    if base_out.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"base_out dtype must be BF16 or FP16, got {base_out.dtype}")
    rows, out_features = base_out.shape
    if x.ndim != 2 or x.shape[0] != rows:
        raise ValueError(
            f"x must have shape [M, K] matching base_out rows {rows}, got {tuple(x.shape)}"
        )
    in_features = x.shape[1]
    if lora_a.ndim != 3 or lora_b.ndim != 3:
        raise ValueError(
            f"lora_a and lora_b must be rank-3, got {tuple(lora_a.shape)} and {tuple(lora_b.shape)}"
        )
    num_slots, rank, a_in = lora_a.shape
    b_slots, b_rank, b_out = lora_b.shape
    if (
        a_in != in_features
        or b_slots != num_slots
        or b_rank != rank
        or b_out != out_features
    ):
        raise ValueError(
            "lora_a [S, R, K] and lora_b [S, R, N] shapes must match x [M, K] and base_out [M, N]"
        )
    if rank not in SUPPORTED_RANKS:
        raise ValueError(f"rank must be one of {SUPPORTED_RANKS}, got {rank}")
    if not 1 <= num_slots <= MAX_SLOTS:
        raise ValueError(f"num_slots must be in [1, {MAX_SLOTS}], got {num_slots}")
    if not 1 <= in_features <= MAX_FEATURES or not 1 <= out_features <= MAX_FEATURES:
        raise ValueError(f"in_features and out_features must be in [1, {MAX_FEATURES}]")
    if (
        x.dtype != base_out.dtype
        or lora_a.dtype != base_out.dtype
        or lora_b.dtype != base_out.dtype
    ):
        raise TypeError("base_out, x, lora_a, and lora_b must share the same dtype")
    if slot_indices.ndim != 1 or slot_indices.dtype != torch.int32:
        raise ValueError("slot_indices must be a rank-1 int32 tensor")
    if lora_scales.ndim != 1 or lora_scales.dtype != torch.float32:
        raise ValueError("lora_scales must be a rank-1 float32 tensor")

    if rows == 0:
        if slot_indices.shape[0] not in (0, 1) or lora_scales.shape[0] not in (0, 1):
            raise ValueError(
                "slot_indices and lora_scales must have length 0 or 1 when rows == 0"
            )
        return torch.empty_like(base_out)

    if slot_indices.shape[0] not in (1, rows):
        raise ValueError(
            f"slot_indices must have length 1 or {rows}, got {slot_indices.shape[0]}"
        )
    if lora_scales.shape[0] not in (1, rows):
        raise ValueError(
            f"lora_scales must have length 1 or {rows}, got {lora_scales.shape[0]}"
        )

    out = base_out.clone()
    slots = (
        slot_indices.expand(rows) if slot_indices.shape[0] == 1 else slot_indices
    ).to(torch.int64)
    scales = (
        lora_scales.expand(rows) if lora_scales.shape[0] == 1 else lora_scales
    ).to(torch.float32)

    active_mask = (slots >= 0) & (slots < num_slots) & (scales != 0.0)
    active_rows = torch.nonzero(active_mask, as_tuple=False).flatten()
    if active_rows.numel() == 0:
        return out

    x_f32 = x.index_select(0, active_rows).to(torch.float32)
    base_f32 = base_out.index_select(0, active_rows).to(torch.float32)
    active_slots = slots.index_select(0, active_rows)
    active_scales = scales.index_select(0, active_rows).unsqueeze(1)

    a_sel = lora_a.index_select(0, active_slots).to(torch.float32)  # [A, R, K]
    b_sel = lora_b.index_select(0, active_slots).to(torch.float32)  # [A, R, N]
    # h = scale * (x @ A^T): [A, 1, K] @ [A, K, R] -> [A, R]
    h = torch.bmm(x_f32.unsqueeze(1), a_sel.transpose(1, 2)).squeeze(1) * active_scales
    # delta = h @ B: [A, 1, R] @ [A, R, N] -> [A, N]
    delta = torch.bmm(h.unsqueeze(1), b_sel).squeeze(1)
    updated = (base_f32 + delta).to(base_out.dtype)
    out.index_copy_(0, active_rows, updated)
    return out


__all__ = [
    "MAX_FEATURES",
    "MAX_SLOTS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_RANKS",
    "fused_lora_slot_epilogue_reference",
]
