# SPDX-License-Identifier: Apache-2.0
"""Public API and torch.library custom ops for SM120 multi-LoRA SGMV/BGMV."""

from __future__ import annotations

import operator

import torch

from b12x._lib.gating import has_cutlass_dsl
from b12x._lib.intrinsics.arch import get_sm_version
from b12x.preparation import Plan

from ._preparation import (
    _MAX_IN_FEATURES,
    _MAX_OUT_FEATURES,
    _MAX_RANK,
    _MAX_SLOT_STRIDE_BYTES,
    _MAX_SLOTS,
    _MAX_TOKENS,
    LoraSgmvQuery,
    LoraSgmvState,
    TUNING,
    plan,
    pdl_enabled,
    use_decode_expand,
    use_decode_shrink,
    validate_geometry,
)


def is_supported(device=None) -> bool:
    """Return True when CuTe-DSL and an SM120+ CUDA device are available."""
    if not has_cutlass_dsl():
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        device = torch.device("cuda", torch.cuda.current_device())
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    return get_sm_version(dev) >= 120


def clear_caches() -> None:
    """Clear compiled CuTe-DSL kernel caches for multi-LoRA SGMV."""
    if not has_cutlass_dsl():
        return
    from ._kernels import clear_kernel_caches

    clear_kernel_caches()


def _overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.device != right.device or left.numel() == 0 or right.numel() == 0:
        return False
    l_start = left.data_ptr()
    r_start = right.data_ptr()
    l_end = l_start + left.nbytes
    r_end = r_start + right.nbytes
    return l_start < r_end and r_start < l_end


def _strict_int(name: str, value) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    return operator.index(value)


def _validate_common(
    x: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    intermediate: torch.Tensor,
    *,
    k_dim: int,
    n_dim: int,
    rank: int,
) -> int:
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(
            f"x and y must be 2D tensors, got x.ndim={x.ndim}, y.ndim={y.ndim}"
        )
    t = int(x.shape[0])
    if t > _MAX_TOKENS:
        raise ValueError(f"num_tokens ({t}) exceeds maximum supported {_MAX_TOKENS}")
    if y.shape[0] != t:
        raise ValueError(f"x and y token counts must match, got {t} vs {y.shape[0]}")
    if x.shape[1] != k_dim or y.shape[1] != n_dim:
        raise ValueError(
            f"x/y feature widths ({x.shape[1]}, {y.shape[1]}) do not match ({k_dim}, {n_dim})"
        )
    if x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise TypeError(f"x and y must be bfloat16, got {x.dtype} and {y.dtype}")
    if slot_ids.ndim != 1 or slot_ids.shape[0] != t or slot_ids.dtype != torch.int32:
        raise ValueError(
            f"slot_ids must be int32[{t}], got {slot_ids.dtype}{tuple(slot_ids.shape)}"
        )
    if scales.ndim != 1 or scales.shape[0] != t or scales.dtype != torch.float32:
        raise ValueError(
            f"scales must be float32[{t}], got {scales.dtype}{tuple(scales.shape)}"
        )
    if (
        intermediate.ndim != 2
        or intermediate.shape[0] < t
        or intermediate.shape[1] != rank
        or intermediate.dtype != torch.float32
    ):
        raise ValueError(
            f"intermediate must be float32[>= {t}, {rank}], got "
            f"{intermediate.dtype}{tuple(intermediate.shape)}"
        )
    dev = x.device
    if dev.type != "cuda":
        raise ValueError("lora_sgmv tensors must reside on CUDA")
    for name, tensor in (
        ("x", x),
        ("y", y),
        ("slot_ids", slot_ids),
        ("scales", scales),
        ("intermediate", intermediate),
    ):
        if tensor.device != dev:
            raise ValueError(f"{name} must reside on {dev}, got {tensor.device}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if x.data_ptr() % 4 != 0 or y.data_ptr() % 4 != 0:
        raise ValueError("x and y must be at least 4-byte aligned")
    if intermediate.data_ptr() % 4 != 0:
        raise ValueError("intermediate must be at least 4-byte aligned")
    if slot_ids.data_ptr() % 4 != 0 or scales.data_ptr() % 4 != 0:
        raise ValueError("slot_ids and scales must be 4-byte aligned")
    # Strict non-aliasing required for safe PDL prefetch-before-wait on Stage 2
    for mut_name, mut in (("y", y), ("intermediate", intermediate)):
        for ro_name, ro in (("x", x), ("slot_ids", slot_ids), ("scales", scales)):
            if _overlaps(mut, ro):
                raise ValueError(
                    f"mutable buffer {mut_name} must not overlap read-only tensor {ro_name}"
                )
    if _overlaps(y, intermediate):
        raise ValueError("mutable buffers y and intermediate must not overlap")
    return t


def _validate_stacked(
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    *,
    device: torch.device,
    k_dim: int,
    n_dim: int,
    rank: int,
    b_layout: str,
    y: torch.Tensor,
    intermediate: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    if a_weights.ndim != 3 or b_weights.ndim != 3:
        raise ValueError("a_weights and b_weights must be 3D tensors")
    if a_weights.dtype != torch.bfloat16 or b_weights.dtype != torch.bfloat16:
        raise TypeError("a_weights and b_weights must be bfloat16")
    if a_weights.device != device or b_weights.device != device:
        raise ValueError(
            "a_weights and b_weights must reside on the same CUDA device as x"
        )
    if not a_weights.is_contiguous() or not b_weights.is_contiguous():
        raise ValueError("a_weights and b_weights must be contiguous")
    validate_geometry(
        in_features=k_dim, out_features=n_dim, rank=rank, b_layout=b_layout
    )
    num_slots = int(a_weights.shape[0])
    if num_slots <= 0 or num_slots > _MAX_SLOTS or b_weights.shape[0] != num_slots:
        raise ValueError(
            f"a_weights and b_weights must share a slot count in [1, {_MAX_SLOTS}], "
            f"got {a_weights.shape[0]} vs {b_weights.shape[0]}"
        )
    if tuple(a_weights.shape[1:]) != (rank, k_dim):
        raise ValueError(
            f"a_weights must have shape (S, {rank}, {k_dim}), got {tuple(a_weights.shape)}"
        )
    expected_b = (n_dim, rank) if b_layout == "nr" else (rank, n_dim)
    if tuple(b_weights.shape[1:]) != expected_b:
        raise ValueError(
            f"b_weights for b_layout={b_layout!r} must have shape (S, {expected_b[0]}, {expected_b[1]}), "
            f"got {tuple(b_weights.shape)}"
        )
    if a_weights.data_ptr() % 4 != 0 or b_weights.data_ptr() % 4 != 0:
        raise ValueError("a_weights and b_weights must be at least 4-byte aligned")
    for mut_name, mut in (("y", y), ("intermediate", intermediate)):
        for w_name, w in (("a_weights", a_weights), ("b_weights", b_weights)):
            if _overlaps(mut, w):
                raise ValueError(
                    f"mutable buffer {mut_name} must not overlap read-only {w_name}"
                )
    return (
        num_slots,
        int(a_weights.data_ptr()),
        int(a_weights.stride(0) * 2),
        int(b_weights.data_ptr()),
        int(b_weights.stride(0) * 2),
    )


def _validate_slab(
    pool: torch.Tensor,
    *,
    device: torch.device,
    num_slots: int,
    slot_stride_bytes: int,
    a_offset_bytes: int,
    b_offset_bytes: int,
    k_dim: int,
    n_dim: int,
    rank: int,
    b_layout: str,
    y: torch.Tensor,
    intermediate: torch.Tensor,
) -> tuple[int, int, int, int]:
    validate_geometry(
        in_features=k_dim, out_features=n_dim, rank=rank, b_layout=b_layout
    )
    if pool.dtype != torch.uint8 or pool.device != device or not pool.is_contiguous():
        raise ValueError(
            "pool must be a contiguous uint8 CUDA tensor on the same device as x"
        )
    num_slots = _strict_int("num_slots", num_slots)
    slot_stride_bytes = _strict_int("slot_stride_bytes", slot_stride_bytes)
    a_offset_bytes = _strict_int("a_offset_bytes", a_offset_bytes)
    b_offset_bytes = _strict_int("b_offset_bytes", b_offset_bytes)
    if not (0 < num_slots <= _MAX_SLOTS):
        raise ValueError(f"num_slots must be in [1, {_MAX_SLOTS}], got {num_slots}")
    bytes_a = rank * k_dim * 2
    bytes_b = rank * n_dim * 2
    if (
        a_offset_bytes < 0
        or b_offset_bytes < 0
        or slot_stride_bytes <= 0
        or slot_stride_bytes > _MAX_SLOT_STRIDE_BYTES
    ):
        raise ValueError(
            f"slab offsets must be nonnegative and slot_stride_bytes in [1, {_MAX_SLOT_STRIDE_BYTES}]"
        )
    if a_offset_bytes % 4 != 0 or b_offset_bytes % 4 != 0 or slot_stride_bytes % 4 != 0:
        raise ValueError("slab offsets and slot_stride_bytes must be 4-byte aligned")
    if pool.data_ptr() % 4 != 0:
        raise ValueError("pool base pointer must be at least 4-byte aligned")
    if a_offset_bytes + bytes_a > slot_stride_bytes:
        raise ValueError("A matrix region exceeds slot_stride_bytes")
    if b_offset_bytes + bytes_b > slot_stride_bytes:
        raise ValueError("B matrix region exceeds slot_stride_bytes")
    required_bytes = (num_slots - 1) * slot_stride_bytes + max(
        a_offset_bytes + bytes_a, b_offset_bytes + bytes_b
    )
    if pool.nbytes < required_bytes:
        raise ValueError(
            f"pool nbytes ({pool.nbytes}) is smaller than required ({required_bytes})"
        )
    for mut_name, mut in (("y", y), ("intermediate", intermediate)):
        if _overlaps(mut, pool):
            raise ValueError(
                f"mutable buffer {mut_name} must not overlap read-only pool"
            )
    base = int(pool.data_ptr())
    return base + a_offset_bytes, base + b_offset_bytes, num_slots, slot_stride_bytes


def query_from_call(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    *,
    max_tokens: int | None = None,
    b_layout: str = "nr",
) -> LoraSgmvQuery:
    """Build a :class:`LoraSgmvQuery` from representative stacked tensors."""
    if x.ndim != 2 or y.ndim != 2 or a_weights.ndim != 3 or b_weights.ndim != 3:
        raise ValueError("query_from_call expects 2D x/y and 3D a_weights/b_weights")
    return LoraSgmvQuery(
        in_features=int(x.shape[1]),
        out_features=int(y.shape[1]),
        rank=int(a_weights.shape[1]),
        max_tokens=int(x.shape[0] if max_tokens is None else max_tokens),
        b_layout=b_layout,
    )


def query_from_slab_call(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    rank: int,
    max_tokens: int | None = None,
    b_layout: str = "rn",
) -> LoraSgmvQuery:
    """Build a :class:`LoraSgmvQuery` for flat byte-addressed ``DEVICE_POOL`` slabs."""
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("query_from_slab_call expects 2D x and y tensors")
    return LoraSgmvQuery(
        in_features=int(x.shape[1]),
        out_features=int(y.shape[1]),
        rank=int(rank),
        max_tokens=int(x.shape[0] if max_tokens is None else max_tokens),
        b_layout=b_layout,
    )


def _dispatch_pair(
    state: LoraSgmvState,
    *,
    x: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    intermediate: torch.Tensor,
    a_base_ptr: int,
    a_slot_stride_bytes: int,
    b_base_ptr: int,
    b_slot_stride_bytes: int,
    num_tokens: int,
    num_slots: int,
) -> torch.Tensor:
    if num_tokens == 0:
        return y
    with torch.cuda.device(x.device):
        shrink_fn = (
            state.shrink_decode
            if use_decode_shrink(num_tokens, state.query.rank)
            else state.shrink_sgmv
        )
        expand_fn = (
            state.expand_decode if use_decode_expand(num_tokens) else state.expand_sgmv
        )
        shrink_fn(
            x.data_ptr(),
            a_base_ptr,
            a_slot_stride_bytes,
            intermediate.data_ptr(),
            slot_ids.data_ptr(),
            scales.data_ptr(),
            num_tokens,
            num_slots,
        )
        expand_fn(
            intermediate.data_ptr(),
            b_base_ptr,
            b_slot_stride_bytes,
            y.data_ptr(),
            slot_ids.data_ptr(),
            scales.data_ptr(),
            num_tokens,
            num_slots,
        )
    return y


def _run_stacked_state(
    state: LoraSgmvState,
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    intermediate: torch.Tensor,
) -> torch.Tensor:
    q = state.query
    if x.device.type != "cuda" or x.device.index != state.device_ordinal:
        raise ValueError(
            f"prepared lora_sgmv state targets cuda:{state.device_ordinal}, got {x.device}"
        )
    t = _validate_common(
        x,
        y,
        slot_ids,
        scales,
        intermediate,
        k_dim=q.in_features,
        n_dim=q.out_features,
        rank=q.rank,
    )
    if t > q.max_tokens:
        raise ValueError(
            f"runtime num_tokens ({t}) exceeds prepared max_tokens ({q.max_tokens})"
        )
    num_slots, a_ptr, a_stride, b_ptr, b_stride = _validate_stacked(
        a_weights,
        b_weights,
        device=x.device,
        k_dim=q.in_features,
        n_dim=q.out_features,
        rank=q.rank,
        b_layout=q.b_layout,
        y=y,
        intermediate=intermediate,
    )
    return _dispatch_pair(
        state,
        x=x,
        y=y,
        slot_ids=slot_ids,
        scales=scales,
        intermediate=intermediate,
        a_base_ptr=a_ptr,
        a_slot_stride_bytes=a_stride,
        b_base_ptr=b_ptr,
        b_slot_stride_bytes=b_stride,
        num_tokens=t,
        num_slots=num_slots,
    )


def _run_slab_state(
    state: LoraSgmvState,
    x: torch.Tensor,
    pool: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    num_slots: int,
    slot_stride_bytes: int,
    a_offset_bytes: int,
    b_offset_bytes: int,
    intermediate: torch.Tensor,
) -> torch.Tensor:
    q = state.query
    if x.device.type != "cuda" or x.device.index != state.device_ordinal:
        raise ValueError(
            f"prepared lora_sgmv state targets cuda:{state.device_ordinal}, got {x.device}"
        )
    t = _validate_common(
        x,
        y,
        slot_ids,
        scales,
        intermediate,
        k_dim=q.in_features,
        n_dim=q.out_features,
        rank=q.rank,
    )
    if t > q.max_tokens:
        raise ValueError(
            f"runtime num_tokens ({t}) exceeds prepared max_tokens ({q.max_tokens})"
        )
    a_ptr, b_ptr, v_slots, v_stride = _validate_slab(
        pool,
        device=x.device,
        num_slots=num_slots,
        slot_stride_bytes=slot_stride_bytes,
        a_offset_bytes=a_offset_bytes,
        b_offset_bytes=b_offset_bytes,
        k_dim=q.in_features,
        n_dim=q.out_features,
        rank=q.rank,
        b_layout=q.b_layout,
        y=y,
        intermediate=intermediate,
    )
    return _dispatch_pair(
        state,
        x=x,
        y=y,
        slot_ids=slot_ids,
        scales=scales,
        intermediate=intermediate,
        a_base_ptr=a_ptr,
        a_slot_stride_bytes=v_stride,
        b_base_ptr=b_ptr,
        b_slot_stride_bytes=v_stride,
        num_tokens=t,
        num_slots=v_slots,
    )


@torch.library.custom_op("b12x::lora_sgmv_add", mutates_args=("y", "intermediate"))
def _lora_sgmv_add_op(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    intermediate: torch.Tensor,
    handle: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(plan_from_handle(handle), "gemm.lora_sgmv", x.device)
    _run_stacked_state(
        state, x, a_weights, b_weights, y, slot_ids, scales, intermediate=intermediate
    )


@_lora_sgmv_add_op.register_fake
def _fake_lora_sgmv_add_op(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    intermediate: torch.Tensor,
    handle: int,
) -> None:
    del x, a_weights, b_weights, y, slot_ids, scales, intermediate, handle


@torch.library.custom_op("b12x::lora_sgmv_add_slab", mutates_args=("y", "intermediate"))
def _lora_sgmv_add_slab_op(
    x: torch.Tensor,
    pool: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    intermediate: torch.Tensor,
    num_slots: int,
    slot_stride_bytes: int,
    a_offset_bytes: int,
    b_offset_bytes: int,
    handle: int,
) -> None:
    from b12x.preparation.types import plan_from_handle, require_prepared

    state = require_prepared(plan_from_handle(handle), "gemm.lora_sgmv", x.device)
    _run_slab_state(
        state,
        x,
        pool,
        y,
        slot_ids,
        scales,
        num_slots=num_slots,
        slot_stride_bytes=slot_stride_bytes,
        a_offset_bytes=a_offset_bytes,
        b_offset_bytes=b_offset_bytes,
        intermediate=intermediate,
    )


@_lora_sgmv_add_slab_op.register_fake
def _fake_lora_sgmv_add_slab_op(
    x: torch.Tensor,
    pool: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    intermediate: torch.Tensor,
    num_slots: int,
    slot_stride_bytes: int,
    a_offset_bytes: int,
    b_offset_bytes: int,
    handle: int,
) -> None:
    del (
        x,
        pool,
        y,
        slot_ids,
        scales,
        intermediate,
        num_slots,
        slot_stride_bytes,
        a_offset_bytes,
        b_offset_bytes,
        handle,
    )


def run(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    intermediate: torch.Tensor,
    plan: Plan,
) -> torch.Tensor:
    """Execute prepared two-stage PDL-chained multi-LoRA SGMV on stacked pools."""
    torch.ops.b12x.lora_sgmv_add(
        x, a_weights, b_weights, y, slot_ids, scales, intermediate, plan.handle
    )
    return y


def run_slab(
    x: torch.Tensor,
    pool: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    num_slots: int,
    slot_stride_bytes: int,
    a_offset_bytes: int,
    b_offset_bytes: int,
    intermediate: torch.Tensor,
    plan: Plan,
) -> torch.Tensor:
    """Execute prepared two-stage PDL-chained multi-LoRA SGMV on a flat DEVICE_POOL slab."""
    torch.ops.b12x.lora_sgmv_add_slab(
        x,
        pool,
        y,
        slot_ids,
        scales,
        intermediate,
        _strict_int("num_slots", num_slots),
        _strict_int("slot_stride_bytes", slot_stride_bytes),
        _strict_int("a_offset_bytes", a_offset_bytes),
        _strict_int("b_offset_bytes", b_offset_bytes),
        plan.handle,
    )
    return y


def lora_shrink_sm120(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    out: torch.Tensor,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Direct Stage 1 shrink launch: ``out[t, r] = dot(x[t], a_weights[slot[t], r])``.

    Standalone calls default ``use_pdl=False``; paired shrink + expand calls use
    ``plan`` / ``run`` or pass ``use_pdl=True`` only when immediately followed by
    :func:`lora_expand_add_sm120` with ``use_pdl=True`` on the same stream.
    """
    if x.ndim != 2 or a_weights.ndim != 3:
        raise ValueError("lora_shrink_sm120 requires 2D x and 3D a_weights")
    t, k_dim = int(x.shape[0]), int(x.shape[1])
    num_slots, rank, a_k = (
        int(a_weights.shape[0]),
        int(a_weights.shape[1]),
        int(a_weights.shape[2]),
    )
    if a_k != k_dim:
        raise ValueError(f"a_weights K ({a_k}) must match x K ({k_dim})")
    if t > _MAX_TOKENS or num_slots <= 0 or num_slots > _MAX_SLOTS:
        raise ValueError("num_tokens or num_slots out of supported Int32 launch bounds")
    if (
        k_dim % 8 != 0
        or k_dim <= 0
        or k_dim > _MAX_IN_FEATURES
        or rank % 8 != 0
        or rank <= 0
        or rank > _MAX_RANK
    ):
        raise ValueError("k_dim and rank must be positive multiples of 8 (rank <= 128)")
    if (
        x.dtype != torch.bfloat16
        or a_weights.dtype != torch.bfloat16
        or out.dtype != torch.float32
        or slot_ids.dtype != torch.int32
        or scales.dtype != torch.float32
    ):
        raise TypeError("invalid dtypes for lora_shrink_sm120")
    if (
        out.ndim != 2
        or out.shape[0] < t
        or out.shape[1] != rank
        or slot_ids.shape != (t,)
        or scales.shape != (t,)
    ):
        raise ValueError("shape mismatch in lora_shrink_sm120")
    dev = x.device
    if dev.type != "cuda":
        raise ValueError("lora_shrink_sm120 tensors must reside on CUDA")
    for tensor in (x, a_weights, slot_ids, scales, out):
        if (
            tensor.device != dev
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "all tensors must be contiguous 4B-aligned on the same CUDA device"
            )
    for ro in (x, a_weights, slot_ids, scales):
        if _overlaps(out, ro):
            raise ValueError("out must not overlap read-only inputs")
    if t == 0:
        return out
    from ._kernels import compile_shrink_decode, compile_shrink_sgmv

    with torch.cuda.device(dev):
        if use_decode_shrink(t, rank):
            fn = compile_shrink_decode(
                k_dim=k_dim, rank=rank, device_index=dev.index, use_pdl=bool(use_pdl)
            )
        else:
            fn = compile_shrink_sgmv(
                k_dim=k_dim, rank=rank, device_index=dev.index, use_pdl=bool(use_pdl)
            )
        fn(
            x.data_ptr(),
            a_weights.data_ptr(),
            a_weights.stride(0) * 2,
            out.data_ptr(),
            slot_ids.data_ptr(),
            scales.data_ptr(),
            t,
            num_slots,
        )
    return out


def lora_expand_add_sm120(
    intermediate: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    b_layout: str = "nr",
    use_pdl: bool = False,
) -> torch.Tensor:
    """Direct Stage 2 expand-add launch: ``y += scale * bf16(intermediate) @ B[slot]``.

    The FP32 ``intermediate`` buffer is rounded to BF16 prior to multiplication
    with ``B[slot]`` in both decode and Tensor-Core SGMV tiers for consistent
    numerical semantics across the batch-size dispatch boundary. Standalone
    calls default ``use_pdl=False`` because pre-wait prefetch of ``slot_ids``,
    ``scales``, and ``y`` is safe only when immediately preceded by
    :func:`lora_shrink_sm120` on the same stream.
    """
    if intermediate.ndim != 2 or y.ndim != 2 or b_weights.ndim != 3:
        raise ValueError(
            "lora_expand_add_sm120 requires 2D intermediate/y and 3D b_weights"
        )
    t, n_dim = int(y.shape[0]), int(y.shape[1])
    rank = int(intermediate.shape[1])
    num_slots = int(b_weights.shape[0])
    if type(b_layout) is not str or b_layout not in ("nr", "rn"):
        raise ValueError(f"unsupported b_layout={b_layout!r}")
    expected_b = (n_dim, rank) if b_layout == "nr" else (rank, n_dim)
    if tuple(b_weights.shape[1:]) != expected_b:
        raise ValueError(
            f"b_weights shape {tuple(b_weights.shape)} does not match (S, {expected_b[0]}, {expected_b[1]})"
        )
    if t > _MAX_TOKENS or num_slots <= 0 or num_slots > _MAX_SLOTS:
        raise ValueError("num_tokens or num_slots out of supported Int32 launch bounds")
    if (
        n_dim % 8 != 0
        or n_dim <= 0
        or n_dim > _MAX_OUT_FEATURES
        or rank % 8 != 0
        or rank <= 0
        or rank > _MAX_RANK
    ):
        raise ValueError("n_dim and rank must be positive multiples of 8 (rank <= 128)")
    if (
        intermediate.dtype != torch.float32
        or b_weights.dtype != torch.bfloat16
        or y.dtype != torch.bfloat16
        or slot_ids.dtype != torch.int32
        or scales.dtype != torch.float32
    ):
        raise TypeError("invalid dtypes for lora_expand_add_sm120")
    if intermediate.shape[0] < t or slot_ids.shape != (t,) or scales.shape != (t,):
        raise ValueError("shape mismatch in lora_expand_add_sm120")
    dev = y.device
    if dev.type != "cuda":
        raise ValueError("lora_expand_add_sm120 tensors must reside on CUDA")
    for tensor in (intermediate, b_weights, y, slot_ids, scales):
        if (
            tensor.device != dev
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "all tensors must be contiguous 4B-aligned on the same CUDA device"
            )
    for ro in (intermediate, b_weights, slot_ids, scales):
        if _overlaps(y, ro):
            raise ValueError("y must not overlap read-only inputs")
    if use_pdl:
        for pre_wait in (b_weights, slot_ids, scales):
            if _overlaps(intermediate, pre_wait):
                raise ValueError(
                    "with use_pdl=True, intermediate must not overlap pre-wait inputs (b_weights, slot_ids, scales)"
                )
    if t == 0:
        return y
    from ._kernels import compile_expand_decode, compile_expand_sgmv

    with torch.cuda.device(dev):
        if use_decode_expand(t):
            fn = compile_expand_decode(
                n_dim=n_dim,
                rank=rank,
                b_layout=b_layout,
                device_index=dev.index,
                use_pdl=bool(use_pdl),
            )
        else:
            fn = compile_expand_sgmv(
                n_dim=n_dim,
                rank=rank,
                b_layout=b_layout,
                device_index=dev.index,
                use_pdl=bool(use_pdl),
            )
        fn(
            intermediate.data_ptr(),
            b_weights.data_ptr(),
            b_weights.stride(0) * 2,
            y.data_ptr(),
            slot_ids.data_ptr(),
            scales.data_ptr(),
            t,
            num_slots,
        )
    return y


def lora_sgmv_add(
    x: torch.Tensor,
    a_weights: torch.Tensor,
    b_weights: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    intermediate: torch.Tensor | None = None,
    b_layout: str = "nr",
    plan: Plan | None = None,
) -> torch.Tensor:
    """Convenience entry point for two-stage PDL-chained multi-LoRA SGMV on stacked pools.

    When ``plan`` is supplied, dispatches via the prepared CUDA-graph-safe custom op
    (requiring caller-provided ``intermediate`` with zero dynamic allocation).
    """
    if plan is not None:
        if not isinstance(plan, Plan):
            raise TypeError(
                f"gemm.lora_sgmv requires a Plan, got {type(plan).__name__}"
            )
        if plan.component_id != "gemm.lora_sgmv":
            raise ValueError(f"plan belongs to {plan.component_id}, not gemm.lora_sgmv")
        if intermediate is None:
            raise ValueError(
                "prepared lora_sgmv_add requires caller-provided intermediate"
            )
        if type(b_layout) is not str or plan.query.b_layout != b_layout:
            raise ValueError(
                f"b_layout={b_layout!r} does not match prepared plan b_layout={plan.query.b_layout!r}"
            )
        return run(
            x,
            a_weights,
            b_weights,
            y,
            slot_ids,
            scales,
            intermediate=intermediate,
            plan=plan,
        )
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2D tensors")
    if a_weights.ndim != 3 or b_weights.ndim != 3:
        raise ValueError("a_weights and b_weights must be 3D tensors")
    if x.device.type != "cuda":
        raise ValueError("lora_sgmv tensors must reside on CUDA")
    t, k_dim = int(x.shape[0]), int(x.shape[1])
    n_dim, rank = int(y.shape[1]), int(a_weights.shape[1])
    if t > _MAX_TOKENS:
        raise ValueError(f"num_tokens ({t}) exceeds maximum supported {_MAX_TOKENS}")
    validate_geometry(
        in_features=k_dim, out_features=n_dim, rank=rank, b_layout=b_layout
    )
    if intermediate is None:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "intermediate must be pre-allocated during CUDA graph capture"
                )
        intermediate = torch.empty((t, rank), dtype=torch.float32, device=x.device)
    _validate_common(
        x, y, slot_ids, scales, intermediate, k_dim=k_dim, n_dim=n_dim, rank=rank
    )
    _validate_stacked(
        a_weights,
        b_weights,
        device=x.device,
        k_dim=k_dim,
        n_dim=n_dim,
        rank=rank,
        b_layout=b_layout,
        y=y,
        intermediate=intermediate,
    )
    use_pdl = pdl_enabled(x.device.index)
    lora_shrink_sm120(x, a_weights, slot_ids, scales, out=intermediate, use_pdl=use_pdl)
    lora_expand_add_sm120(
        intermediate,
        b_weights,
        y,
        slot_ids,
        scales,
        b_layout=b_layout,
        use_pdl=use_pdl,
    )
    return y


def lora_sgmv_add_slab(
    x: torch.Tensor,
    pool: torch.Tensor,
    y: torch.Tensor,
    slot_ids: torch.Tensor,
    scales: torch.Tensor,
    *,
    num_slots: int,
    slot_stride_bytes: int,
    a_offset_bytes: int,
    b_offset_bytes: int,
    rank: int,
    b_layout: str = "rn",
    intermediate: torch.Tensor | None = None,
    plan: Plan | None = None,
) -> torch.Tensor:
    """Convenience entry point for two-stage PDL-chained multi-LoRA SGMV on DEVICE_POOL slabs."""
    rank = _strict_int("rank", rank)
    if plan is not None:
        if not isinstance(plan, Plan):
            raise TypeError(
                f"gemm.lora_sgmv requires a Plan, got {type(plan).__name__}"
            )
        if plan.component_id != "gemm.lora_sgmv":
            raise ValueError(f"plan belongs to {plan.component_id}, not gemm.lora_sgmv")
        if intermediate is None:
            raise ValueError(
                "prepared lora_sgmv_add_slab requires caller-provided intermediate"
            )
        if type(b_layout) is not str or plan.query.b_layout != b_layout:
            raise ValueError(
                f"b_layout={b_layout!r} does not match prepared plan b_layout={plan.query.b_layout!r}"
            )
        if plan.query.rank != rank:
            raise ValueError(
                f"rank={rank} does not match prepared plan rank={plan.query.rank}"
            )
        return run_slab(
            x,
            pool,
            y,
            slot_ids,
            scales,
            num_slots=num_slots,
            slot_stride_bytes=slot_stride_bytes,
            a_offset_bytes=a_offset_bytes,
            b_offset_bytes=b_offset_bytes,
            intermediate=intermediate,
            plan=plan,
        )
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be 2D tensors")
    if x.device.type != "cuda":
        raise ValueError("lora_sgmv tensors must reside on CUDA")
    t, k_dim, n_dim = int(x.shape[0]), int(x.shape[1]), int(y.shape[1])
    if t > _MAX_TOKENS:
        raise ValueError(f"num_tokens ({t}) exceeds maximum supported {_MAX_TOKENS}")
    validate_geometry(
        in_features=k_dim, out_features=n_dim, rank=rank, b_layout=b_layout
    )
    if intermediate is None:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "intermediate must be pre-allocated during CUDA graph capture"
                )
        intermediate = torch.empty((t, rank), dtype=torch.float32, device=x.device)
    _validate_common(
        x, y, slot_ids, scales, intermediate, k_dim=k_dim, n_dim=n_dim, rank=rank
    )
    a_ptr, b_ptr, v_slots, v_stride = _validate_slab(
        pool,
        device=x.device,
        num_slots=num_slots,
        slot_stride_bytes=slot_stride_bytes,
        a_offset_bytes=a_offset_bytes,
        b_offset_bytes=b_offset_bytes,
        k_dim=k_dim,
        n_dim=n_dim,
        rank=rank,
        b_layout=b_layout,
        y=y,
        intermediate=intermediate,
    )
    if t == 0:
        return y
    from ._kernels import (
        compile_expand_decode,
        compile_expand_sgmv,
        compile_shrink_decode,
        compile_shrink_sgmv,
    )

    use_pdl = pdl_enabled(x.device.index)
    dev = x.device
    with torch.cuda.device(dev):
        if use_decode_shrink(t, rank):
            s_fn = compile_shrink_decode(
                k_dim=k_dim, rank=rank, device_index=dev.index, use_pdl=use_pdl
            )
        else:
            s_fn = compile_shrink_sgmv(
                k_dim=k_dim, rank=rank, device_index=dev.index, use_pdl=use_pdl
            )
        if use_decode_expand(t):
            e_fn = compile_expand_decode(
                n_dim=n_dim,
                rank=rank,
                b_layout=b_layout,
                device_index=dev.index,
                use_pdl=use_pdl,
            )
        else:
            e_fn = compile_expand_sgmv(
                n_dim=n_dim,
                rank=rank,
                b_layout=b_layout,
                device_index=dev.index,
                use_pdl=use_pdl,
            )
        s_fn(
            x.data_ptr(),
            a_ptr,
            v_stride,
            intermediate.data_ptr(),
            slot_ids.data_ptr(),
            scales.data_ptr(),
            t,
            v_slots,
        )
        e_fn(
            intermediate.data_ptr(),
            b_ptr,
            v_stride,
            y.data_ptr(),
            slot_ids.data_ptr(),
            scales.data_ptr(),
            t,
            v_slots,
        )
    return y


__all__ = [
    "Plan",
    "LoraSgmvQuery",
    "LoraSgmvState",
    "TUNING",
    "plan",
    "query_from_call",
    "query_from_slab_call",
    "run",
    "run_slab",
    "lora_shrink_sm120",
    "lora_expand_add_sm120",
    "lora_sgmv_add",
    "lora_sgmv_add_slab",
    "is_supported",
    "clear_caches",
]
