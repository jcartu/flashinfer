"""Internal validation, aliasing, autograd, and device helpers for varlen attention."""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable

import torch

from b12x._lib.compile_plan import compile_only_launches_enabled

INT32_MAX = (1 << 31) - 1
_FP32_MAX = float(torch.finfo(torch.float32).max)
_FP32_MIN_NORMAL = float(torch.finfo(torch.float32).tiny)
_LOG2E = math.log2(math.e)
_SINK_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def is_fake_tensor(tensor: torch.Tensor) -> bool:
    return bool(getattr(tensor, "_is_fake", False)) or isinstance(
        tensor, torch._subclasses.fake_tensor.FakeTensor
    )


def require_exact_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def require_exact_int(
    value: object,
    *,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def require_tensor(value: object, *, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def validate_window_size(window_size: object) -> tuple[int, int]:
    if window_size is None:
        return (-1, -1)
    if type(window_size) is int:
        left = right = window_size
    elif isinstance(window_size, (tuple, list)) and len(window_size) == 2:
        raw_left, raw_right = window_size
        if type(raw_left) is not int or type(raw_right) is not int:
            raise TypeError("window_size entries must be integers")
        left, right = raw_left, raw_right
    else:
        raise ValueError(
            f"window_size must be None, an integer, or a 2-tuple of integers, got {window_size!r}"
        )
    if left < -1 or right < -1:
        raise ValueError(f"window_size values must be >= -1, got {(left, right)}")
    if left > INT32_MAX or right > INT32_MAX:
        raise ValueError(
            f"window_size values must fit in int32 (<= {INT32_MAX}), got {(left, right)}"
        )
    return left, right


def validate_softmax_scale(softmax_scale: object, *, head_dim: int) -> float:
    if softmax_scale is None:
        return float(head_dim) ** -0.5
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise TypeError(
            f"softmax_scale must be a real number, got {type(softmax_scale).__name__}"
        )
    scale = float(softmax_scale)
    if not math.isfinite(scale):
        raise ValueError(f"softmax_scale must be finite, got {softmax_scale!r}")
    if scale <= 0.0:
        raise ValueError(f"softmax_scale must be positive, got {softmax_scale!r}")
    if scale * _LOG2E > _FP32_MAX:
        raise ValueError(
            f"softmax_scale must be representable in float32, got {softmax_scale!r}"
        )
    try:
        fp32_scale = struct.unpack("!f", struct.pack("!f", scale))[0]
        fp32_log2 = struct.unpack("!f", struct.pack("!f", scale * _LOG2E))[0]
    except OverflowError as exc:
        raise ValueError(
            f"softmax_scale must be representable in float32, got {softmax_scale!r}"
        ) from exc
    if (
        not math.isfinite(fp32_scale)
        or not math.isfinite(fp32_log2)
        or fp32_scale < _FP32_MIN_NORMAL
        or fp32_log2 < _FP32_MIN_NORMAL
    ):
        raise ValueError(
            f"softmax_scale underflows to zero or subnormal in float32, got {softmax_scale!r}"
        )
    return scale


def validate_cuda_ordinal(ordinal: object, *, check_available: bool = False) -> int:
    if type(ordinal) is not int:
        raise TypeError(
            f"CUDA device ordinal must be an integer, got {type(ordinal).__name__}"
        )
    if ordinal < 0:
        raise ValueError(f"CUDA device ordinal must be non-negative, got {ordinal}")
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if ordinal >= count:
            raise ValueError(
                f"CUDA device ordinal {ordinal} is out of range for {count} device(s)"
            )
    elif check_available:
        raise RuntimeError("CUDA is not available")
    return ordinal


def validate_sink_dtype(sink: torch.Tensor | None) -> None:
    if sink is None:
        return
    if sink.dtype not in _SINK_DTYPES:
        raise TypeError(
            "attention_sink_bias must have dtype float32, bfloat16, or float16, "
            f"got {sink.dtype}"
        )


def validate_int32_bound(value: int, *, name: str) -> None:
    if value < 0 or value > INT32_MAX:
        raise ValueError(f"{name}={value} exceeds int32 kernel launch bounds")


def has_internal_overlap(tensor: torch.Tensor) -> bool:
    if tensor.numel() <= 1:
        return False
    dims = [
        (int(size), int(stride))
        for size, stride in zip(tensor.shape, tensor.stride())
        if int(size) > 1
    ]
    if any(stride <= 0 for _, stride in dims):
        return True
    running_max = 0
    for size, stride in sorted(dims, key=lambda item: item[1]):
        if stride <= running_max:
            return True
        running_max += (size - 1) * stride
    return False


def check_storage_bounds(tensor: torch.Tensor, *, name: str) -> None:
    if is_fake_tensor(tensor):
        return
    offset = int(tensor.storage_offset())
    if offset < 0:
        raise ValueError(f"{name} has a negative storage offset {offset}")
    if tensor.numel() == 0:
        return
    max_elem = offset
    for size, stride in zip(tensor.shape, tensor.stride()):
        size_i = int(size)
        stride_i = int(stride)
        if size_i > 1 and stride_i < 0:
            raise ValueError(f"{name} must not have negative strides")
        if size_i > 1:
            max_elem += (size_i - 1) * stride_i
    required_bytes = (max_elem + 1) * tensor.element_size()
    storage_bytes = int(tensor.untyped_storage().nbytes())
    if required_bytes > storage_bytes:
        raise ValueError(
            f"{name} requires {required_bytes} bytes from backing storage, "
            f"but storage only holds {storage_bytes} bytes"
        )
    if tensor.data_ptr() == 0:
        raise ValueError(f"{name} has a null data pointer for non-empty tensor")


def check_alignment(tensor: torch.Tensor, *, alignment: int, name: str) -> None:
    if is_fake_tensor(tensor) or tensor.numel() == 0:
        return
    ptr = tensor.data_ptr()
    if ptr % alignment:
        raise ValueError(
            f"{name} must be {alignment}-byte aligned; got pointer {ptr} "
            f"(offset {ptr % alignment})"
        )


def tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if is_fake_tensor(tensor) or tensor.numel() == 0:
        return None
    base = tensor.data_ptr()
    elem = tensor.element_size()
    lo_off = 0
    hi_off = 0
    for size, stride in zip(tensor.shape, tensor.stride()):
        span = (int(size) - 1) * int(stride)
        if span < 0:
            lo_off += span
        else:
            hi_off += span
    return base + lo_off * elem, base + (hi_off + 1) * elem


def _fake_storage_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    offset = tensor.storage_offset()
    if type(offset) is not int:
        return None
    elem = tensor.element_size()
    lo_off = 0
    hi_off = 0
    has_zero_dim = False
    for size, stride in zip(tensor.shape, tensor.stride()):
        if type(size) is not int or type(stride) is not int:
            return None
        if size == 0:
            has_zero_dim = True
            continue
        span = (size - 1) * stride
        if span < 0:
            lo_off += span
        else:
            hi_off += span
    if has_zero_dim:
        return (0, 0)
    return (offset + lo_off) * elem, (offset + hi_off + 1) * elem


def spans_overlap(
    first: torch.Tensor,
    second: torch.Tensor,
) -> bool:
    if first.device != second.device:
        return False
    if is_fake_tensor(first) or is_fake_tensor(second):
        if first is second:
            return True
        if first.untyped_storage() is not second.untyped_storage():
            return False
        span_a = _fake_storage_byte_span(first)
        span_b = _fake_storage_byte_span(second)
        if span_a is None or span_b is None:
            return False
        if span_a[0] == span_a[1] or span_b[0] == span_b[1]:
            return False
        return span_a[0] < span_b[1] and span_b[0] < span_a[1]
    if first.numel() == 0 or second.numel() == 0:
        return False
    span_a = tensor_byte_span(first)
    span_b = tensor_byte_span(second)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def require_writable_disjoint(
    writable: Iterable[tuple[str, torch.Tensor | None]],
    readonly: Iterable[tuple[str, torch.Tensor | None]],
) -> None:
    active_writable = [(name, t) for name, t in writable if t is not None]
    active_readonly = [(name, t) for name, t in readonly if t is not None]
    for name, tensor in active_writable:
        if not is_fake_tensor(tensor) and has_internal_overlap(tensor):
            raise ValueError(f"{name} must not have internal storage overlap")
    for idx, (name_a, tensor_a) in enumerate(active_writable):
        for name_b, tensor_b in active_writable[idx + 1 :]:
            if spans_overlap(tensor_a, tensor_b):
                raise ValueError(f"{name_a} must not overlap {name_b} storage")
        for name_r, tensor_r in active_readonly:
            if spans_overlap(tensor_a, tensor_r):
                raise ValueError(
                    f"{name_a} must not overlap {name_r} input or workspace storage"
                )


def check_autograd_and_views(
    tensors: Iterable[tuple[str, torch.Tensor | None]],
    *,
    writable_names: frozenset[str],
    check_inference_mutation: bool,
) -> None:
    grad_enabled = torch.is_grad_enabled()
    inference_enabled = torch.is_inference_mode_enabled()
    fwd_ad_active = torch.autograd.forward_ad._current_level >= 0
    for name, tensor in tensors:
        if tensor is None:
            continue
        if tensor.is_neg() or tensor.is_conj():
            raise ValueError(f"{name} must not be a lazy negative or conjugate view")
        if name in writable_names and tensor.requires_grad:
            raise RuntimeError(f"cannot mutate {name} with requires_grad=True in-place")
        if grad_enabled and tensor.requires_grad:
            raise RuntimeError(
                f"attention.varlen does not support autograd for {name}; "
                "disable gradients with torch.no_grad() or detach inputs"
            )
        if fwd_ad_active:
            dual = torch.autograd.forward_ad.unpack_dual(tensor)
            if dual.tangent is not None:
                raise RuntimeError(
                    f"attention.varlen does not support forward-mode AD dual tensors for {name}"
                )
        if (
            check_inference_mutation
            and name in writable_names
            and not inference_enabled
            and tensor.is_inference()
        ):
            raise RuntimeError(
                f"cannot mutate inference tensor {name} outside torch.inference_mode()"
            )


def bump_versions(*tensors: torch.Tensor | None) -> None:
    if compile_only_launches_enabled():
        return
    candidates: list[tuple[torch.Tensor, int]] = []
    seen_ids: set[int] = set()
    for tensor in tensors:
        if tensor is None or is_fake_tensor(tensor) or tensor.is_inference():
            continue
        ident = id(tensor)
        if ident in seen_ids:
            continue
        seen_ids.add(ident)
        candidates.append((tensor, tensor._version))
    for tensor, before in candidates:
        if tensor._version == before:
            torch._C._increment_version((tensor,))
