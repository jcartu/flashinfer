"""Prepared SM120 TMA relative decode/verify attention: declaration, compilation, execution."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Float32

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    _offline_compile_active,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import current_plan

from .._shared._relative_prep import (
    compile_key,
    fake_operand,
    kernel_operand,
    make_dummy_part,
    relative_scratch_specs,
    validate_and_normalize_sink,
    validate_operand,
)
from ._tuning import (
    TUNING,
    RelativeDecodeConfig,
    RelativeDecodeQuery,
    _MAX_INT32,
    _require_exact_bool,
    _require_exact_int,
)

_COMPONENT = "attention.relative_decode"
_FORWARD_ID = "attention.relative_decode.forward"
_MERGE_ID = "attention.relative_decode.merge"
_COMPILE_VERSION = 7
_TMA_MAX_BYTE_STRIDE = 1 << 40
_FLOAT32_MAX = float(torch.finfo(torch.float32).max)

_FORWARD_OPERANDS = (
    ("q", 3, cutlass.BFloat16, 16),
    ("new_k", 3, cutlass.BFloat16, 16),
    ("new_v", 3, cutlass.BFloat16, 16),
    ("k_cache", 4, cutlass.Uint8, 16),
    ("v_cache", 4, cutlass.Uint8, 16),
    ("staged_k", 4, cutlass.Uint8, 16),
    ("staged_v", 4, cutlass.Uint8, 16),
    ("page_table", 2, cutlass.Int32, 4),
    ("state_rows", 1, cutlass.Int64, 8),
    ("starts", 1, cutlass.Int64, 8),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("bias", 3, cutlass.BFloat16, 2),
    ("gate", 3, cutlass.BFloat16, 8),
    ("sink", 2, cutlass.BFloat16, 2),
    ("gated", 3, cutlass.BFloat16, 8),
    ("o_part", 4, cutlass.Float32, 16),
    ("lse_part", 4, cutlass.Float32, 8),
)

_MERGE_OPERANDS = (
    ("o_part", 4, cutlass.Float32, 16),
    ("lse_part", 4, cutlass.Float32, 8),
    ("starts", 1, cutlass.Int64, 8),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("gate", 3, cutlass.BFloat16, 8),
    ("sink", 2, cutlass.BFloat16, 2),
    ("gated", 3, cutlass.BFloat16, 8),
)


def _parse_cuda_device_string_ordinal(
    device: str, *, name: str = "device"
) -> int | None:
    """Parse ``"cuda"`` or ``"cuda:<canonical_decimal>"`` without int8_t truncation."""
    if device == "cuda":
        return None
    if not device.startswith("cuda:"):
        raise ValueError(f"{name} must be a CUDA device, got {device!r}")
    suffix = device[5:]
    if (
        not suffix
        or not suffix.isascii()
        or not suffix.isdigit()
        or (len(suffix) > 1 and suffix.startswith("0"))
    ):
        raise ValueError(f"invalid CUDA device string: {device!r}")
    ordinal = int(suffix, 10)
    if ordinal > 127:
        raise ValueError(
            f"{name} must be a valid CUDA ordinal in [0, 127], got {ordinal}"
        )
    return ordinal


def _validate_cuda_ordinal(
    ordinal: object, *, name: str = "device", check_available: bool = True
) -> int:
    idx = _require_exact_int(name, ordinal)
    if idx < 0 or idx > 127:
        raise ValueError(f"{name} must be a valid CUDA ordinal in [0, 127], got {idx}")
    if (
        check_available
        and torch.cuda.is_available()
        and not _offline_compile_active()
        and idx >= torch.cuda.device_count()
    ):
        raise ValueError(
            f"{name} ordinal {idx} out of range for "
            f"{torch.cuda.device_count()} CUDA device(s)"
        )
    return idx


def _resolve_cuda_device(
    device: object, *, name: str = "device", check_available: bool = True
) -> torch.device:
    if isinstance(device, bool):
        raise TypeError(f"{name} must be a CUDA device, str, or int ordinal, not bool")
    if isinstance(device, int):
        idx = _validate_cuda_ordinal(device, name=name, check_available=check_available)
        return torch.device("cuda", idx)
    if isinstance(device, str):
        parsed = _parse_cuda_device_string_ordinal(device, name=name)
        if parsed is None:
            if not torch.cuda.is_available():
                return torch.device("cuda", 0)
            idx = _validate_cuda_ordinal(
                torch.cuda.current_device(),
                name=name,
                check_available=check_available,
            )
            return torch.device("cuda", idx)
        idx = _validate_cuda_ordinal(parsed, name=name, check_available=check_available)
        return torch.device("cuda", idx)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA device, got {device}")
        if device.index is None:
            if not torch.cuda.is_available():
                return torch.device("cuda", 0)
            idx = _validate_cuda_ordinal(
                torch.cuda.current_device(),
                name=name,
                check_available=check_available,
            )
            return torch.device("cuda", idx)
        idx = _validate_cuda_ordinal(
            device.index, name=name, check_available=check_available
        )
        return torch.device("cuda", idx)
    raise TypeError(
        f"{name} must be a torch.device, str, or int ordinal, got {type(device).__name__}"
    )


def _validate_softmax_scale(softmax_scale: object, head_dim: int) -> float:
    if softmax_scale is None:
        return float(head_dim**-0.5)
    if isinstance(softmax_scale, (bool, str, bytes, bytearray, torch.Tensor)):
        raise TypeError(
            f"softmax_scale must be a real host number or None, got {type(softmax_scale).__name__}"
        )
    if not isinstance(softmax_scale, (int, float)):
        raise TypeError(
            f"softmax_scale must be a real host number or None, got {type(softmax_scale).__name__}"
        )
    try:
        scale = float(softmax_scale)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"invalid softmax_scale: {softmax_scale!r}") from exc
    if not math.isfinite(scale) or abs(scale) > _FLOAT32_MAX:
        raise ValueError(
            f"softmax_scale must be finite and fit float32, got {softmax_scale!r}"
        )
    return scale


def _require_tensor(name: str, value: object) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _check_int32_dims_and_tma(
    name: str,
    tensor: torch.Tensor,
    *,
    is_tma_cache: bool = False,
) -> None:
    if tensor.is_neg():
        raise ValueError(f"{name} must not be a lazy negative view")
    if tensor.is_conj():
        raise ValueError(f"{name} must not be a conjugate view")
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must use strided layout, got {tensor.layout}")
    if not tensor.is_meta and tensor.numel() > 0:
        storage = tensor.untyped_storage()
        storage_nbytes = int(storage.nbytes())
        storage_base = int(storage.data_ptr())
        interval = _tensor_byte_interval(tensor)
        if interval is not None:
            lo, hi = interval
            if (
                storage_nbytes <= 0
                or lo < storage_base
                or hi > storage_base + storage_nbytes
            ):
                raise ValueError(
                    f"{name} reaches outside its backing storage "
                    f"([{lo}, {hi}) vs [{storage_base}, {storage_base + storage_nbytes}))"
                )
    for axis, dim in enumerate(tensor.shape):
        if dim > _MAX_INT32:
            raise ValueError(
                f"{name}.shape[{axis}] ({dim}) exceeds int32 ABI limit {_MAX_INT32}"
            )
    if is_tma_cache:
        if tensor.shape[0] <= 0:
            raise ValueError(
                f"{name} must have non-empty outer capacity (shape[0] > 0)"
            )
        elem = int(tensor.element_size())
        for axis, st in enumerate(tensor.stride()[:-1]):
            if st < 0:
                raise ValueError(f"{name}.stride({axis}) must be non-negative")
            byte_stride = int(st) * elem
            if byte_stride >= _TMA_MAX_BYTE_STRIDE:
                raise ValueError(
                    f"{name}.stride({axis}) byte stride {byte_stride} exceeds TMA limit"
                )


def _check_no_internal_overlap(name: str, tensor: torch.Tensor) -> None:
    if tensor.numel() <= 1:
        return
    dims_strides: list[tuple[int, int]] = []
    for dim, st in zip(tensor.shape, tensor.stride()):
        if dim > 1:
            if st <= 0:
                raise ValueError(
                    f"writable tensor {name} must have strictly positive strides for "
                    f"non-singleton dimensions, got shape={tuple(tensor.shape)}, "
                    f"stride={tuple(tensor.stride())}"
                )
            dims_strides.append((int(st), int(dim)))
    dims_strides.sort(key=lambda pair: pair[0])
    # Fast path: ascending non-overlapping stride chain covers standard layouts.
    max_offset = 0
    chain_ok = True
    for st, dim in dims_strides:
        if st <= max_offset:
            chain_ok = False
            break
        max_offset += (dim - 1) * st
    if chain_ok:
        return
    # Exact fallback for non-monotone strided layouts (e.g. shape=(3, 2, 128),
    # strides=(256, 384, 1)): factor out the maximal contiguous inner prefix,
    # then sort and sweep the outer block starts when outer cardinality is bounded.
    inner_span = 1
    prefix_end = 0
    for idx, (st, dim) in enumerate(dims_strides):
        if st == inner_span:
            inner_span *= dim
            prefix_end = idx + 1
        else:
            break
    outer = dims_strides[prefix_end:]
    if outer and all(st >= inner_span for st, _ in outer):
        if len(outer) == 2:
            (st0, dim0), (st1, dim1) = outer
            g = math.gcd(st0, st1)
            if g >= inner_span:
                # Nonzero linear combinations have magnitude >= g >= inner_span;
                # collision occurs iff d0 * st0 + d1 * st1 == 0 has a nonzero solution.
                if not ((st1 // g) < dim0 and (st0 // g) < dim1):
                    return
            else:
                # Check smaller outer axis for any pair with |d0*st0 + d1*st1| < inner_span.
                if dim1 > dim0:
                    st0, dim0, st1, dim1 = st1, dim1, st0, dim0
                if dim1 <= 4096:
                    overlap = False
                    for d1 in range(1, dim1):
                        q_floor = (d1 * st1) // st0
                        for cand in (q_floor, q_floor + 1):
                            if cand < dim0 and abs(d1 * st1 - cand * st0) < inner_span:
                                overlap = True
                                break
                        if overlap:
                            break
                    if not overlap:
                        return
        outer_count = math.prod(dim for _, dim in outer)
        if outer_count <= 4096:
            offsets = [0]
            for st, dim in outer:
                offsets = [base + i * st for base in offsets for i in range(dim)]
            offsets.sort()
            if all(
                offsets[i + 1] - offsets[i] >= inner_span
                for i in range(len(offsets) - 1)
            ):
                return
    raise ValueError(
        f"writable tensor {name} has overlapping internal storage "
        f"(shape={tuple(tensor.shape)}, stride={tuple(tensor.stride())})"
    )


def _tensor_byte_interval(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    elem = int(tensor.element_size())
    base = int(tensor.data_ptr())
    lo = 0
    hi = 0
    for dim, st in zip(tensor.shape, tensor.stride()):
        if dim > 1:
            span = (int(dim) - 1) * int(st) * elem
            if span < 0:
                lo += span
            else:
                hi += span
    return base + lo, base + hi + elem


def _tensors_provably_disjoint_periodic(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two non-empty strided views are provably byte-disjoint by period.

    Handles interleaved layouts such as ``kv[:, 0]`` and ``kv[:, 1]`` from a
    packed ``[N, 2, P, Hkv, D]`` allocation where bounding intervals overlap.
    """
    ea = int(a.element_size())
    eb = int(b.element_size())
    a_dims = [(int(sz), int(st) * ea) for sz, st in zip(a.shape, a.stride()) if sz > 1]
    b_dims = [(int(sz), int(st) * eb) for sz, st in zip(b.shape, b.stride()) if sz > 1]
    if any(st < 0 for _, st in a_dims) or any(st < 0 for _, st in b_dims):
        return False
    periods = {st for _, st in a_dims if st > 0} | {st for _, st in b_dims if st > 0}
    lo_a = int(a.data_ptr())
    lo_b = int(b.data_ptr())
    for period in periods:
        valid = True
        inner_a = ea
        for sz, st in a_dims:
            if st == 0:
                continue
            if st < period:
                inner_a += (sz - 1) * st
            elif st % period != 0:
                valid = False
                break
        if not valid or inner_a >= period:
            continue
        inner_b = eb
        for sz, st in b_dims:
            if st == 0:
                continue
            if st < period:
                inner_b += (sz - 1) * st
            elif st % period != 0:
                valid = False
                break
        if not valid or inner_b >= period or inner_a + inner_b > period:
            continue
        dist_ab = (lo_b - lo_a) % period
        dist_ba = (lo_a - lo_b) % period
        if dist_ab >= inner_a and dist_ba >= inner_b:
            return True
    return False


def _check_writable_disjoint(
    writable: tuple[tuple[str, torch.Tensor], ...],
    all_operands: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    intervals: dict[str, tuple[int, int] | None] = {}
    for name, tensor in all_operands:
        intervals[name] = _tensor_byte_interval(tensor)
    for w_name, w_tensor in writable:
        _check_no_internal_overlap(w_name, w_tensor)
        w_iv = intervals[w_name]
        if w_iv is None:
            continue
        w_lo, w_hi = w_iv
        for o_name, o_tensor in all_operands:
            if o_name == w_name or o_tensor.device != w_tensor.device:
                continue
            o_iv = intervals[o_name]
            if o_iv is None:
                continue
            o_lo, o_hi = o_iv
            if w_lo < o_hi and o_lo < w_hi:
                if _tensors_provably_disjoint_periodic(w_tensor, o_tensor):
                    continue
                raise ValueError(
                    f"writable tensor {w_name} must not overlap operand {o_name}"
                )


def _has_forward_tangent(tensor: torch.Tensor) -> bool:
    _, tangent = torch.autograd.forward_ad.unpack_dual(tensor)
    return tangent is not None


def _check_autograd_contract(
    writable: tuple[tuple[str, torch.Tensor], ...],
    all_operands: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    for name, tensor in all_operands:
        if _has_forward_tangent(tensor):
            raise RuntimeError(
                f"relative_decode does not support forward-mode autograd ({name} is a dual tensor)"
            )
    for name, tensor in writable:
        if tensor.requires_grad:
            raise RuntimeError(
                f"relative_decode does not support autograd on writable tensor {name}"
            )
        if (
            tensor.numel() > 0
            and tensor.is_inference()
            and not torch.is_inference_mode_enabled()
        ):
            raise RuntimeError(
                f"Cannot mutate inference tensor {name} outside torch.inference_mode()"
            )
    if torch.is_grad_enabled():
        for name, tensor in all_operands:
            if tensor.requires_grad:
                raise RuntimeError(
                    f"relative_decode is inference-only and does not support autograd "
                    f"({name}.requires_grad=True under grad mode)"
                )


def _bump_versions(tensors: tuple[torch.Tensor, ...]) -> None:
    for tensor in tensors:
        if tensor.numel() > 0 and not tensor.is_inference():
            torch.autograd.graph.increment_version(tensor)


def _forward_kernel(query: RelativeDecodeQuery, config: RelativeDecodeConfig):
    from ._kernel import RelativeDecodeKernel

    return RelativeDecodeKernel(
        group_size=query.group_size,
        max_q_per_req=query.max_q_per_req,
        head_dim=query.head_dim,
        is_window=query.is_window,
        commit_ring=query.commit_ring,
        page_or_window=query.page_or_window,
        window_left=query.window_left,
        rel_extent=query.rel_extent,
        split_kv=config.split_kv,
        stage_rows=config.stage_rows,
        num_stages=config.num_stages,
        num_consumer_warps=config.num_consumer_warps,
        min_tiles_per_split=config.min_tiles_per_split,
    )


def _merge_kernel(query: RelativeDecodeQuery, config: RelativeDecodeConfig):
    from ._kernel import RelativeDecodeMergeKernel

    return RelativeDecodeMergeKernel(
        num_q_heads=query.num_q_heads,
        max_q_per_req=query.max_q_per_req,
        is_window=query.is_window,
        commit_ring=query.commit_ring,
        page_or_window=query.page_or_window,
        window_left=query.window_left,
        stage_rows=config.stage_rows,
        min_tiles_per_split=config.min_tiles_per_split,
    )


@program_cache(scope="preparation")
def compile_relative_decode(query_payload, config_payload, ordinal):
    """Compile the forward kernel (and split merge) from metadata only."""
    idx = _validate_cuda_ordinal(ordinal, name="ordinal")
    query = RelativeDecodeQuery(**dict(query_payload))
    config = RelativeDecodeConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    key = compile_key(TUNING, query, config)
    programs = {}
    with torch.cuda.device(idx):
        stream = cuda.CUstream(0)
        fwd_args = [
            fake_operand(dt, rank, align) for _, rank, dt, align in _FORWARD_OPERANDS
        ]
        programs["forward"] = b12x_compile(
            _forward_kernel(query, config),
            *fwd_args,
            Float32(1.0),
            stream,
            compile_spec=KernelCompileSpec.from_key(_FORWARD_ID, _COMPILE_VERSION, key),
        )
        if config.split_kv:
            merge_args = [
                fake_operand(dt, rank, align) for _, rank, dt, align in _MERGE_OPERANDS
            ]
            programs["merge"] = b12x_compile(
                _merge_kernel(query, config),
                *merge_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MERGE_ID, _COMPILE_VERSION, key
                ),
            )
    return programs


def scratch_specs(query: RelativeDecodeQuery, config: RelativeDecodeConfig, device):
    """FP32 split partials sized for the layer family's row capacity."""
    if isinstance(device, str) and device == "cpu":
        dev = torch.device("cpu")
    elif isinstance(device, torch.device) and device.type == "cpu":
        dev = device
    else:
        dev = _resolve_cuda_device(device, name="device", check_available=False)
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    return relative_scratch_specs(
        "relative_decode",
        split_kv=config.split_kv,
        max_total_q=query.max_total_q,
        num_q_heads=query.num_q_heads,
        max_splits=config.max_splits,
        head_dim=query.head_dim,
        device=dev,
        lse_last_dim=2,
        o_alignment=16,
        lse_alignment=8,
    )


def _normalize_scratch_buffer(
    name: str,
    buf: object,
    *,
    expected_shape: tuple[int, ...],
    device: torch.device,
    align: int,
) -> torch.Tensor:
    tensor = _require_tensor(name, buf)
    _check_int32_dims_and_tma(name, tensor)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in (torch.float32, torch.uint8):
        raise ValueError(f"{name} must have dtype float32 or uint8, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    expected_bytes = math.prod(expected_shape) * 4
    if tensor.nbytes != expected_bytes:
        raise ValueError(
            f"{name} byte size {tensor.nbytes} must equal {expected_bytes} "
            f"for float32 shape {expected_shape}"
        )
    if tensor.data_ptr() % align != 0:
        raise ValueError(f"{name} must be {align}-byte aligned")
    if tensor.dtype == torch.float32:
        return tensor.view(expected_shape)
    return tensor.view(torch.float32).view(expected_shape)


def _to_kernel_operand(tensor: torch.Tensor, dtype, align: int):
    # DLPack rejects tensors with requires_grad=True; autograd checks already ran.
    raw = tensor.detach() if tensor.requires_grad else tensor
    return kernel_operand(raw, dtype, align)


def _tensor_layout_signature(tensors: tuple[torch.Tensor, ...]) -> tuple:
    return tuple(
        (
            id(t),
            t.data_ptr(),
            t.untyped_storage().data_ptr(),
            t.untyped_storage().nbytes(),
            t.storage_offset(),
            tuple(t.shape),
            tuple(t.stride()),
            t.dtype,
            t.device,
            t.requires_grad,
            t.is_inference(),
            t.is_neg(),
            t.is_conj(),
        )
        for t in tensors
    )


@dataclass(frozen=True, kw_only=True)
class Binding:
    plan: Plan
    q: torch.Tensor
    new_k: torch.Tensor
    new_v: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    staged_k: torch.Tensor
    staged_v: torch.Tensor
    page_table: torch.Tensor
    state_rows: torch.Tensor
    starts: torch.Tensor
    cu_seqlens_q: torch.Tensor
    bias: torch.Tensor
    gate: torch.Tensor
    sink: torch.Tensor
    gated: torch.Tensor
    o_part: torch.Tensor
    lse_part: torch.Tensor
    softmax_scale: float
    _validated_state_id: int | None = field(default=None, repr=False, compare=False)
    _validated_scale: float | None = field(default=None, repr=False, compare=False)
    _validated_sig: tuple | None = field(default=None, repr=False, compare=False)
    _validated_raw_scratch: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, repr=False, compare=False
    )
    _validated_raw_sink: torch.Tensor | None = field(
        default=None, repr=False, compare=False
    )
    _validated_sink_view: torch.Tensor | None = field(
        default=None, repr=False, compare=False
    )
    _validated_sink_view_layout: tuple[tuple[int, ...], tuple[int, ...]] | None = field(
        default=None, repr=False, compare=False
    )
    _validated_prepared: object | None = field(default=None, repr=False, compare=False)
    _has_grad_operand: bool = field(default=True, repr=False, compare=False)
    _has_inference_writable: bool = field(default=True, repr=False, compare=False)


@dataclass(frozen=True)
class PreparedRelativeDecode:
    query: RelativeDecodeQuery
    config: RelativeDecodeConfig
    device: torch.device
    programs: dict
    dummy_part: tuple[torch.Tensor, torch.Tensor]
    dummy_staged: torch.Tensor
    dummy_page_table: torch.Tensor
    dummy_state_rows: torch.Tensor
    o_part_shape: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    lse_part_shape: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    _seen_prepared: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.config.split_kv:
            q = self.query
            c = self.config
            object.__setattr__(
                self,
                "o_part_shape",
                (q.max_total_q, q.num_q_heads, c.max_splits, q.head_dim),
            )
            object.__setattr__(
                self,
                "lse_part_shape",
                (q.max_total_q, q.num_q_heads, c.max_splits, 2),
            )

    def _validate_and_normalize_operands(
        self,
        *,
        plan: Plan,
        q: object,
        new_k: object,
        new_v: object,
        k_cache: object,
        v_cache: object,
        starts: object,
        cu_seqlens_q: object,
        bias: object,
        gate: object,
        sink: object,
        gated: object,
        staged_k: object | None,
        staged_v: object | None,
        page_table: object | None,
        state_rows: object | None,
        softmax_scale: object | None,
        scratch: object | None = None,
        o_part: object | None = None,
        lse_part: object | None = None,
        already_bound: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        float,
        tuple[torch.Tensor, torch.Tensor] | None,
        bool,
        bool,
    ]:
        if not isinstance(plan, Plan):
            raise TypeError(f"plan must be a Plan, got {type(plan).__name__}")
        if plan.component_id != _COMPONENT:
            raise ValueError(
                f"plan is for component {plan.component_id!r}, expected {_COMPONENT!r}"
            )
        prepared = plan._prepared
        expected_prepared = self._seen_prepared
        if prepared is not None:
            if prepared.closed:
                raise RuntimeError("relative_decode plan has been closed")
            if prepared.state is not self:
                raise ValueError("binding plan does not match this prepared state")
            if expected_prepared is None:
                object.__setattr__(self, "_seen_prepared", prepared)
            elif prepared is not expected_prepared:
                raise ValueError("binding plan does not match this prepared state")
        elif expected_prepared is not None:
            raise RuntimeError("relative_decode plan has been closed")

        query, cfg = self.query, self.config
        q_t = _require_tensor("q", q)
        new_k_t = _require_tensor("new_k", new_k)
        new_v_t = _require_tensor("new_v", new_v)
        k_cache_t = _require_tensor("k_cache", k_cache)
        v_cache_t = _require_tensor("v_cache", v_cache)
        starts_t = _require_tensor("starts", starts)
        cu_seqlens_q_t = _require_tensor("cu_seqlens_q", cu_seqlens_q)
        bias_t = _require_tensor("bias", bias)
        gate_t = _require_tensor("gate", gate)
        sink_t = _require_tensor("sink", sink)
        gated_t = _require_tensor("gated", gated)

        if starts_t.ndim != 1:
            raise ValueError(f"starts must be 1-D, got rank {starts_t.ndim}")
        batch = int(starts_t.shape[0])
        if not 0 < batch <= query.max_batch:
            raise ValueError(
                f"batch {batch} exceeds planned max_batch {query.max_batch}"
            )
        if tuple(cu_seqlens_q_t.shape) != (batch + 1,):
            raise ValueError("cu_seqlens_q shape disagrees with starts")

        if q_t.ndim != 3:
            raise ValueError(f"q must be 3-D, got rank {q_t.ndim}")
        total_q = int(q_t.shape[0])
        if not 0 < total_q <= query.max_total_q:
            raise ValueError(f"q rows {total_q} must be in [1, {query.max_total_q}]")
        if tuple(q_t.shape[1:]) != (query.num_q_heads, query.head_dim):
            raise ValueError(
                f"q trailing shape must be ({query.num_q_heads}, {query.head_dim}), "
                f"got {tuple(q_t.shape[1:])}"
            )
        if tuple(gate_t.shape) != tuple(q_t.shape):
            raise ValueError(
                f"gate shape {tuple(gate_t.shape)} must match q shape {tuple(q_t.shape)}"
            )
        if tuple(gated_t.shape) != tuple(q_t.shape):
            raise ValueError(
                f"gated shape {tuple(gated_t.shape)} must match q shape {tuple(q_t.shape)}"
            )
        expected_kv_shape = (total_q, query.num_kv_heads, query.head_dim)
        if tuple(new_k_t.shape) != expected_kv_shape:
            raise ValueError(
                f"new_k shape must be {expected_kv_shape}, got {tuple(new_k_t.shape)}"
            )
        if tuple(new_v_t.shape) != expected_kv_shape:
            raise ValueError(
                f"new_v shape must be {expected_kv_shape}, got {tuple(new_v_t.shape)}"
            )
        # The kernel reads bias[:, :, :caps.rel_extent] for distances 0 <= d < rel_extent
        # while permitting wider backing tables.
        if (
            bias_t.ndim != 3
            or tuple(bias_t.shape[:2]) != (total_q, query.num_q_heads)
            or bias_t.shape[2] < query.rel_extent
        ):
            raise ValueError(
                f"bias must have shape ({total_q}, {query.num_q_heads}, >= {query.rel_extent}), "
                f"got {tuple(bias_t.shape)}"
            )
        sink_norm = validate_and_normalize_sink(
            sink_t, total_q=total_q, num_q_heads=query.num_q_heads
        )

        if query.is_window:
            if state_rows is None:
                raise ValueError("windowed relative_decode requires state_rows [B]")
            state_rows_t = _require_tensor("state_rows", state_rows)
            if tuple(state_rows_t.shape) != (batch,):
                raise ValueError("windowed relative_decode requires state_rows [B]")
            page_table_t = (
                self.dummy_page_table
                if page_table is None
                else _require_tensor("page_table", page_table)
            )
            if not query.commit_ring:
                if staged_k is None or staged_v is None:
                    raise ValueError(
                        "uncommitted windowed relative_decode requires staged_k/staged_v"
                    )
                staged_k_t = _require_tensor("staged_k", staged_k)
                staged_v_t = _require_tensor("staged_v", staged_v)
                if staged_k_t.shape != staged_v_t.shape:
                    raise ValueError("staged_k and staged_v shapes must match")
                if (
                    staged_k_t.ndim != 4
                    or staged_k_t.shape[0] < batch
                    or staged_k_t.shape[1] < query.page_or_window + query.max_q_per_req
                    or tuple(staged_k_t.shape[2:])
                    != (query.num_kv_heads, query.head_dim)
                ):
                    raise ValueError(
                        "staged_k/staged_v must have shape "
                        f"(>= {batch}, >= {query.page_or_window + query.max_q_per_req}, "
                        f"{query.num_kv_heads}, {query.head_dim}), got {tuple(staged_k_t.shape)}"
                    )
            else:
                staged_k_t = (
                    self.dummy_staged
                    if staged_k is None
                    else _require_tensor("staged_k", staged_k)
                )
                staged_v_t = (
                    self.dummy_staged
                    if staged_v is None
                    else _require_tensor("staged_v", staged_v)
                )
        else:
            if page_table is None:
                raise ValueError(
                    "paged relative_decode requires page_table [B, max_pages]"
                )
            page_table_t = _require_tensor("page_table", page_table)
            if (
                page_table_t.ndim != 2
                or page_table_t.shape[0] != batch
                or page_table_t.shape[1] < 1
            ):
                raise ValueError(
                    "paged relative_decode requires page_table [B, max_pages]"
                )
            state_rows_t = (
                self.dummy_state_rows
                if state_rows is None
                else _require_tensor("state_rows", state_rows)
            )
            staged_k_t = (
                self.dummy_staged
                if staged_k is None
                else _require_tensor("staged_k", staged_k)
            )
            staged_v_t = (
                self.dummy_staged
                if staged_v is None
                else _require_tensor("staged_v", staged_v)
            )

        tensors = {
            "q": q_t,
            "new_k": new_k_t,
            "new_v": new_v_t,
            "k_cache": k_cache_t,
            "v_cache": v_cache_t,
            "staged_k": staged_k_t,
            "staged_v": staged_v_t,
            "page_table": page_table_t,
            "state_rows": state_rows_t,
            "starts": starts_t,
            "cu_seqlens_q": cu_seqlens_q_t,
            "bias": bias_t,
            "gate": gate_t,
            "sink": sink_norm,
            "gated": gated_t,
        }
        aligned_stride_names = {
            "q",
            "new_k",
            "new_v",
            "k_cache",
            "v_cache",
            "gate",
            "gated",
        }
        if query.is_window and not query.commit_ring:
            aligned_stride_names.update(("staged_k", "staged_v"))
        for name, rank, dt, align in _FORWARD_OPERANDS:
            if name in tensors:
                t_obj = tensors[name]
                _check_int32_dims_and_tma(
                    name, t_obj, is_tma_cache=name in ("k_cache", "v_cache")
                )
                validate_operand(
                    name,
                    t_obj,
                    device=self.device,
                    rank=rank,
                    dtype=dt,
                    align=align,
                    aligned_strides=name in aligned_stride_names,
                )

        if tuple(k_cache_t.shape[1:]) != (
            query.page_or_window,
            query.num_kv_heads,
            query.head_dim,
        ):
            raise ValueError("k_cache shape disagrees with plan")
        if k_cache_t.shape != v_cache_t.shape:
            raise ValueError("k_cache and v_cache shapes must match")

        raw_o_part: torch.Tensor | None = None
        raw_lse_part: torch.Tensor | None = None
        if already_bound:
            if cfg.split_kv:
                assert self.o_part_shape is not None and self.lse_part_shape is not None
                raw_o_part = _require_tensor("o_part", o_part)
                raw_lse_part = _require_tensor("lse_part", lse_part)
                o_part_t = _normalize_scratch_buffer(
                    "o_part",
                    raw_o_part,
                    expected_shape=self.o_part_shape,
                    device=self.device,
                    align=16,
                )
                lse_part_t = _normalize_scratch_buffer(
                    "lse_part",
                    raw_lse_part,
                    expected_shape=self.lse_part_shape,
                    device=self.device,
                    align=8,
                )
            else:
                o_part_t = _require_tensor("o_part", o_part)
                lse_part_t = _require_tensor("lse_part", lse_part)
                _check_int32_dims_and_tma("o_part", o_part_t)
                _check_int32_dims_and_tma("lse_part", lse_part_t)
                validate_operand(
                    "o_part",
                    o_part_t,
                    device=self.device,
                    rank=4,
                    dtype=cutlass.Float32,
                    align=16,
                )
                validate_operand(
                    "lse_part",
                    lse_part_t,
                    device=self.device,
                    rank=4,
                    dtype=cutlass.Float32,
                    align=8,
                )
        else:
            if cfg.split_kv:
                assert self.o_part_shape is not None and self.lse_part_shape is not None
                if scratch is None or isinstance(scratch, torch.Tensor):
                    raise TypeError(
                        "split relative_decode requires a 2-buffer scratch sequence"
                    )
                buffers = tuple(scratch)
                if len(buffers) != 2:
                    raise ValueError("split relative_decode binds two scratch buffers")
                raw_o_part = _require_tensor("o_part", buffers[0])
                raw_lse_part = _require_tensor("lse_part", buffers[1])
                o_part_t = _normalize_scratch_buffer(
                    "o_part",
                    raw_o_part,
                    expected_shape=self.o_part_shape,
                    device=self.device,
                    align=16,
                )
                lse_part_t = _normalize_scratch_buffer(
                    "lse_part",
                    raw_lse_part,
                    expected_shape=self.lse_part_shape,
                    device=self.device,
                    align=8,
                )
            else:
                if scratch is not None:
                    if isinstance(scratch, torch.Tensor):
                        raise ValueError(
                            "non-split relative_decode expects empty scratch"
                        )
                    if len(tuple(scratch)) != 0:
                        raise ValueError(
                            "non-split relative_decode expects empty scratch"
                        )
                o_part_t, lse_part_t = self.dummy_part

        scale = _validate_softmax_scale(softmax_scale, query.head_dim)

        # Build mode-dependent active and writable operand sets for aliasing & AD checks.
        active_list: list[tuple[str, torch.Tensor]] = [
            ("q", q_t),
            ("new_k", new_k_t),
            ("new_v", new_v_t),
            ("k_cache", k_cache_t),
            ("v_cache", v_cache_t),
            ("starts", starts_t),
            ("cu_seqlens_q", cu_seqlens_q_t),
            ("bias", bias_t),
            ("gate", gate_t),
            ("sink", sink_t),
            ("gated", gated_t),
        ]
        writable_list: list[tuple[str, torch.Tensor]] = [("gated", gated_t)]
        if query.is_window:
            active_list.append(("state_rows", state_rows_t))
            if query.commit_ring:
                writable_list.extend((("k_cache", k_cache_t), ("v_cache", v_cache_t)))
            else:
                active_list.extend((("staged_k", staged_k_t), ("staged_v", staged_v_t)))
                writable_list.extend(
                    (("staged_k", staged_k_t), ("staged_v", staged_v_t))
                )
        else:
            active_list.append(("page_table", page_table_t))
            writable_list.extend((("k_cache", k_cache_t), ("v_cache", v_cache_t)))
        if cfg.split_kv:
            # Check raw caller scratch tensors so dtype-reinterpretation views cannot
            # drop requires_grad or forward-AD metadata before autograd validation.
            assert raw_o_part is not None and raw_lse_part is not None
            active_list.extend((("o_part", raw_o_part), ("lse_part", raw_lse_part)))
            writable_list.extend((("o_part", raw_o_part), ("lse_part", raw_lse_part)))

        active_tuple = tuple(active_list)
        writable_tuple = tuple(writable_list)
        _check_writable_disjoint(writable_tuple, active_tuple)
        _check_autograd_contract(writable_tuple, active_tuple)

        raw_scratch = (
            (raw_o_part, raw_lse_part)
            if (cfg.split_kv and raw_o_part is not None and raw_lse_part is not None)
            else None
        )
        has_grad = any(t.requires_grad for _, t in active_tuple)
        has_inf_writable = any(t.is_inference() for _, t in writable_tuple)
        return (
            sink_norm,
            staged_k_t,
            staged_v_t,
            page_table_t,
            state_rows_t,
            o_part_t,
            lse_part_t,
            scale,
            raw_scratch,
            has_grad,
            has_inf_writable,
        )

    @staticmethod
    def _binding_tensors_for_sig(
        binding: Binding,
        raw_scratch: tuple[torch.Tensor, torch.Tensor] | None,
        raw_sink: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        base = (
            binding.q,
            binding.new_k,
            binding.new_v,
            binding.k_cache,
            binding.v_cache,
            binding.staged_k,
            binding.staged_v,
            binding.page_table,
            binding.state_rows,
            binding.starts,
            binding.cu_seqlens_q,
            binding.bias,
            binding.gate,
            binding.sink,
            binding.gated,
            binding.o_part,
            binding.lse_part,
        )
        if raw_sink is not None and raw_sink is not binding.sink:
            base = (*base, raw_sink)
        if raw_scratch is not None:
            base = (*base, raw_scratch[0], raw_scratch[1])
        return base

    def _fast_path_valid(self, binding: Binding) -> bool:
        if binding._validated_state_id != id(self) or binding._validated_sig is None:
            return False
        plan = binding.plan
        if not isinstance(plan, Plan) or plan.component_id != _COMPONENT:
            return False
        prepared = plan._prepared
        expected_prepared = (
            binding._validated_prepared
            if binding._validated_prepared is not None
            else self._seen_prepared
        )
        if prepared is None:
            if expected_prepared is not None:
                return False
        elif prepared.closed or prepared.state is not self:
            return False
        elif expected_prepared is not None and prepared is not expected_prepared:
            return False
        elif self._seen_prepared is None:
            object.__setattr__(self, "_seen_prepared", prepared)
        if (
            type(binding.softmax_scale) is not float
            or binding.softmax_scale != binding._validated_scale
        ):
            return False
        if torch.autograd.forward_ad._current_level >= 0:
            return False
        if torch.is_grad_enabled() and binding._has_grad_operand:
            return False
        if not torch.is_inference_mode_enabled() and binding._has_inference_writable:
            return False
        tensors = self._binding_tensors_for_sig(
            binding, binding._validated_raw_scratch, binding._validated_raw_sink
        )
        if any(not isinstance(t, torch.Tensor) for t in tensors):
            return False
        return _tensor_layout_signature(tensors) == binding._validated_sig

    def bind(
        self,
        *,
        plan: Plan,
        scratch,
        q: torch.Tensor,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        starts: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        bias: torch.Tensor,
        gate: torch.Tensor,
        sink: torch.Tensor,
        gated: torch.Tensor,
        staged_k: torch.Tensor | None = None,
        staged_v: torch.Tensor | None = None,
        page_table: torch.Tensor | None = None,
        state_rows: torch.Tensor | None = None,
        softmax_scale: float | None = None,
    ) -> Binding:
        (
            sink_norm,
            staged_k_t,
            staged_v_t,
            page_table_t,
            state_rows_t,
            o_part_t,
            lse_part_t,
            scale,
            raw_scratch,
            has_grad,
            has_inf_writable,
        ) = self._validate_and_normalize_operands(
            plan=plan,
            scratch=scratch,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=gated,
            staged_k=staged_k,
            staged_v=staged_v,
            page_table=page_table,
            state_rows=state_rows,
            softmax_scale=softmax_scale,
            already_bound=False,
        )
        binding = Binding(
            plan=plan,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            staged_k=staged_k_t,
            staged_v=staged_v_t,
            page_table=page_table_t,
            state_rows=state_rows_t,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink_norm,
            gated=gated,
            o_part=o_part_t,
            lse_part=lse_part_t,
            softmax_scale=scale,
            _validated_state_id=id(self),
            _validated_scale=scale,
            _validated_raw_scratch=raw_scratch,
            _validated_raw_sink=sink if sink is not sink_norm else None,
            _validated_sink_view=sink_norm if sink is not sink_norm else None,
            _validated_sink_view_layout=(
                (tuple(sink_norm.shape), tuple(sink_norm.stride()))
                if sink is not sink_norm
                else None
            ),
            _validated_prepared=plan._prepared,
            _has_grad_operand=has_grad,
            _has_inference_writable=has_inf_writable,
        )
        sig = _tensor_layout_signature(
            self._binding_tensors_for_sig(
                binding, binding._validated_raw_scratch, binding._validated_raw_sink
            )
        )
        object.__setattr__(binding, "_validated_sig", sig)
        return binding

    def run(self, binding: Binding) -> torch.Tensor:
        if not isinstance(binding, Binding):
            raise TypeError("binding must be relative_decode.Binding")
        if self._fast_path_valid(binding):
            sink_norm = binding.sink
            staged_k_t = binding.staged_k
            staged_v_t = binding.staged_v
            page_table_t = binding.page_table
            state_rows_t = binding.state_rows
            o_part_t = binding.o_part
            lse_part_t = binding.lse_part
            scale = binding.softmax_scale
        else:
            if binding._validated_prepared is not None:
                if binding._validated_prepared.closed:
                    raise RuntimeError("relative_decode plan has been closed")
                if (
                    isinstance(binding.plan, Plan)
                    and binding.plan._prepared is not binding._validated_prepared
                ):
                    if binding.plan._prepared is None:
                        raise RuntimeError("relative_decode plan has been closed")
                    raise ValueError("binding plan does not match this prepared state")
            (
                sink_norm,
                staged_k_t,
                staged_v_t,
                page_table_t,
                state_rows_t,
                o_part_t,
                lse_part_t,
                scale,
                _,
                _,
                _,
            ) = self._validate_and_normalize_operands(
                plan=binding.plan,
                q=binding.q,
                new_k=binding.new_k,
                new_v=binding.new_v,
                k_cache=binding.k_cache,
                v_cache=binding.v_cache,
                starts=binding.starts,
                cu_seqlens_q=binding.cu_seqlens_q,
                bias=binding.bias,
                gate=binding.gate,
                sink=binding.sink,
                gated=binding.gated,
                staged_k=binding.staged_k,
                staged_v=binding.staged_v,
                page_table=binding.page_table,
                state_rows=binding.state_rows,
                softmax_scale=binding.softmax_scale,
                o_part=binding.o_part,
                lse_part=binding.lse_part,
                already_bound=True,
            )
            if (
                binding._validated_raw_sink is not None
                and binding._validated_state_id == id(self)
                and binding.sink is binding._validated_sink_view
                and binding._validated_sink_view_layout
                == (tuple(binding.sink.shape), tuple(binding.sink.stride()))
                and binding.sink.untyped_storage().data_ptr()
                == binding._validated_raw_sink.untyped_storage().data_ptr()
                and binding.sink.data_ptr() == binding._validated_raw_sink.data_ptr()
                and binding.sink.storage_offset()
                == binding._validated_raw_sink.storage_offset()
            ):
                _check_autograd_contract((), (("sink", binding._validated_raw_sink),))
            if (
                self.config.split_kv
                and binding._validated_raw_scratch is not None
                and binding._validated_state_id == id(self)
            ):
                raw_o, raw_lse = binding._validated_raw_scratch
                extra_writable: list[tuple[str, torch.Tensor]] = []
                if (
                    isinstance(raw_o, torch.Tensor)
                    and raw_o.untyped_storage().data_ptr()
                    == o_part_t.untyped_storage().data_ptr()
                ):
                    extra_writable.append(("o_part", raw_o))
                if (
                    isinstance(raw_lse, torch.Tensor)
                    and raw_lse.untyped_storage().data_ptr()
                    == lse_part_t.untyped_storage().data_ptr()
                ):
                    extra_writable.append(("lse_part", raw_lse))
                if extra_writable:
                    extra_t = tuple(extra_writable)
                    _check_autograd_contract(extra_t, extra_t)
        exec_tensors = {
            "q": binding.q,
            "new_k": binding.new_k,
            "new_v": binding.new_v,
            "k_cache": binding.k_cache,
            "v_cache": binding.v_cache,
            "staged_k": staged_k_t,
            "staged_v": staged_v_t,
            "page_table": page_table_t,
            "state_rows": state_rows_t,
            "starts": binding.starts,
            "cu_seqlens_q": binding.cu_seqlens_q,
            "bias": binding.bias,
            "gate": binding.gate,
            "sink": sink_norm,
            "gated": binding.gated,
            "o_part": o_part_t,
            "lse_part": lse_part_t,
        }
        fwd_mutated: list[torch.Tensor] = []
        if not self.query.is_window or self.query.commit_ring:
            fwd_mutated.extend((binding.k_cache, binding.v_cache))
        else:
            fwd_mutated.extend((staged_k_t, staged_v_t))
        if self.config.split_kv:
            fwd_mutated.extend((o_part_t, lse_part_t))
        else:
            fwd_mutated.append(binding.gated)

        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            run_compiled(
                self.programs["forward"],
                (
                    *(
                        _to_kernel_operand(exec_tensors[name], dt, align)
                        for name, _, dt, align in _FORWARD_OPERANDS
                    ),
                    Float32(scale),
                    stream,
                ),
            )
            _bump_versions(tuple(fwd_mutated))
            if self.config.split_kv:
                run_compiled(
                    self.programs["merge"],
                    (
                        *(
                            _to_kernel_operand(exec_tensors[name], dt, align)
                            for name, _, dt, align in _MERGE_OPERANDS
                        ),
                        stream,
                    ),
                )
                _bump_versions((binding.gated,))
        return binding.gated


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be relative_decode.Caps")
    invocation = FrozenMapping(invocation or {})
    if invocation:
        raise ValueError("relative_decode declarations carry no invocation metadata")
    device = _resolve_cuda_device(caps.device, name="caps.device")
    num_q_heads = _require_exact_int("num_q_heads", caps.num_q_heads)
    num_kv_heads = _require_exact_int("num_kv_heads", caps.num_kv_heads)
    head_dim = _require_exact_int("head_dim", caps.head_dim)
    is_window = _require_exact_bool("is_window", caps.is_window)
    commit_ring = _require_exact_bool("commit_ring", caps.commit_ring)
    page_or_window = _require_exact_int("page_or_window", caps.page_or_window)
    window_left = _require_exact_int("window_left", caps.window_left)
    rel_extent = _require_exact_int("rel_extent", caps.rel_extent)
    max_batch = _require_exact_int("max_batch", caps.max_batch)
    max_q_per_req = _require_exact_int("max_q_per_req", caps.max_q_per_req)
    max_total_q = (
        _require_exact_int("max_total_q", caps.max_total_q)
        if caps.max_total_q is not None
        else max_batch * max_q_per_req
    )
    if override is not None and not isinstance(override, RelativeDecodeConfig):
        raise TypeError(
            f"override must be RelativeDecodeConfig or None, got {type(override).__name__}"
        )
    sm_count = _require_exact_int("sm_count", int(get_active_sm_count(device)))
    query = RelativeDecodeQuery(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        is_window=is_window,
        commit_ring=commit_ring,
        page_or_window=page_or_window,
        window_left=window_left,
        rel_extent=rel_extent,
        max_batch=max_batch,
        max_q_per_req=max_q_per_req,
        max_total_q=max_total_q,
        sm_count=sm_count,
    )
    TUNING.validate_query(query, None)
    if override is not None:
        TUNING.validate_config(query, override, None)
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, detected):
        TUNING.validate_config(query, config, None)
        return (
            CompileJob.create(
                "b12x.attention.relative_decode._preparation:compile_relative_decode",
                compile_query,
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, detected):
        TUNING.validate_config(query, config, None)
        try:
            plan_in_scope = current_plan()
        except RuntimeError:
            plan_in_scope = None
        if plan_in_scope is not None:
            installed = plan_in_scope._prepared
            if (
                installed is not None
                and isinstance(installed.state, PreparedRelativeDecode)
                and installed.state._seen_prepared is None
            ):
                object.__setattr__(installed.state, "_seen_prepared", installed)
        ordinal = _validate_cuda_ordinal(
            detected.ordinal, name="detected.ordinal", check_available=False
        )
        return MemoryRequirements(
            scratch=scratch_specs(query, config, torch.device("cuda", ordinal))
        )

    def materialize(selection, detected):
        config = selection.config
        TUNING.validate_config(query, config, None)
        ordinal = _validate_cuda_ordinal(detected.ordinal, name="detected.ordinal")
        dev = torch.device("cuda", ordinal)
        with torch.cuda.device(dev):
            programs = compile_relative_decode(compile_query, config.to_dict(), ordinal)
            load_programs(programs)
            state = PreparedRelativeDecode(
                query=query,
                config=config,
                device=dev,
                programs=programs,
                dummy_part=make_dummy_part(
                    query.num_q_heads, query.head_dim, dev, lse_last_dim=2
                ),
                dummy_staged=allocate_constant(
                    (1, 1, query.num_kv_heads, query.head_dim),
                    dtype=torch.uint8,
                    device=dev,
                ).zero_(),
                dummy_page_table=allocate_constant(
                    (1, 1), dtype=torch.int32, device=dev
                ).zero_(),
                dummy_state_rows=allocate_constant(
                    (1,), dtype=torch.int64, device=dev
                ).zero_(),
            )
            return attach_programs(state, *programs.values())

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=device,
    )


__all__ = [
    "Binding",
    "PreparedRelativeDecode",
    "compile_relative_decode",
    "make_plan",
    "scratch_specs",
]
