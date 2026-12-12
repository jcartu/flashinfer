"""Single-launch SM120 3D axial RoPE with optional per-head QK RMSNorm.

Positions outside a table's extent leave that axis unrotated, including on replay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64

from b12x._lib.compile_plan import (
    attach_programs,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_HEAD_DIM = 128
_THREADS = _HEAD_DIM // 2
_PROGRAM_CACHE: dict[tuple[object, ...], _Program] = {}
_PROGRAM_CACHE_LOCK = RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)
_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
}


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _boolean(value: bool, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be boolean")
    return value


def _axes_dims(axes_dims: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(axes_dims, tuple) or len(axes_dims) != 3:
        raise ValueError("axes_dims must contain exactly three even integers")
    if any(type(width) is not int or width <= 0 or width % 2 for width in axes_dims):
        raise ValueError("axes_dims must contain exactly three positive even integers")
    if sum(axes_dims) != _HEAD_DIM:
        raise ValueError(f"axes_dims must sum to {_HEAD_DIM}")
    return axes_dims


class Fused3dAxialRopeQkNormKernel:
    """One CTA per token/head, with FP32 normalization and interleaved rotation."""

    def __init__(
        self,
        q_heads: int,
        kv_heads: int,
        axes_dims: tuple[int, int, int] = (32, 48, 48),
        *,
        dtype: torch.dtype = torch.bfloat16,
        eps: float = 1e-6,
        qk_norm: bool = True,
        weighted: bool = True,
        fast_math: bool = False,
        incoming_pdl: bool = False,
        release_dependents: bool = False,
    ) -> None:
        self.q_heads = _positive_int(q_heads, "q_heads")
        self.kv_heads = _positive_int(kv_heads, "kv_heads")
        if self.q_heads + self.kv_heads > 65535:
            raise ValueError("combined head count exceeds the CUDA grid y limit")
        self.axes_dims = _axes_dims(axes_dims)
        if dtype not in _DTYPES:
            raise TypeError("dtype must be BF16, FP16, or FP32")
        self.dtype = dtype
        self.eps = float(eps)
        if not math.isfinite(self.eps) or self.eps < 0:
            raise ValueError("eps must be finite and nonnegative")
        self.qk_norm = _boolean(qk_norm, "qk_norm")
        self.weighted = _boolean(weighted, "weighted") and self.qk_norm
        self.fast_math = _boolean(fast_math, "fast_math")
        self.incoming_pdl = _boolean(incoming_pdl, "incoming_pdl")
        self.release_dependents = _boolean(release_dependents, "release_dependents")
        self.axis0_pairs = self.axes_dims[0] // 2
        self.axis01_pairs = self.axis0_pairs + self.axes_dims[1] // 2

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        pos_ids: cute.Pointer,
        q_weight: cute.Pointer,
        k_weight: cute.Pointer,
        cos_0: cute.Pointer,
        sin_0: cute.Pointer,
        cos_1: cute.Pointer,
        sin_1: cute.Pointer,
        cos_2: cute.Pointer,
        sin_2: cute.Pointer,
        out_q: cute.Pointer,
        out_k: cute.Pointer,
        extent0: Int32,
        extent1: Int32,
        extent2: Int32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            q,
            k,
            pos_ids,
            q_weight,
            k_weight,
            cos_0,
            sin_0,
            cos_1,
            sin_1,
            cos_2,
            sin_2,
            out_q,
            out_k,
            extent0,
            extent1,
            extent2,
        ).launch(
            grid=(rows, self.q_heads + self.kv_heads, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.incoming_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        pos_ids: cute.Pointer,
        q_weight: cute.Pointer,
        k_weight: cute.Pointer,
        cos_0: cute.Pointer,
        sin_0: cute.Pointer,
        cos_1: cute.Pointer,
        sin_1: cute.Pointer,
        cos_2: cute.Pointer,
        sin_2: cute.Pointer,
        out_q: cute.Pointer,
        out_k: cute.Pointer,
        extent0: Int32,
        extent1: Int32,
        extent2: Int32,
    ) -> None:
        row_i, head_i, _ = cute.arch.block_idx()
        tid_i, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.incoming_pdl):
            cute.arch.griddepcontrol_wait()

        row = Int64(row_i)
        head = Int32(head_i)
        pair = Int32(tid_i)
        column = pair * Int32(2)
        is_q = head < Int32(self.q_heads)
        base = Int64(0)
        a = Float32(0.0)
        b = Float32(0.0)
        if is_q:
            base = (row * Int64(self.q_heads) + Int64(head)) * Int64(_HEAD_DIM)
            a = Float32(q[base + Int64(column)])
            b = Float32(q[base + Int64(column + 1)])
        else:
            kv_head = head - Int32(self.q_heads)
            base = (row * Int64(self.kv_heads) + Int64(kv_head)) * Int64(_HEAD_DIM)
            a = Float32(k[base + Int64(column)])
            b = Float32(k[base + Int64(column + 1)])

        if cutlass.const_expr(self.qk_norm):
            lane = pair & Int32(31)
            warp = pair >> Int32(5)
            total = a * a + b * b
            for stage in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=16 >> stage)
            allocator = cutlass.utils.SmemAllocator()
            partials = allocator.allocate_tensor(
                Float32, cute.make_layout((2,)), byte_alignment=16
            )
            if lane == 0:
                partials[warp] = total
            cute.arch.sync_threads()
            total = Float32(partials[0]) + Float32(partials[1])
            inverse_rms = cute.math.rsqrt(
                total / Float32(_HEAD_DIM) + Float32(self.eps),
                fastmath=self.fast_math,
            )
            a = a * inverse_rms
            b = b * inverse_rms
            if cutlass.const_expr(self.weighted):
                weight_a = Float32(0.0)
                weight_b = Float32(0.0)
                if is_q:
                    weight_a = Float32(q_weight[column])
                    weight_b = Float32(q_weight[column + 1])
                else:
                    weight_a = Float32(k_weight[column])
                    weight_b = Float32(k_weight[column + 1])
                a = a * weight_a
                b = b * weight_b

        axis = Int32(0)
        local_pair = pair
        if pair >= Int32(self.axis0_pairs):
            axis = Int32(1)
            local_pair = pair - Int32(self.axis0_pairs)
        if pair >= Int32(self.axis01_pairs):
            axis = Int32(2)
            local_pair = pair - Int32(self.axis01_pairs)
        position = Int64(pos_ids[row * Int64(3) + Int64(axis)])
        table_pair = Int64(local_pair)
        cosine = Float32(1.0)
        sine = Float32(0.0)
        if (axis == 0) & (position >= 0) & (position < Int64(extent0)):
            table_offset = position * Int64(self.axis0_pairs) + table_pair
            cosine = Float32(cos_0[table_offset])
            sine = Float32(sin_0[table_offset])
        elif (axis == 1) & (position >= 0) & (position < Int64(extent1)):
            axis1_pairs = self.axis01_pairs - self.axis0_pairs
            table_offset = position * Int64(axis1_pairs) + table_pair
            cosine = Float32(cos_1[table_offset])
            sine = Float32(sin_1[table_offset])
        elif (axis == 2) & (position >= 0) & (position < Int64(extent2)):
            axis2_pairs = _HEAD_DIM // 2 - self.axis01_pairs
            table_offset = position * Int64(axis2_pairs) + table_pair
            cosine = Float32(cos_2[table_offset])
            sine = Float32(sin_2[table_offset])
        rotated_a = a * cosine - b * sine
        rotated_b = a * sine + b * cosine
        if is_q:
            out_q[base + Int64(column)] = rotated_a
            out_q[base + Int64(column + 1)] = rotated_b
        else:
            out_k[base + Int64(column)] = rotated_a
            out_k[base + Int64(column + 1)] = rotated_b
        if cutlass.const_expr(self.release_dependents):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class _Program:
    raw: object
    pointer_types: tuple[object, ...]


def _normalize_compile_params(
    q_heads: int,
    kv_heads: int,
    axes_dims: tuple[int, int, int],
    *,
    dtype: torch.dtype,
    eps: float,
    qk_norm: bool,
    weighted: bool,
    fast_math: bool,
    incoming_pdl: bool,
    release_dependents: bool,
) -> tuple[
    int, int, tuple[int, int, int], torch.dtype, float, bool, bool, bool, bool, bool
]:
    q_heads = _positive_int(q_heads, "q_heads")
    kv_heads = _positive_int(kv_heads, "kv_heads")
    if q_heads + kv_heads > 65535:
        raise ValueError("combined head count exceeds the CUDA grid y limit")
    axes_dims = _axes_dims(axes_dims)
    if dtype not in _DTYPES:
        raise TypeError("dtype must be BF16, FP16, or FP32")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0:
        raise ValueError("eps must be finite and nonnegative")
    qk_norm = _boolean(qk_norm, "qk_norm")
    weighted = _boolean(weighted, "weighted") and qk_norm
    fast_math = _boolean(fast_math, "fast_math")
    incoming_pdl = _boolean(incoming_pdl, "incoming_pdl")
    release_dependents = _boolean(release_dependents, "release_dependents")
    return (
        q_heads,
        kv_heads,
        axes_dims,
        dtype,
        eps_f,
        qk_norm,
        weighted,
        fast_math,
        incoming_pdl,
        release_dependents,
    )


def compile_fused_3d_axial_rope_qk_norm(
    q_heads: int,
    kv_heads: int,
    axes_dims: tuple[int, int, int] = (32, 48, 48),
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | int | str,
    eps: float = 1e-6,
    qk_norm: bool = True,
    weighted: bool = True,
    fast_math: bool = False,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
) -> _Program:
    """Compile one static head/axis configuration; token count stays dynamic."""
    if isinstance(device, bool):
        raise TypeError("device must not be boolean")
    device = _parse_device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("device must identify an explicit CUDA ordinal")
    params = _normalize_compile_params(
        q_heads,
        kv_heads,
        axes_dims,
        dtype=dtype,
        eps=eps,
        qk_norm=qk_norm,
        weighted=weighted,
        fast_math=fast_math,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
    )
    key = (device.index, *params)
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            retain_program_carriers(cached)
            for program in program_keys(cached):
                record_program(program, cached)
            return cached
        (
            q_heads_n,
            kv_heads_n,
            axes_dims_n,
            dtype_n,
            eps_n,
            qk_norm_n,
            weighted_n,
            fast_math_n,
            incoming_pdl_n,
            release_dependents_n,
        ) = params
        spec_key = (
            q_heads_n,
            kv_heads_n,
            axes_dims_n,
            str(dtype_n).removeprefix("torch."),
            eps_n,
            qk_norm_n,
            weighted_n,
            fast_math_n,
            incoming_pdl_n,
            release_dependents_n,
        )
        entry = Fused3dAxialRopeQkNormKernel(
            q_heads_n,
            kv_heads_n,
            axes_dims_n,
            dtype=dtype_n,
            eps=eps_n,
            qk_norm=qk_norm_n,
            weighted=weighted_n,
            fast_math=fast_math_n,
            incoming_pdl=incoming_pdl_n,
            release_dependents=release_dependents_n,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=entry, cache_key=spec_key
        )
        value_type = _DTYPES[dtype]
        pointer_types = (
            value_type,
            value_type,
            Int32,
            value_type,
            value_type,
            *((Float32,) * 6),
            value_type,
            value_type,
        )
        pointers = tuple(
            make_ptr(
                pointer_type,
                16,
                cute.AddressSpace.gmem,
                assumed_align=pointer_type.width // 8,
            )
            for pointer_type in pointer_types
        )
        with torch.cuda.device(device):
            if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare axial RoPE before CUDA graph capture")
            raw = compile_cute(
                entry,
                *pointers,
                Int32(1),
                Int32(1),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.fused_3d_axial_rope_qk_norm", 2, spec_key
                ),
            )
        for program in program_keys(raw):
            record_program(program, raw)
        compiled = attach_programs(_Program(raw, pointer_types), raw)
        retain_program_carriers(compiled)
        _PROGRAM_CACHE[key] = compiled
        return compiled


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not a.nbytes or not b.nbytes:
        return False
    a_start, b_start = a.data_ptr(), b.data_ptr()
    return a_start < b_start + b.nbytes and b_start < a_start + a.nbytes


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    out_q: torch.Tensor,
    out_k: torch.Tensor,
    *,
    qk_norm: bool,
    eps: float,
) -> torch.device:
    _boolean(qk_norm, "qk_norm")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2]:
        raise ValueError("Q and K must be [B, S, H, D] with matching B and S")
    if q.shape[-1] != _HEAD_DIM or k.shape[-1] != _HEAD_DIM:
        raise ValueError(f"Q and K head dimension must be {_HEAD_DIM}")
    if q.shape[2] <= 0 or k.shape[2] <= 0:
        raise ValueError("Q and K head counts must be positive")
    if q.shape[2] + k.shape[2] > 65535:
        raise ValueError("combined head count exceeds the CUDA grid y limit")
    if q.shape[0] * q.shape[1] >= 2**31:
        raise ValueError("B*S exceeds the dynamic Int32 grid")
    if q.dtype not in _DTYPES or k.dtype != q.dtype:
        raise TypeError("Q and K must share BF16, FP16, or FP32 dtype")
    tensors = (q, k, pos_ids, *tables, out_q, out_k)
    if q_weight is not None:
        tensors += (q_weight,)
    if k_weight is not None:
        tensors += (k_weight,)
    if any(not tensor.is_cuda or not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("all tensors must be contiguous CUDA tensors")
    device = q.device
    if device.index is None or any(tensor.device != device for tensor in tensors):
        raise ValueError("all tensors must share an explicit CUDA device")
    if pos_ids.dtype != torch.int32 or pos_ids.shape != (*q.shape[:2], 3):
        raise ValueError("pos_ids must be contiguous int32[B, S, 3]")
    if out_q.shape != q.shape or out_k.shape != k.shape:
        raise ValueError("output shapes must match Q and K")
    if out_q.dtype != q.dtype or out_k.dtype != k.dtype:
        raise TypeError("output dtypes must match Q and K")
    if (q_weight is None) != (k_weight is None):
        raise ValueError("Q and K weights must be supplied together")
    if qk_norm and q_weight is not None:
        if q_weight.shape != (_HEAD_DIM,) or k_weight.shape != (_HEAD_DIM,):
            raise ValueError("QK norm weights must have shape [128]")
        if q_weight.dtype != q.dtype or k_weight.dtype != k.dtype:
            raise TypeError("QK norm weight dtypes must match Q and K")
    if not qk_norm and q_weight is not None:
        raise ValueError("QK norm weights require qk_norm=True")
    return device


def _validate_tables(tables: tuple[torch.Tensor, ...]) -> tuple[int, int, int]:
    if any(table.ndim != 2 for table in tables):
        raise ValueError("all cosine and sine tables must be rank-2")
    axes_dims: list[int] = []
    for axis, (cosine, sine) in enumerate(zip(tables[0::2], tables[1::2], strict=True)):
        if (
            cosine.dtype != torch.float32
            or sine.dtype != torch.float32
            or sine.shape != cosine.shape
            or not 0 < cosine.shape[0] < 2**31
            or cosine.shape[1] <= 0
        ):
            raise ValueError(
                f"axis {axis} tables must be matching non-empty FP32 [positions, pairs]"
            )
        axes_dims.append(2 * cosine.shape[1])
    return _axes_dims(tuple(axes_dims))


def _validate_aliases(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    out_q: torch.Tensor,
    out_k: torch.Tensor,
) -> None:
    for source, output in ((q, out_q), (k, out_k)):
        exact = (
            source.data_ptr() == output.data_ptr() and source.nbytes == output.nbytes
        )
        if _overlaps(source, output) and not exact:
            raise ValueError("outputs may alias only their own input exactly")
    read_only = (pos_ids, *tables)
    if q_weight is not None:
        read_only += (q_weight, k_weight)
    for output, other_input in ((out_q, k), (out_k, q)):
        if any(_overlaps(output, tensor) for tensor in (other_input, *read_only)):
            raise ValueError("outputs must not overlap other inputs or norm tables")
    if _overlaps(out_q, out_k):
        raise ValueError("Q and K outputs must not overlap")


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    cos_0: torch.Tensor,
    sin_0: torch.Tensor,
    cos_1: torch.Tensor,
    sin_1: torch.Tensor,
    cos_2: torch.Tensor,
    sin_2: torch.Tensor,
    *,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    out_q: torch.Tensor | None = None,
    out_k: torch.Tensor | None = None,
    qk_norm: bool = True,
    eps: float = 1e-6,
    fast_math: bool = False,
    incoming_pdl: bool = False,
    release_dependents: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optional RMSNorm and 3-axis RoPE, returning caller-owned outputs."""
    _boolean(fast_math, "fast_math")
    _boolean(incoming_pdl, "incoming_pdl")
    _boolean(release_dependents, "release_dependents")
    out_q = torch.empty_like(q) if out_q is None else out_q
    out_k = torch.empty_like(k) if out_k is None else out_k
    tables = (cos_0, sin_0, cos_1, sin_1, cos_2, sin_2)
    device = _validate_inputs(
        q,
        k,
        pos_ids,
        tables,
        q_weight,
        k_weight,
        out_q,
        out_k,
        qk_norm=qk_norm,
        eps=eps,
    )
    axes_dims = _validate_tables(tables)
    _validate_aliases(q, k, pos_ids, tables, q_weight, k_weight, out_q, out_k)
    rows = q.shape[0] * q.shape[1]
    if rows == 0:
        return out_q, out_k
    program = compile_fused_3d_axial_rope_qk_norm(
        q.shape[2],
        k.shape[2],
        axes_dims,
        dtype=q.dtype,
        device=device,
        eps=eps,
        qk_norm=qk_norm,
        weighted=q_weight is not None,
        fast_math=fast_math,
        incoming_pdl=incoming_pdl,
        release_dependents=release_dependents,
    )
    weight_q = q if q_weight is None else q_weight
    weight_k = k if k_weight is None else k_weight
    tensors = (
        q,
        k,
        pos_ids,
        weight_q,
        weight_k,
        *tables,
        out_q,
        out_k,
    )
    pointers = tuple(
        make_ptr(
            pointer_type,
            tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=pointer_type.width // 8,
        )
        for pointer_type, tensor in zip(program.pointer_types, tensors, strict=True)
    )
    with torch.cuda.device(device):
        run_compiled(
            program.raw,
            (
                *pointers,
                *(Int32(t.shape[0]) for t in tables[::2]),
                Int32(rows),
                current_cuda_stream(),
            ),
        )
    return out_q, out_k


def _parse_device(device):
    if isinstance(device, str) and device.startswith("cuda:"):
        suffix = device[5:]
        if not suffix.isascii() or not suffix.isdigit() or len(suffix) > 3:
            raise ValueError("malformed CUDA ordinal")
        device = int(suffix)
    if type(device) is int:
        if not 0 <= device < 128:
            raise ValueError("invalid CUDA ordinal")
        return torch.device("cuda", device)
    if not isinstance(device, (torch.device, str)):
        raise TypeError("expected a CUDA device")
    return torch.device(device)


def is_supported(device=None) -> bool:
    """Return False for unsupported or malformed devices without raising."""
    try:
        if device is None:
            return bool(default_is_supported())
        parsed = _parse_device(device)
        if parsed.type != "cuda" or (
            parsed.index is not None
            and not 0 <= parsed.index < torch.cuda.device_count()
        ):
            return False
        return bool(default_is_supported(parsed))
    except (ValueError, TypeError, RuntimeError, AssertionError):
        return False


__all__ = [
    "Fused3dAxialRopeQkNormKernel",
    "compile_fused_3d_axial_rope_qk_norm",
    "is_supported",
    "run",
]
