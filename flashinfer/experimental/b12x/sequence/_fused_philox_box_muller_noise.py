# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL Philox4x32-10 + open-interval (0, 1) Box-Muller
Gaussian noise generator for diffusion latent initialization.

Reads device-resident ``seeds: int64[B]`` with zero host synchronization so the
entire noise generation step captures cleanly into CUDA Graphs and replays with
in-place seed updates.

Algorithm:
  - For batch item ``b`` and per-batch quad index ``quad_idx``:
      * 64-bit key ``(k0, k1) = (seed_u64 & 0xFFFFFFFF, seed_u64 >> 32)``
      * 128-bit counter ``(c0, c1, c2, c3) = (quad_idx, 0, stream_id, 0)``
      * 10-round Philox4x32-10 with ``M0=0xD2511F53``, ``M1=0xCD9E8D57``,
        ``W0=0x9E3779B9``, ``W1=0xBB67AE85`` using unsigned 32-bit multiply-hi
        (``cute.arch.mul_hi``).
  - Open-interval mapping ``u = min(float32((r + 0.5) * 2^-32), 1 - 2^-24)``
    guarantees ``0.0 < u < 1.0`` strictly even after IEEE-754 FP32 rounding at
    both endpoints (``r = 0`` and ``r = 0xFFFFFFFF``), preventing ``log(0)``.
  - Box-Muller transform produces four i.i.d. N(0, 1) samples per quad:
      ``z0, z1 = sqrt(-2 * ln(u0)) * (cos(2*pi*u1), sin(2*pi*u1))``
      ``z2, z3 = sqrt(-2 * ln(u2)) * (cos(2*pi*u3), sin(2*pi*u3))``
  - 128-bit vectorized global stores for aligned full chunks (4x FP32 or 8x
    BF16/FP16 per thread), with exact scalar fallback for odd or unaligned rows
    so adjacent batch rows are never overrun.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32, Uint64, const_expr
import torch

from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    DeferredTritonKernel,
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2, pack_f32x2_to_f16x2
from b12x._lib.intrinsics.math import cvt_f32_to_bf16_bits, fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_u64,
    st_global_f32,
    st_global_u16,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

FUSED_PHILOX_BOX_MULLER_COMPILE_ID = "sequence.fused_philox_box_muller_noise"
FUSED_PHILOX_BOX_MULLER_COMPILE_VERSION = 1

PHILOX_M4x32_0 = 0xD2511F53
PHILOX_M4x32_1 = 0xCD9E8D57
PHILOX_W32_0 = 0x9E3779B9
PHILOX_W32_1 = 0xBB67AE85
PHILOX_ROUNDS = 10

THREADS_PER_BLOCK = 128
MAX_GRID_X = 65535
MAX_GRID_Y = 65535
MAX_STREAM_ID = 0xFFFFFFFF
MAX_CUDA_DEVICE_ORDINAL = 127
MAX_QUADS_PER_BATCH = 1 << 32

SUPPORTED_OUTPUT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
)

# Exact IEEE-754 constants for open-interval (0, 1) FP32 uniform mapping.
_INV_2POW32 = 2.0**-32
# Largest float32 strictly less than 1.0 (0x3F7FFFFF = 1.0 - 2^-24).
_MAX_OPEN_U_F32 = 1.0 - 2.0**-24
_TWO_PI = 2.0 * math.pi

_CUDA_DEVICE_STR_RE = re.compile(r"\Acuda:(?:0|[1-9][0-9]{0,2})\Z", re.ASCII)
_INVALID_DEVICE = object()


def _validate_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_int(
    name: str,
    value: object,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _validate_output_dtype(dtype: object) -> torch.dtype:
    if not isinstance(dtype, torch.dtype) or dtype not in SUPPORTED_OUTPUT_DTYPES:
        raise ValueError(
            f"out_dtype must be one of {SUPPORTED_OUTPUT_DTYPES}, got {dtype!r}"
        )
    return dtype


def _cute_output_type(dtype: torch.dtype):
    if dtype == torch.float32:
        return Float32
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float16:
        return Float16
    raise ValueError(f"unsupported output dtype {dtype!r}")


def _try_parse_cuda_device(device: object) -> torch.device | None | object:
    """Strictly parse a CUDA device selector without ordinal wraparound.

    Rejects booleans, non-CUDA devices, malformed strings (leading zeros,
    signs, whitespace, trailing newlines, excessive digit counts), and ordinals
    outside ``[0, MAX_CUDA_DEVICE_ORDINAL]`` before invoking ``torch.device``.
    """
    if device is None:
        return None
    if isinstance(device, bool):
        return _INVALID_DEVICE
    if type(device) is int:
        if 0 <= device <= MAX_CUDA_DEVICE_ORDINAL:
            return torch.device("cuda", device)
        return _INVALID_DEVICE
    if type(device) is str:
        if device == "cuda":
            return torch.device("cuda")
        if _CUDA_DEVICE_STR_RE.fullmatch(device) is None:
            return _INVALID_DEVICE
        ordinal = int(device[5:])
        if ordinal > MAX_CUDA_DEVICE_ORDINAL:
            return _INVALID_DEVICE
        return torch.device("cuda", ordinal)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return _INVALID_DEVICE
        if device.index is not None and not (
            0 <= device.index <= MAX_CUDA_DEVICE_ORDINAL
        ):
            return _INVALID_DEVICE
        return device
    return _INVALID_DEVICE


def _resolve_compile_device(device: torch.device | str | int | None) -> torch.device:
    if isinstance(device, bool):
        raise TypeError(f"device must not be a bool, got {device!r}")
    parsed = _try_parse_cuda_device(device)
    if parsed is _INVALID_DEVICE:
        raise ValueError(f"invalid CUDA device {device!r}")
    if parsed is None or parsed.index is None:
        ordinal = int(torch.cuda.current_device())
        if not (0 <= ordinal <= MAX_CUDA_DEVICE_ORDINAL):
            raise ValueError(f"current CUDA device ordinal out of range: {ordinal}")
        resolved = torch.device("cuda", ordinal)
    else:
        resolved = torch.device("cuda", int(parsed.index))
    if torch.cuda.is_available():
        count = int(torch.cuda.device_count())
        if resolved.index is None or resolved.index < 0 or resolved.index >= count:
            raise ValueError(
                f"CUDA device ordinal {resolved.index} out of range for {count} device(s)"
            )
    return resolved


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when the target device supports SM120/SM121 b12x kernels.

    Delegates to ``b12x._lib.gating.default_is_supported`` after rejecting
    booleans, malformed ``"cuda:..."`` strings, and out-of-range ordinals.
    Never raises.
    """
    parsed = _try_parse_cuda_device(device)
    if parsed is _INVALID_DEVICE:
        return False
    if not torch.cuda.is_available():
        return False
    count = int(torch.cuda.device_count())
    if count <= 0:
        return False
    if parsed is not None and parsed.index is not None:
        if parsed.index < 0 or parsed.index >= count:
            return False
    try:
        return bool(default_is_supported(parsed))
    except Exception:
        return False


def compute_launch_grid(
    *,
    batch_size: int,
    elements_per_batch: int,
    out_dtype: torch.dtype,
) -> tuple[int, int]:
    """Compute dynamic ``(grid_x, grid_y)`` for a given batch and element count."""
    b = _validate_int("batch_size", batch_size, min_value=0, max_value=0x7FFFFFFF)
    elems = _validate_int("elements_per_batch", elements_per_batch, min_value=0)
    dtype = _validate_output_dtype(out_dtype)
    if b == 0 or elems == 0:
        return (0, 0)
    quads = (elems + 3) // 4
    if quads > MAX_QUADS_PER_BATCH:
        raise ValueError(
            f"elements_per_batch ({elems}) requires {quads} quads, exceeding 2^32"
        )
    vec_elems = 4 if dtype == torch.float32 else 8
    work_per_batch = (elems + vec_elems - 1) // vec_elems
    grid_x = min(
        (work_per_batch + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK, MAX_GRID_X
    )
    grid_y = min(b, MAX_GRID_Y)
    return (int(grid_x), int(grid_y))


class FusedPhiloxBoxMullerNoiseKernel:
    """Single-launch SM120 CuTe-DSL Philox4x32-10 + Box-Muller Gaussian noise kernel."""

    def __init__(
        self,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        fast_math: bool = False,
        use_pdl: bool = False,
    ):
        self.out_dtype = _validate_output_dtype(out_dtype)
        self.fast_math = _validate_bool("fast_math", fast_math)
        self.use_pdl = _validate_bool("use_pdl", use_pdl)
        if self.out_dtype == torch.float32:
            self.dtype_code = 0
            self.vec_elems = 4
            self.elem_bytes = 4
        elif self.out_dtype == torch.bfloat16:
            self.dtype_code = 1
            self.vec_elems = 8
            self.elem_bytes = 2
        else:
            self.dtype_code = 2
            self.vec_elems = 8
            self.elem_bytes = 2

    @cute.jit
    def __call__(
        self,
        seeds: cute.Pointer,
        out: cute.Pointer,
        batch_size: Int32,
        elements_per_batch: Int64,
        batch_stride: Int64,
        seed_stride: Int64,
        stream_id: Uint32,
        grid_x: Int32,
        grid_y: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            seeds,
            out,
            batch_size,
            elements_per_batch,
            batch_stride,
            seed_stride,
            stream_id,
        ).launch(
            grid=(grid_x, grid_y, 1),
            block=(THREADS_PER_BLOCK, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _philox4x32_10(
        self,
        c0_in: Uint32,
        c1_in: Uint32,
        c2_in: Uint32,
        c3_in: Uint32,
        k0_in: Uint32,
        k1_in: Uint32,
    ):
        c0 = c0_in
        c1 = c1_in
        c2 = c2_in
        c3 = c3_in
        k0 = k0_in
        k1 = k1_in
        m0 = Uint32(PHILOX_M4x32_0)
        m1 = Uint32(PHILOX_M4x32_1)
        w0 = Uint32(PHILOX_W32_0)
        w1 = Uint32(PHILOX_W32_1)
        for _ in cutlass.range_constexpr(PHILOX_ROUNDS):
            hi0 = cute.arch.mul_hi(m0, c0)
            lo0 = m0 * c0
            hi1 = cute.arch.mul_hi(m1, c2)
            lo1 = m1 * c2
            next_c0 = hi1 ^ c1 ^ k0
            next_c1 = lo1
            next_c2 = hi0 ^ c3 ^ k1
            next_c3 = lo0
            c0 = next_c0
            c1 = next_c1
            c2 = next_c2
            c3 = next_c3
            k0 = k0 + w0
            k1 = k1 + w1
        return c0, c1, c2, c3

    @cute.jit
    def _u32_to_open_u01(self, r: Uint32) -> Float32:
        # Both pieces are exact in FP32. Rounding r before adding the half
        # would round some midpoints down, beginning at r = 2^24 + 1.
        hi = Float32(r & Uint32(0xFFFF0000))
        lo = Float32(r & Uint32(0xFFFF)) + Float32(0.5)
        u = (hi + lo) * Float32(_INV_2POW32)
        return fmin_f32(u, Float32(_MAX_OPEN_U_F32))

    @cute.jit
    def _box_muller_quad(
        self,
        quad_idx: Uint32,
        stream_id: Uint32,
        k0: Uint32,
        k1: Uint32,
    ):
        r0, r1, r2, r3 = self._philox4x32_10(
            quad_idx, Uint32(0), stream_id, Uint32(0), k0, k1
        )
        u0 = self._u32_to_open_u01(r0)
        u1 = self._u32_to_open_u01(r1)
        u2 = self._u32_to_open_u01(r2)
        u3 = self._u32_to_open_u01(r3)

        neg2_ln_u0 = fmax_f32(
            Float32(-2.0) * cute.math.log(u0, fastmath=self.fast_math),
            Float32(0.0),
        )
        rad0 = cute.math.sqrt(neg2_ln_u0, fastmath=self.fast_math)
        sin0, cos0 = cute.math.sincos(Float32(_TWO_PI) * u1, fastmath=self.fast_math)
        z0 = rad0 * cos0
        z1 = rad0 * sin0

        neg2_ln_u2 = fmax_f32(
            Float32(-2.0) * cute.math.log(u2, fastmath=self.fast_math),
            Float32(0.0),
        )
        rad2 = cute.math.sqrt(neg2_ln_u2, fastmath=self.fast_math)
        sin2, cos2 = cute.math.sincos(Float32(_TWO_PI) * u3, fastmath=self.fast_math)
        z2 = rad2 * cos2
        z3 = rad2 * sin2
        return z0, z1, z2, z3

    @cute.jit
    def _store_16bit_scalar(self, addr: Int64, val: Float32):
        if const_expr(self.dtype_code == 1):
            st_global_u16(addr, cvt_f32_to_bf16_bits(val))
        else:
            st_global_u16(addr, pack_f32x2_to_f16x2(val, Float32(0.0)))

    @cute.kernel
    def kernel(
        self,
        seeds: cute.Pointer,
        out: cute.Pointer,
        batch_size: Int32,
        elements_per_batch: Int64,
        batch_stride: Int64,
        seed_stride: Int64,
        stream_id: Uint32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        gx, gy, _ = cute.arch.grid_dim()

        seeds_t = cute.make_tensor(seeds, cute.make_layout((1,)))
        out_t = cute.make_tensor(out, cute.make_layout((1,)))
        seeds_base = get_ptr_as_int64(seeds_t, Int64(0))
        out_base = get_ptr_as_int64(out_t, Int64(0))

        vec = Int64(self.vec_elems)
        work_per_batch = (elements_per_batch + vec - Int64(1)) // vec
        x_stride = Int64(gx) * Int64(THREADS_PER_BLOCK)

        b = Int64(by)
        while b < Int64(batch_size):
            seed_addr = seeds_base + Int64(b) * seed_stride * Int64(8)
            seed_u64 = ld_global_u64(seed_addr)
            k0 = Uint32(seed_u64 & Uint64(0xFFFFFFFF))
            k1 = Uint32(seed_u64 >> Uint64(32))
            row_base = out_base + Int64(b) * batch_stride * Int64(self.elem_bytes)

            work_idx = Int64(bx) * Int64(THREADS_PER_BLOCK) + Int64(tid)
            while work_idx < work_per_batch:
                elem0 = work_idx * vec
                addr = row_base + elem0 * Int64(self.elem_bytes)
                if const_expr(self.dtype_code == 0):
                    z0, z1, z2, z3 = self._box_muller_quad(
                        Uint32(work_idx), stream_id, k0, k1
                    )
                    if elem0 + Int64(4) <= elements_per_batch and (
                        addr & Int64(15)
                    ) == Int64(0):
                        st_global_v4_f32(addr, z0, z1, z2, z3)
                    else:
                        st_global_f32(addr, z0)
                        if elem0 + Int64(1) < elements_per_batch:
                            st_global_f32(addr + Int64(4), z1)
                        if elem0 + Int64(2) < elements_per_batch:
                            st_global_f32(addr + Int64(8), z2)
                        if elem0 + Int64(3) < elements_per_batch:
                            st_global_f32(addr + Int64(12), z3)
                else:
                    q0_idx = Uint32(work_idx * Int64(2))
                    z0, z1, z2, z3 = self._box_muller_quad(q0_idx, stream_id, k0, k1)
                    if elem0 + Int64(8) <= elements_per_batch and (
                        addr & Int64(15)
                    ) == Int64(0):
                        z4, z5, z6, z7 = self._box_muller_quad(
                            q0_idx + Uint32(1), stream_id, k0, k1
                        )
                        if const_expr(self.dtype_code == 1):
                            p0 = pack_f32x2_to_bf16x2(z0, z1)
                            p1 = pack_f32x2_to_bf16x2(z2, z3)
                            p2 = pack_f32x2_to_bf16x2(z4, z5)
                            p3 = pack_f32x2_to_bf16x2(z6, z7)
                        else:
                            p0 = pack_f32x2_to_f16x2(z0, z1)
                            p1 = pack_f32x2_to_f16x2(z2, z3)
                            p2 = pack_f32x2_to_f16x2(z4, z5)
                            p3 = pack_f32x2_to_f16x2(z6, z7)
                        st_global_v4_u32(addr, p0, p1, p2, p3)
                    else:
                        self._store_16bit_scalar(addr, z0)
                        if elem0 + Int64(1) < elements_per_batch:
                            self._store_16bit_scalar(addr + Int64(2), z1)
                        if elem0 + Int64(2) < elements_per_batch:
                            self._store_16bit_scalar(addr + Int64(4), z2)
                        if elem0 + Int64(3) < elements_per_batch:
                            self._store_16bit_scalar(addr + Int64(6), z3)
                        if elem0 + Int64(4) < elements_per_batch:
                            z4, z5, z6, z7 = self._box_muller_quad(
                                q0_idx + Uint32(1), stream_id, k0, k1
                            )
                            self._store_16bit_scalar(addr + Int64(8), z4)
                            if elem0 + Int64(5) < elements_per_batch:
                                self._store_16bit_scalar(addr + Int64(10), z5)
                            if elem0 + Int64(6) < elements_per_batch:
                                self._store_16bit_scalar(addr + Int64(12), z6)
                            if elem0 + Int64(7) < elements_per_batch:
                                self._store_16bit_scalar(addr + Int64(14), z7)
                work_idx = work_idx + x_stride
            b = b + Int64(gy)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedPhiloxBoxMullerNoiseKey:
    device_ordinal: int
    out_dtype: torch.dtype
    fast_math: bool
    use_pdl: bool


_PROGRAM_CACHE: dict[FusedPhiloxBoxMullerNoiseKey, object] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def _record_and_retain_programs(carrier: object) -> None:
    """Record every program identity for active observers/planners and retain carriers."""
    if isinstance(
        carrier, (DeferredCuTeKernel, DeferredTritonKernel, CompiledCuTeProgram)
    ):
        record_program(carrier.__b12x_programs__[0], carrier)
        return
    deps = getattr(carrier, "__b12x_dependencies__", None)
    if deps:
        for dep in deps:
            _record_and_retain_programs(dep)
    else:
        for prog in program_keys(carrier):
            record_program(prog, carrier)
    retain_program_carriers(carrier)


def _build_launch_carrier(program: object, *, out_dtype: torch.dtype):
    out_cute_dtype = _cute_output_type(out_dtype)
    elem_align = 4 if out_dtype == torch.float32 else 2

    def _launch(
        seeds_ptr_addr: int,
        out_ptr_addr: int,
        batch_size: int,
        elements_per_batch: int,
        batch_stride: int,
        seed_stride: int,
        stream_id: int,
        grid_x: int,
        grid_y: int,
        cu_stream: cuda.CUstream,
    ) -> None:
        p_seeds = make_ptr(
            Int64, seeds_ptr_addr, cute.AddressSpace.gmem, assumed_align=8
        )
        p_out = make_ptr(
            out_cute_dtype,
            out_ptr_addr,
            cute.AddressSpace.gmem,
            assumed_align=elem_align,
        )
        run_compiled(
            program,
            (
                p_seeds,
                p_out,
                Int32(batch_size),
                Int64(elements_per_batch),
                Int64(batch_stride),
                Int64(seed_stride),
                Uint32(stream_id),
                Int32(grid_x),
                Int32(grid_y),
                cu_stream,
            ),
        )

    return attach_programs(_launch, program)


def _compile_noise_program_uncached(
    *,
    key: FusedPhiloxBoxMullerNoiseKey,
    device: torch.device,
    stream: cuda.CUstream | None = None,
):
    entry = FusedPhiloxBoxMullerNoiseKernel(
        out_dtype=key.out_dtype,
        fast_math=key.fast_math,
        use_pdl=key.use_pdl,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)

    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing and stream is not None:
            res, status = cuda.cuStreamIsCapturing(stream)
            if (
                res != cuda.CUresult.CUDA_SUCCESS
                or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
            ):
                capturing = True
        if capturing:
            raise RuntimeError(
                "fused_philox_box_muller_noise encountered a compile cache miss during "
                "CUDA Graph capture; pre-compile via compile_fused_philox_box_muller_noise(...) "
                "before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        out_cute_dtype = _cute_output_type(key.out_dtype)
        elem_align = 4 if key.out_dtype == torch.float32 else 2
        fake_seeds = make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8)
        fake_out = make_ptr(
            out_cute_dtype, 16, cute.AddressSpace.gmem, assumed_align=elem_align
        )
        program = b12x_compile(
            entry,
            fake_seeds,
            fake_out,
            Int32(1),
            Int64(16),
            Int64(16),
            Int64(1),
            Uint32(0),
            Int32(1),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_PHILOX_BOX_MULLER_COMPILE_ID,
                FUSED_PHILOX_BOX_MULLER_COMPILE_VERSION,
                (
                    str(key.out_dtype),
                    key.fast_math,
                    key.use_pdl,
                ),
            ),
        )
        if not planning() and not compile_only_launches_enabled():
            load_programs(program)
    return _build_launch_carrier(program, out_dtype=key.out_dtype)


def clear_caches() -> None:
    """Clear compiled Philox Box-Muller noise programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def compile_fused_philox_box_muller_noise(
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    fast_math: bool = False,
    use_pdl: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
):
    """Compile and cache ``FusedPhiloxBoxMullerNoiseKernel`` for static dtype/flags.

    Grid geometry ``(grid_x, grid_y)``, batch size, latent extent, row stride,
    and ``stream_id`` are all runtime arguments, so one cached entry serves all
    latent shapes for a given ``(device_ordinal, out_dtype, fast_math, use_pdl)``.
    """
    dtype = _validate_output_dtype(out_dtype)
    fm = _validate_bool("fast_math", fast_math)
    pdl = _validate_bool("use_pdl", use_pdl)
    if (
        isinstance(device, torch.device)
        and device.type == "cuda"
        and device.index is not None
        and 0 <= device.index <= MAX_CUDA_DEVICE_ORDINAL
    ):
        fast_key = FusedPhiloxBoxMullerNoiseKey(
            device_ordinal=int(device.index),
            out_dtype=dtype,
            fast_math=fm,
            use_pdl=pdl,
        )
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(fast_key)
        if cached is not None:
            _record_and_retain_programs(cached)
            return cached
    dev = _resolve_compile_device(device)
    assert dev.index is not None
    key = FusedPhiloxBoxMullerNoiseKey(
        device_ordinal=int(dev.index),
        out_dtype=dtype,
        fast_math=fm,
        use_pdl=pdl,
    )
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
    if cached is not None:
        _record_and_retain_programs(cached)
        return cached

    carrier = _compile_noise_program_uncached(key=key, device=dev, stream=stream)
    with _PROGRAM_CACHE_LOCK:
        existing = _PROGRAM_CACHE.get(key)
        if existing is not None:
            carrier = existing
        else:
            _PROGRAM_CACHE[key] = carrier
    _record_and_retain_programs(carrier)
    return carrier


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    start = int(t.data_ptr())
    elem_bytes = int(t.element_size())
    end = start + elem_bytes
    for size, stride in zip(t.shape, t.stride(), strict=True):
        if size > 1:
            if stride < 0:
                raise ValueError(f"negative tensor stride {stride} is not supported")
            end += (size - 1) * stride * elem_bytes
    return (start, end)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.device != b.device:
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def _validate_runtime_tensors(
    *,
    seeds: torch.Tensor,
    out: torch.Tensor,
    require_cuda: bool,
) -> tuple[int, int, int, int]:
    """Validate runtime tensors and return ``(B, elements_per_batch, batch_stride, seed_stride)``."""
    if not isinstance(seeds, torch.Tensor):
        raise TypeError(f"seeds must be a torch.Tensor, got {type(seeds).__name__}")
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"out must be a torch.Tensor, got {type(out).__name__}")
    if seeds.ndim != 1:
        raise ValueError(f"seeds must be 1D int64[B], got shape {tuple(seeds.shape)}")
    if seeds.dtype != torch.int64:
        raise ValueError(f"seeds must have dtype torch.int64, got {seeds.dtype}")
    if out.ndim < 1:
        raise ValueError(
            f"out must have rank >= 1 [B, ...], got shape {tuple(out.shape)}"
        )
    _validate_output_dtype(out.dtype)

    if require_cuda:
        if out.device.type != "cuda":
            raise ValueError(f"out must be a CUDA tensor, got device {out.device!r}")
        if seeds.device != out.device:
            raise ValueError(
                f"seeds ({seeds.device}) and out ({out.device}) must be on the same device"
            )
    elif seeds.device != out.device:
        raise ValueError(
            f"seeds ({seeds.device}) and out ({out.device}) must be on the same device"
        )

    batch_size = int(out.shape[0])
    if int(seeds.shape[0]) != batch_size:
        raise ValueError(
            f"seeds length ({seeds.shape[0]}) must match out batch dimension ({batch_size})"
        )
    if batch_size > 0x7FFFFFFF:
        raise ValueError(f"batch_size ({batch_size}) exceeds Int32 domain")

    elements_per_batch = 1
    for dim in out.shape[1:]:
        elements_per_batch *= int(dim)

    if batch_size == 0 or elements_per_batch == 0:
        return (batch_size, elements_per_batch, 0, 0)

    quads = (elements_per_batch + 3) // 4
    if quads > MAX_QUADS_PER_BATCH:
        raise ValueError(
            f"elements_per_batch ({elements_per_batch}) requires {quads} quads, exceeding 2^32"
        )

    if seeds.data_ptr() % 8 != 0:
        raise ValueError("seeds base pointer must be 8-byte aligned")
    seed_stride = int(seeds.stride(0)) if batch_size > 1 else 0
    if seed_stride < 0:
        raise ValueError(f"seeds stride must be non-negative, got {seed_stride}")

    out_align = int(out.element_size())
    if out.data_ptr() % out_align != 0:
        raise ValueError(f"out base pointer must be {out_align}-byte aligned")

    # Inner dimensions out.shape[1:] must be tightly contiguous (size-1 dims may have any stride).
    expected_stride = 1
    for dim_idx in range(out.ndim - 1, 0, -1):
        dim_size = int(out.shape[dim_idx])
        dim_stride = int(out.stride(dim_idx))
        if dim_size > 1:
            if dim_stride != expected_stride:
                raise ValueError(
                    f"out inner dimensions must be contiguous, got shape {tuple(out.shape)} "
                    f"and stride {tuple(out.stride())}"
                )
            expected_stride *= dim_size

    if batch_size > 1:
        batch_stride = int(out.stride(0))
        if batch_stride < elements_per_batch:
            raise ValueError(
                f"out batch stride ({batch_stride}) must be >= elements_per_batch "
                f"({elements_per_batch}) to prevent cross-row overlap"
            )
    else:
        batch_stride = elements_per_batch

    if _tensors_overlap(seeds, out):
        raise ValueError("seeds and out must not overlap in memory")

    return (batch_size, elements_per_batch, batch_stride, seed_stride)


def fused_philox_box_muller_noise(
    *,
    seeds: torch.Tensor,
    out: torch.Tensor,
    stream_id: int = 0,
    fast_math: bool = False,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Generate i.i.d. N(0, 1) diffusion latent noise in a single SM120 kernel launch.

    Preconditions:
      - ``seeds`` is a device-resident ``int64[B]`` tensor (zero host syncs).
      - ``out`` is a caller-owned CUDA tensor of shape ``[B, ...]`` with dtype
        in ``(float32, bfloat16, float16)``, contiguous inner dimensions, and
        non-overlapping batch rows disjoint from ``seeds``.
      - 100% CUDA-Graph capture-safe once pre-compiled via
        ``compile_fused_philox_box_muller_noise(...)``.
    """
    sid = _validate_int("stream_id", stream_id, min_value=0, max_value=MAX_STREAM_ID)
    fm = _validate_bool("fast_math", fast_math)
    pdl = _validate_bool("use_pdl", use_pdl)
    batch_size, elements_per_batch, batch_stride, seed_stride = (
        _validate_runtime_tensors(seeds=seeds, out=out, require_cuda=True)
    )
    if batch_size == 0 or elements_per_batch == 0:
        return out

    grid_x, grid_y = compute_launch_grid(
        batch_size=batch_size,
        elements_per_batch=elements_per_batch,
        out_dtype=out.dtype,
    )
    launcher = compile_fused_philox_box_muller_noise(
        out_dtype=out.dtype,
        fast_math=fm,
        use_pdl=pdl,
        device=out.device,
    )
    with torch.cuda.device(out.device):
        launcher(
            int(seeds.data_ptr()),
            int(out.data_ptr()),
            batch_size,
            elements_per_batch,
            batch_stride,
            seed_stride,
            sid,
            grid_x,
            grid_y,
            current_cuda_stream(),
        )
    return out


# ---------------------------------------------------------------------------
# Pure-PyTorch exact overflow-free reference (CPU & GPU)
# ---------------------------------------------------------------------------


def _mul_hilo_u32_i64(
    const_m: int, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unsigned 32x32 -> (hi32, lo32) using non-negative int64 intermediates (< 2^34)."""
    m_lo = const_m & 0xFFFF
    m_hi = const_m >> 16
    x_lo = x & 0xFFFF
    x_hi = (x >> 16) & 0xFFFF
    p_ll = m_lo * x_lo
    p_mid = m_hi * x_lo + m_lo * x_hi + (p_ll >> 16)
    lo = (p_ll & 0xFFFF) | ((p_mid & 0xFFFF) << 16)
    hi = (m_hi * x_hi + (p_mid >> 16)) & 0xFFFFFFFF
    return hi, lo


def philox4x32_10_u32_reference(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    k0: torch.Tensor,
    k1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 10-round Philox4x32-10 bijection over uint32 values stored in int64 tensors."""
    mask32 = 0xFFFFFFFF
    x0 = c0.to(torch.int64) & mask32
    x1 = c1.to(torch.int64) & mask32
    x2 = c2.to(torch.int64) & mask32
    x3 = c3.to(torch.int64) & mask32
    rk0 = k0.to(torch.int64) & mask32
    rk1 = k1.to(torch.int64) & mask32
    for _ in range(PHILOX_ROUNDS):
        hi0, lo0 = _mul_hilo_u32_i64(PHILOX_M4x32_0, x0)
        hi1, lo1 = _mul_hilo_u32_i64(PHILOX_M4x32_1, x2)
        next_x0 = (hi1 ^ x1 ^ rk0) & mask32
        next_x1 = lo1
        next_x2 = (hi0 ^ x3 ^ rk1) & mask32
        next_x3 = lo0
        x0, x1, x2, x3 = next_x0, next_x1, next_x2, next_x3
        rk0 = (rk0 + PHILOX_W32_0) & mask32
        rk1 = (rk1 + PHILOX_W32_1) & mask32
    return x0, x1, x2, x3


def u32_to_open_u01_f32_reference(r: torch.Tensor) -> torch.Tensor:
    """Map uint32 values (in int64) strictly into open-interval (0, 1) FP32."""
    r_u32 = r.to(torch.int64) & 0xFFFFFFFF
    u = ((r_u32.double() + 0.5) * _INV_2POW32).float()
    return torch.clamp(u, max=_MAX_OPEN_U_F32)


def fused_philox_box_muller_noise_reference(
    *,
    seeds: torch.Tensor,
    shape: tuple[int, ...] | torch.Size,
    dtype: torch.dtype = torch.float32,
    stream_id: int = 0,
) -> torch.Tensor:
    """Pure-PyTorch exact reference for ``fused_philox_box_muller_noise`` (CPU & GPU)."""
    if not isinstance(seeds, torch.Tensor):
        raise TypeError(f"seeds must be a torch.Tensor, got {type(seeds).__name__}")
    if seeds.ndim != 1 or seeds.dtype != torch.int64:
        raise ValueError(
            f"seeds must be 1D torch.int64, got shape {tuple(seeds.shape)} dtype {seeds.dtype}"
        )
    if not isinstance(shape, (tuple, torch.Size)) or len(shape) < 1:
        raise ValueError(f"shape must be a non-empty tuple of ints, got {shape!r}")
    norm_shape = tuple(
        _validate_int(f"shape[{i}]", int(d) if type(d) is int else d, min_value=0)
        for i, d in enumerate(shape)
    )
    out_dtype = _validate_output_dtype(dtype)
    sid = _validate_int("stream_id", stream_id, min_value=0, max_value=MAX_STREAM_ID)

    batch_size = norm_shape[0]
    if int(seeds.shape[0]) != batch_size:
        raise ValueError(
            f"seeds length ({seeds.shape[0]}) must match shape[0] ({batch_size})"
        )
    elements_per_batch = 1
    for d in norm_shape[1:]:
        elements_per_batch *= d
    if batch_size == 0 or elements_per_batch == 0:
        return torch.empty(norm_shape, dtype=out_dtype, device=seeds.device)

    quads_per_batch = (elements_per_batch + 3) // 4
    if quads_per_batch > MAX_QUADS_PER_BATCH:
        raise ValueError(
            f"elements_per_batch ({elements_per_batch}) requires {quads_per_batch} quads, exceeding 2^32"
        )

    device = seeds.device
    quad_idx = torch.arange(
        quads_per_batch, dtype=torch.int64, device=device
    ).unsqueeze(0)
    c0 = quad_idx.expand(batch_size, quads_per_batch)
    c1 = torch.zeros((), dtype=torch.int64, device=device)
    c2 = torch.full((), sid, dtype=torch.int64, device=device)
    c3 = torch.zeros((), dtype=torch.int64, device=device)

    k0 = (seeds & 0xFFFFFFFF).unsqueeze(1)
    k1 = ((seeds >> 32) & 0xFFFFFFFF).unsqueeze(1)

    r0, r1, r2, r3 = philox4x32_10_u32_reference(c0, c1, c2, c3, k0, k1)
    u0 = u32_to_open_u01_f32_reference(r0)
    u1 = u32_to_open_u01_f32_reference(r1)
    u2 = u32_to_open_u01_f32_reference(r2)
    u3 = u32_to_open_u01_f32_reference(r3)

    rad0 = torch.sqrt(torch.clamp(-2.0 * torch.log(u0), min=0.0))
    theta0 = _TWO_PI * u1
    z0 = rad0 * torch.cos(theta0)
    z1 = rad0 * torch.sin(theta0)

    rad2 = torch.sqrt(torch.clamp(-2.0 * torch.log(u2), min=0.0))
    theta2 = _TWO_PI * u3
    z2 = rad2 * torch.cos(theta2)
    z3 = rad2 * torch.sin(theta2)

    quads_f32 = torch.stack((z0, z1, z2, z3), dim=-1).reshape(
        batch_size, quads_per_batch * 4
    )
    trimmed = quads_f32[:, :elements_per_batch]
    return trimmed.to(out_dtype).reshape(norm_shape).contiguous()


__all__ = [
    "FUSED_PHILOX_BOX_MULLER_COMPILE_ID",
    "FUSED_PHILOX_BOX_MULLER_COMPILE_VERSION",
    "FusedPhiloxBoxMullerNoiseKernel",
    "FusedPhiloxBoxMullerNoiseKey",
    "MAX_CUDA_DEVICE_ORDINAL",
    "MAX_GRID_X",
    "MAX_GRID_Y",
    "MAX_QUADS_PER_BATCH",
    "MAX_STREAM_ID",
    "PHILOX_M4x32_0",
    "PHILOX_M4x32_1",
    "PHILOX_ROUNDS",
    "PHILOX_W32_0",
    "PHILOX_W32_1",
    "SUPPORTED_OUTPUT_DTYPES",
    "THREADS_PER_BLOCK",
    "clear_caches",
    "compile_fused_philox_box_muller_noise",
    "compute_launch_grid",
    "fused_philox_box_muller_noise",
    "fused_philox_box_muller_noise_reference",
    "is_supported",
    "philox4x32_10_u32_reference",
    "u32_to_open_u01_f32_reference",
]
