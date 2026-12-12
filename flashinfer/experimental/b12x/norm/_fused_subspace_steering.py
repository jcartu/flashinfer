# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused rank-K orthogonal subspace steering.

Projects input activations ``x`` (``[M, D]`` or ``[B, S, D]`` in BF16, FP16,
or FP32) against an orthonormal FP32 subspace ``basis: FP32[K, D]``
(``K in {1, 2, 4}``) with per-batch, per-token, or broadcast FP32 ``scale``
and uniform or per-component ``strength``:

  - Bitwise-exact stock identity bypass: whenever ``scale[row] == 0.0``
    (including ``-0.0``), output copies raw input bits without FP32 round-trip
    or rounding drift, even inside mixed batches where other rows have nonzero
    scale. Exact in-place calls leave bypassed rows untouched.
  - Active rows (``scale[row] != 0.0``): compute
    ``proj_k = sum_d (x_f32[d] * basis[k, d])`` via warp and block FP32
    reduction, then store
    ``y[d] = cast(x_f32[d] - sum_k ((scale[row] * strength[k]) * proj_k * basis[k, d]))``.

Supports both out-of-place and exact in-place execution, dynamic runtime
``grid_x`` (no specialization on ``B``, ``S``, or ``M``), CUDA Graph capture,
and SM120 Programmatic Dependent Launch (PDL).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import re
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
import torch

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_nc_f32,
    ld_global_nc_v4_f32,
    ld_global_u16,
    ld_global_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u16,
    st_global_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)

FUSED_SUBSPACE_STEERING_COMPILE_ID = "norm.fused_subspace_steering"
FUSED_SUBSPACE_STEERING_COMPILE_VERSION = 1
SUPPORTED_RANKS = (1, 2, 4)
MAX_HIDDEN_DIM = 65536
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DTYPE_TO_CODE = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}
_CODE_TO_DTYPE = {code: dtype for dtype, code in _DTYPE_TO_CODE.items()}
_CUDA_DEVICE_RE = re.compile(r"cuda:(0|[1-9][0-9]{0,2})\Z", re.ASCII)
_MAX_CUDA_ORDINAL = 127
_MAX_FP32_MAG = 3.4028234663852886e38


def _fadd(a, b):
    return a + b


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _unpack8_bf16(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    return (
        u32_as_f32(w0 << Uint32(16)),
        u32_as_f32(w0 & Uint32(0xFFFF0000)),
        u32_as_f32(w1 << Uint32(16)),
        u32_as_f32(w1 & Uint32(0xFFFF0000)),
        u32_as_f32(w2 << Uint32(16)),
        u32_as_f32(w2 & Uint32(0xFFFF0000)),
        u32_as_f32(w3 << Uint32(16)),
        u32_as_f32(w3 & Uint32(0xFFFF0000)),
    )


@cute.jit
def _unpack8_fp16(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    f0, f1 = f16x2_to_f32x2(w0)
    f2, f3 = f16x2_to_f32x2(w1)
    f4, f5 = f16x2_to_f32x2(w2)
    f6, f7 = f16x2_to_f32x2(w3)
    return (f0, f1, f2, f3, f4, f5, f6, f7)


def _require_strict_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int (not bool), got {value!r}")
    return value


def _require_strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def validate_steering_geometry(
    *,
    hidden_dim: int,
    rank: int,
    dtype_code: str = "bf16",
    vec_aligned: bool = True,
    use_pdl: bool = False,
) -> None:
    """Validate static subspace-steering kernel geometry and options."""
    _require_strict_int(hidden_dim, "hidden_dim")
    _require_strict_int(rank, "rank")
    _require_strict_bool(vec_aligned, "vec_aligned")
    _require_strict_bool(use_pdl, "use_pdl")
    if not (1 <= hidden_dim <= MAX_HIDDEN_DIM):
        raise ValueError(
            f"hidden_dim must be in [1, {MAX_HIDDEN_DIM}], got {hidden_dim!r}"
        )
    if rank not in SUPPORTED_RANKS:
        raise ValueError(f"rank must be one of {SUPPORTED_RANKS}, got {rank!r}")
    if dtype_code not in _CODE_TO_DTYPE:
        raise ValueError(
            f"dtype_code must be one of {tuple(_CODE_TO_DTYPE)}, got {dtype_code!r}"
        )
    if vec_aligned:
        vec_elems = 4 if dtype_code == "fp32" else 8
        if hidden_dim % vec_elems != 0:
            raise ValueError(
                f"vec_aligned=True requires hidden_dim ({hidden_dim}) divisible by {vec_elems} "
                f"for dtype_code={dtype_code!r}"
            )


def _resolve_cuda_device(
    device: torch.device | str | int | None,
    *,
    require_available: bool,
) -> torch.device | None:
    """Parse and range-check a CUDA device without letting ordinals wrap."""
    if isinstance(device, bool):
        return None
    if device is None:
        if not torch.cuda.is_available():
            return None
        count = int(torch.cuda.device_count())
        if count <= 0:
            return None
        ordinal = int(torch.cuda.current_device())
        if not (0 <= ordinal < count and ordinal <= _MAX_CUDA_ORDINAL):
            return None
        return torch.device("cuda", ordinal)
    if type(device) is int:
        if not (0 <= device <= _MAX_CUDA_ORDINAL):
            return None
        if require_available:
            if not torch.cuda.is_available():
                return None
            if device >= int(torch.cuda.device_count()):
                return None
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            if not torch.cuda.is_available():
                return None
            count = int(torch.cuda.device_count())
            if count <= 0:
                return None
            ordinal = int(torch.cuda.current_device())
            if not (0 <= ordinal < count and ordinal <= _MAX_CUDA_ORDINAL):
                return None
            return torch.device("cuda", ordinal)
        match = _CUDA_DEVICE_RE.fullmatch(device)
        if match is None:
            return None
        ordinal = int(match.group(1))
        if not (0 <= ordinal <= _MAX_CUDA_ORDINAL):
            return None
        if require_available:
            if not torch.cuda.is_available():
                return None
            if ordinal >= int(torch.cuda.device_count()):
                return None
        return torch.device("cuda", ordinal)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        if device.index is None:
            if not torch.cuda.is_available():
                return None
            count = int(torch.cuda.device_count())
            if count <= 0:
                return None
            ordinal = int(torch.cuda.current_device())
            if not (0 <= ordinal < count and ordinal <= _MAX_CUDA_ORDINAL):
                return None
            return torch.device("cuda", ordinal)
        ordinal = int(device.index)
        if not (0 <= ordinal <= _MAX_CUDA_ORDINAL):
            return None
        if require_available:
            if not torch.cuda.is_available():
                return None
            if ordinal >= int(torch.cuda.device_count()):
                return None
        return torch.device("cuda", ordinal)
    return None


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` is a valid SM120/SM121 CUDA device for b12x.

    Capability gating is advisory and caller-owned: ``compile_fused_subspace_steering``
    and ``fused_subspace_steering`` do not invoke ``is_supported()`` on every launch.
    """
    try:
        resolved = _resolve_cuda_device(device, require_available=True)
        if resolved is None:
            return False
        return bool(default_is_supported(resolved))
    except (RuntimeError, ValueError, TypeError, AssertionError):
        return False


class FusedSubspaceSteeringKernel:
    """Single-launch SM120 CuTe-DSL fused rank-K orthogonal subspace steering kernel."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        rank: int,
        dtype_code: str = "bf16",
        vec_aligned: bool = True,
        use_pdl: bool = False,
    ):
        validate_steering_geometry(
            hidden_dim=hidden_dim,
            rank=rank,
            dtype_code=dtype_code,
            vec_aligned=vec_aligned,
            use_pdl=use_pdl,
        )
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.dtype_code = dtype_code
        self.vec_aligned = vec_aligned
        self.use_pdl = use_pdl

        self.elem_bytes = 4 if dtype_code == "fp32" else 2
        self.vec_elems = (4 if dtype_code == "fp32" else 8) if vec_aligned else 1
        self.n_vecs = hidden_dim // self.vec_elems
        self.block_threads = 128 if self.n_vecs <= 128 else 256
        self.num_warps = self.block_threads // 32
        self.iters = (self.n_vecs + self.block_threads - 1) // self.block_threads
        self.cache_x_in_regs = (self.iters * self.vec_elems) <= 32

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        basis_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        strength_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        num_rows: Int32,
        rows_per_scale: Int32,
        strength_mode: Int32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x_ptr),
            _flat(basis_ptr),
            _flat(scale_ptr),
            _flat(strength_ptr),
            _flat(out_ptr),
            rows_per_scale,
            strength_mode,
            s0,
            s1,
            s2,
            s3,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(self.block_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_basis_v4(self, addr):
        if const_expr(self.use_pdl):
            return ld_global_v4_f32(addr)
        return ld_global_nc_v4_f32(addr)

    @cute.jit
    def _load_basis_f32(self, addr):
        if const_expr(self.use_pdl):
            return ld_global_f32(addr)
        return ld_global_nc_f32(addr)

    @cute.kernel
    def kernel(
        self,
        x_bytes: cute.Tensor,
        basis_flat: cute.Tensor,
        scale_flat: cute.Tensor,
        strength_flat: cute.Tensor,
        out_bytes: cute.Tensor,
        rows_per_scale: Int32,
        strength_mode: Int32,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
    ):
        row = Int32(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        allocator = cutlass.utils.SmemAllocator()
        s_warp = allocator.allocate_tensor(
            Float32,
            cute.make_layout((self.rank * self.num_warps,)),
            byte_alignment=16,
        )
        s_coeff = allocator.allocate_tensor(
            Float32,
            cute.make_layout((self.rank,)),
            byte_alignment=16,
        )

        # Under PDL, wait for any prior producer kernel stores before dynamic loads/stores.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        x_base = get_ptr_as_int64(x_bytes, Int64(0))
        out_base = get_ptr_as_int64(out_bytes, Int64(0))
        basis_base = get_ptr_as_int64(basis_flat, Int64(0))
        row_byte_off = Int64(row) * Int64(self.hidden_dim * self.elem_bytes)

        scale_idx = Int32(0)
        if rows_per_scale > Int32(0):
            scale_idx = row // rows_per_scale
        row_scale = Float32(scale_flat[scale_idx])
        is_zero_scale = (f32_to_raw_bits(row_scale) & Uint32(0x7FFFFFFF)) == Uint32(0)

        if is_zero_scale:
            # Bitwise-exact stock identity bypass: copy raw integer words out-of-place,
            # or leave memory untouched in-place (zero FP32 round-trip, preserves NaN payloads and -0.0).
            if out_base != x_base:
                if const_expr(self.vec_aligned):
                    for it in cutlass.range_constexpr(self.iters):
                        v = tid + Int32(it * self.block_threads)
                        if v < Int32(self.n_vecs):
                            off = row_byte_off + Int64(v) * Int64(16)
                            w0, w1, w2, w3 = ld_global_v4_u32(x_base + off)
                            st_global_v4_u32(out_base + off, w0, w1, w2, w3)
                else:
                    for it in cutlass.range_constexpr(self.iters):
                        col = tid + Int32(it * self.block_threads)
                        if col < Int32(self.hidden_dim):
                            off = row_byte_off + Int64(col) * Int64(self.elem_bytes)
                            if const_expr(self.elem_bytes == 2):
                                raw16 = Uint32(ld_global_u16(x_base + off))
                                st_global_u16(out_base + off, raw16)
                            else:
                                raw32 = ld_global_u32(x_base + off)
                                st_global_u32(out_base + off, raw32)
        else:
            dots = cute.make_rmem_tensor((self.rank,), Float32)
            for k in cutlass.range_constexpr(self.rank):
                dots[k] = Float32(0.0)

            if const_expr(self.cache_x_in_regs):
                x_cache = cute.make_rmem_tensor((self.iters, self.vec_elems), Float32)

            # Pass 1: Read x and accumulate FP32 projections proj_k = sum_d x[d] * basis[k, d].
            if const_expr(self.vec_aligned and self.dtype_code != "fp32"):
                for it in cutlass.range_constexpr(self.iters):
                    v = tid + Int32(it * self.block_threads)
                    if v < Int32(self.n_vecs):
                        x_off = row_byte_off + Int64(v) * Int64(16)
                        w0, w1, w2, w3 = ld_global_v4_u32(x_base + x_off)
                        if const_expr(self.dtype_code == "bf16"):
                            x0, x1, x2, x3, x4, x5, x6, x7 = _unpack8_bf16(
                                w0, w1, w2, w3
                            )
                        else:
                            x0, x1, x2, x3, x4, x5, x6, x7 = _unpack8_fp16(
                                w0, w1, w2, w3
                            )
                        if const_expr(self.cache_x_in_regs):
                            x_cache[it, 0] = x0
                            x_cache[it, 1] = x1
                            x_cache[it, 2] = x2
                            x_cache[it, 3] = x3
                            x_cache[it, 4] = x4
                            x_cache[it, 5] = x5
                            x_cache[it, 6] = x6
                            x_cache[it, 7] = x7
                        for k in cutlass.range_constexpr(self.rank):
                            b_off = Int64(k) * Int64(self.hidden_dim * 4) + Int64(
                                v
                            ) * Int64(32)
                            b0, b1, b2, b3 = self._load_basis_v4(basis_base + b_off)
                            b4, b5, b6, b7 = self._load_basis_v4(
                                basis_base + b_off + Int64(16)
                            )
                            dots[k] = (
                                dots[k]
                                + x0 * b0
                                + x1 * b1
                                + x2 * b2
                                + x3 * b3
                                + x4 * b4
                                + x5 * b5
                                + x6 * b6
                                + x7 * b7
                            )
            elif const_expr(self.vec_aligned and self.dtype_code == "fp32"):
                for it in cutlass.range_constexpr(self.iters):
                    v = tid + Int32(it * self.block_threads)
                    if v < Int32(self.n_vecs):
                        x_off = row_byte_off + Int64(v) * Int64(16)
                        w0, w1, w2, w3 = ld_global_v4_u32(x_base + x_off)
                        x0 = u32_as_f32(w0)
                        x1 = u32_as_f32(w1)
                        x2 = u32_as_f32(w2)
                        x3 = u32_as_f32(w3)
                        if const_expr(self.cache_x_in_regs):
                            x_cache[it, 0] = x0
                            x_cache[it, 1] = x1
                            x_cache[it, 2] = x2
                            x_cache[it, 3] = x3
                        for k in cutlass.range_constexpr(self.rank):
                            b_off = Int64(k) * Int64(self.hidden_dim * 4) + Int64(
                                v
                            ) * Int64(16)
                            b0, b1, b2, b3 = self._load_basis_v4(basis_base + b_off)
                            dots[k] = dots[k] + x0 * b0 + x1 * b1 + x2 * b2 + x3 * b3
            else:
                for it in cutlass.range_constexpr(self.iters):
                    col = tid + Int32(it * self.block_threads)
                    if col < Int32(self.hidden_dim):
                        x_off = row_byte_off + Int64(col) * Int64(self.elem_bytes)
                        if const_expr(self.dtype_code == "bf16"):
                            raw16 = Uint32(ld_global_u16(x_base + x_off))
                            xv = u32_as_f32(raw16 << Uint32(16))
                        elif const_expr(self.dtype_code == "fp16"):
                            raw16 = Uint32(ld_global_u16(x_base + x_off))
                            xv, _ = f16x2_to_f32x2(raw16)
                        else:
                            xv = ld_global_f32(x_base + x_off)
                        if const_expr(self.cache_x_in_regs):
                            x_cache[it, 0] = xv
                        for k in cutlass.range_constexpr(self.rank):
                            b_off = Int64(k) * Int64(self.hidden_dim * 4) + Int64(
                                col
                            ) * Int64(4)
                            bk = self._load_basis_f32(basis_base + b_off)
                            dots[k] = dots[k] + xv * bk

            # Warp + block FP32 reduction across CTA.
            for k in cutlass.range_constexpr(self.rank):
                wsum = warp_reduce(dots[k], _fadd, width=32)
                if lane == Int32(0):
                    s_warp[Int32(k * self.num_warps) + warp] = wsum

            cute.arch.sync_threads()

            if tid == Int32(0):
                for k in cutlass.range_constexpr(self.rank):
                    proj_k = Float32(0.0)
                    for w in cutlass.range_constexpr(self.num_warps):
                        proj_k = proj_k + s_warp[Int32(k * self.num_warps + w)]
                    st_k = s0
                    if const_expr(k == 1):
                        st_k = s1
                    elif const_expr(k == 2):
                        st_k = s2
                    elif const_expr(k == 3):
                        st_k = s3
                    if strength_mode == Int32(1):
                        st_k = Float32(strength_flat[0])
                    elif strength_mode == Int32(2):
                        st_k = Float32(strength_flat[k])
                    s_coeff[k] = (row_scale * st_k) * proj_k

            cute.arch.sync_threads()

            coeffs = cute.make_rmem_tensor((self.rank,), Float32)
            for k in cutlass.range_constexpr(self.rank):
                coeffs[k] = s_coeff[k]

            # Pass 2: Subtract projected subspace components and store cast output.
            # All input reads for reduction completed before sync_threads(), so in-place writes are safe.
            if const_expr(self.vec_aligned and self.dtype_code != "fp32"):
                for it in cutlass.range_constexpr(self.iters):
                    v = tid + Int32(it * self.block_threads)
                    if v < Int32(self.n_vecs):
                        if const_expr(self.cache_x_in_regs):
                            y0 = x_cache[it, 0]
                            y1 = x_cache[it, 1]
                            y2 = x_cache[it, 2]
                            y3 = x_cache[it, 3]
                            y4 = x_cache[it, 4]
                            y5 = x_cache[it, 5]
                            y6 = x_cache[it, 6]
                            y7 = x_cache[it, 7]
                        else:
                            x_off = row_byte_off + Int64(v) * Int64(16)
                            w0, w1, w2, w3 = ld_global_v4_u32(x_base + x_off)
                            if const_expr(self.dtype_code == "bf16"):
                                y0, y1, y2, y3, y4, y5, y6, y7 = _unpack8_bf16(
                                    w0, w1, w2, w3
                                )
                            else:
                                y0, y1, y2, y3, y4, y5, y6, y7 = _unpack8_fp16(
                                    w0, w1, w2, w3
                                )
                        for k in cutlass.range_constexpr(self.rank):
                            ck = coeffs[k]
                            b_off = Int64(k) * Int64(self.hidden_dim * 4) + Int64(
                                v
                            ) * Int64(32)
                            b0, b1, b2, b3 = self._load_basis_v4(basis_base + b_off)
                            b4, b5, b6, b7 = self._load_basis_v4(
                                basis_base + b_off + Int64(16)
                            )
                            y0 = y0 - ck * b0
                            y1 = y1 - ck * b1
                            y2 = y2 - ck * b2
                            y3 = y3 - ck * b3
                            y4 = y4 - ck * b4
                            y5 = y5 - ck * b5
                            y6 = y6 - ck * b6
                            y7 = y7 - ck * b7
                        out_off = row_byte_off + Int64(v) * Int64(16)
                        if const_expr(self.dtype_code == "bf16"):
                            st_global_v4_u32(
                                out_base + out_off,
                                pack_f32x2_to_bf16x2(y0, y1),
                                pack_f32x2_to_bf16x2(y2, y3),
                                pack_f32x2_to_bf16x2(y4, y5),
                                pack_f32x2_to_bf16x2(y6, y7),
                            )
                        else:
                            st_global_v4_u32(
                                out_base + out_off,
                                pack_f32x2_to_f16x2(y0, y1),
                                pack_f32x2_to_f16x2(y2, y3),
                                pack_f32x2_to_f16x2(y4, y5),
                                pack_f32x2_to_f16x2(y6, y7),
                            )
            elif const_expr(self.vec_aligned and self.dtype_code == "fp32"):
                for it in cutlass.range_constexpr(self.iters):
                    v = tid + Int32(it * self.block_threads)
                    if v < Int32(self.n_vecs):
                        if const_expr(self.cache_x_in_regs):
                            y0 = x_cache[it, 0]
                            y1 = x_cache[it, 1]
                            y2 = x_cache[it, 2]
                            y3 = x_cache[it, 3]
                        else:
                            x_off = row_byte_off + Int64(v) * Int64(16)
                            w0, w1, w2, w3 = ld_global_v4_u32(x_base + x_off)
                            y0 = u32_as_f32(w0)
                            y1 = u32_as_f32(w1)
                            y2 = u32_as_f32(w2)
                            y3 = u32_as_f32(w3)
                        for k in cutlass.range_constexpr(self.rank):
                            ck = coeffs[k]
                            b_off = Int64(k) * Int64(self.hidden_dim * 4) + Int64(
                                v
                            ) * Int64(16)
                            b0, b1, b2, b3 = self._load_basis_v4(basis_base + b_off)
                            y0 = y0 - ck * b0
                            y1 = y1 - ck * b1
                            y2 = y2 - ck * b2
                            y3 = y3 - ck * b3
                        out_off = row_byte_off + Int64(v) * Int64(16)
                        st_global_v4_f32(out_base + out_off, y0, y1, y2, y3)
            else:
                for it in cutlass.range_constexpr(self.iters):
                    col = tid + Int32(it * self.block_threads)
                    if col < Int32(self.hidden_dim):
                        x_off = row_byte_off + Int64(col) * Int64(self.elem_bytes)
                        if const_expr(self.cache_x_in_regs):
                            yv = x_cache[it, 0]
                        elif const_expr(self.dtype_code == "bf16"):
                            raw16 = Uint32(ld_global_u16(x_base + x_off))
                            yv = u32_as_f32(raw16 << Uint32(16))
                        elif const_expr(self.dtype_code == "fp16"):
                            raw16 = Uint32(ld_global_u16(x_base + x_off))
                            yv, _ = f16x2_to_f32x2(raw16)
                        else:
                            yv = ld_global_f32(x_base + x_off)
                        for k in cutlass.range_constexpr(self.rank):
                            ck = coeffs[k]
                            b_off = Int64(k) * Int64(self.hidden_dim * 4) + Int64(
                                col
                            ) * Int64(4)
                            bk = self._load_basis_f32(basis_base + b_off)
                            yv = yv - ck * bk
                        out_off = row_byte_off + Int64(col) * Int64(self.elem_bytes)
                        if const_expr(self.dtype_code == "bf16"):
                            st_global_u16(
                                out_base + out_off,
                                pack_f32x2_to_bf16x2(yv, Float32(0.0)),
                            )
                        elif const_expr(self.dtype_code == "fp16"):
                            st_global_u16(
                                out_base + out_off,
                                pack_f32x2_to_f16x2(yv, Float32(0.0)),
                            )
                        else:
                            st_global_f32(out_base + out_off, yv)

        cute.arch.sync_threads()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedSubspaceSteeringKey:
    device_ordinal: int
    hidden_dim: int
    rank: int
    dtype_code: str
    vec_aligned: bool
    use_pdl: bool


class CompiledSubspaceSteering:
    """Carrier binding a compiled CuTe executable to its exact program keys."""

    def __init__(self, key: FusedSubspaceSteeringKey, compiled: object):
        self.key = key
        self.compiled = compiled


_PROGRAM_CACHE: dict[FusedSubspaceSteeringKey, CompiledSubspaceSteering] = {}
_PROGRAM_CACHE_LOCK = threading.RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled subspace-steering programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def _record_and_retain(carrier: CompiledSubspaceSteering) -> None:
    deps = getattr(carrier, "__b12x_dependencies__", (carrier.compiled,))
    for dep in deps:
        for prog_key in program_keys(dep):
            record_program(prog_key, dep)
    retain_program_carriers(carrier)


def _normalize_dtype_code(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, str):
        if dtype not in _CODE_TO_DTYPE:
            raise ValueError(
                f"dtype must be one of {tuple(_CODE_TO_DTYPE)}, got {dtype!r}"
            )
        return dtype
    if dtype not in _DTYPE_TO_CODE:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    return _DTYPE_TO_CODE[dtype]


def compile_fused_subspace_steering(
    *,
    hidden_dim: int,
    rank: int,
    dtype: torch.dtype | str = torch.bfloat16,
    vec_aligned: bool = True,
    use_pdl: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> CompiledSubspaceSteering:
    """Compile and cache ``FusedSubspaceSteeringKernel`` for static geometry."""
    dtype_code = _normalize_dtype_code(dtype)
    validate_steering_geometry(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype_code=dtype_code,
        vec_aligned=vec_aligned,
        use_pdl=use_pdl,
    )
    dev = _resolve_cuda_device(device, require_available=False)
    if dev is None or dev.index is None:
        raise ValueError(f"Valid CUDA device required for compilation, got {device!r}")

    key = FusedSubspaceSteeringKey(
        device_ordinal=int(dev.index),
        hidden_dim=hidden_dim,
        rank=rank,
        dtype_code=dtype_code,
        vec_aligned=vec_aligned,
        use_pdl=use_pdl,
    )
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
    if cached is not None:
        _record_and_retain(cached)
        return cached

    entry = FusedSubspaceSteeringKernel(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype_code=dtype_code,
        vec_aligned=vec_aligned,
        use_pdl=use_pdl,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)

    with torch.cuda.device(dev):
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
                "fused_subspace_steering encountered a compile cache miss during CUDA Graph "
                "capture; pre-compile via compile_fused_subspace_steering(...) before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        x_align = 16 if vec_aligned else (4 if dtype_code == "fp32" else 2)
        basis_align = 16 if vec_aligned else 4
        fake_ptrs = (
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=x_align),
            make_ptr(
                cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=basis_align
            ),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=x_align),
        )
        program = b12x_compile(
            entry,
            *fake_ptrs,
            Int32(1),
            Int32(1),
            Int32(0),
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_SUBSPACE_STEERING_COMPILE_ID,
                FUSED_SUBSPACE_STEERING_COMPILE_VERSION,
                (
                    hidden_dim,
                    rank,
                    dtype_code,
                    vec_aligned,
                    use_pdl,
                ),
            ),
        )
        if not planning() and not compile_only_launches_enabled():
            load_programs(program)

    carrier = CompiledSubspaceSteering(key, program)
    attach_programs(carrier, program)
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE[key] = carrier
    _record_and_retain(carrier)
    return carrier


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = int(tensor.data_ptr())
    elem = int(tensor.element_size())
    if tensor.ndim == 0:
        return (start, start + elem)
    end = start + elem
    for dim, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if dim > 1:
            end += (int(dim) - 1) * abs(int(stride)) * elem
    return (start, end)


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _is_exact_same_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device == b.device
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
    )


def _validate_strength(
    strength: float | Sequence[float] | torch.Tensor,
    *,
    rank: int,
    device: torch.device,
) -> tuple[int, torch.Tensor | None, tuple[float, float, float, float]]:
    if isinstance(strength, bool):
        raise ValueError(f"strength must not be a bool, got {strength!r}")
    if isinstance(strength, torch.Tensor):
        if strength.device != device:
            raise ValueError(
                f"strength tensor must be on {device}, got {strength.device}"
            )
        if strength.dtype != torch.float32:
            raise ValueError(
                f"strength tensor must have dtype torch.float32, got {strength.dtype}"
            )
        if not strength.is_contiguous():
            raise ValueError("strength tensor must be contiguous")
        if strength.ndim == 0 or strength.shape == (1,):
            return 1, strength, (0.0, 0.0, 0.0, 0.0)
        if strength.shape == (rank,):
            return 2, strength, (0.0, 0.0, 0.0, 0.0)
        raise ValueError(
            f"strength tensor shape must be (), (1,), or ({rank},), got {tuple(strength.shape)}"
        )
    if isinstance(strength, (int, float)):
        val = float(strength)
        if not math.isfinite(val) or abs(val) > _MAX_FP32_MAG:
            raise ValueError(f"strength must be finite in FP32, got {strength!r}")
        return 0, None, (val, val, val, val)
    if isinstance(strength, Sequence) and not isinstance(strength, (str, bytes)):
        if len(strength) != rank:
            raise ValueError(
                f"strength sequence length must match rank ({rank}), got {len(strength)}"
            )
        vals: list[float] = []
        for idx, item in enumerate(strength):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(
                    f"strength[{idx}] must be a real number (not bool), got {item!r}"
                )
            fval = float(item)
            if not math.isfinite(fval) or abs(fval) > _MAX_FP32_MAG:
                raise ValueError(
                    f"strength[{idx}] must be finite in FP32, got {item!r}"
                )
            vals.append(fval)
        padded = tuple(vals + [0.0] * (4 - len(vals)))
        return 0, None, padded  # type: ignore[return-value]
    raise ValueError(
        f"strength must be a float, sequence of {rank} floats, or FP32 tensor, got {type(strength).__name__}"
    )


def _validate_inputs(
    *,
    x: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
    strength: float | Sequence[float] | torch.Tensor,
    out: torch.Tensor | None,
    require_cuda: bool,
) -> tuple[
    torch.Tensor,
    int,
    int,
    int,
    int,
    int,
    torch.Tensor | None,
    tuple[float, float, float, float],
]:
    if not isinstance(x, torch.Tensor):
        raise ValueError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not isinstance(basis, torch.Tensor):
        raise ValueError(f"basis must be a torch.Tensor, got {type(basis).__name__}")
    if not isinstance(scale, torch.Tensor):
        raise ValueError(f"scale must be a torch.Tensor, got {type(scale).__name__}")
    if x.ndim not in (2, 3):
        raise ValueError(
            f"x must have rank 2 ([M, D]) or rank 3 ([B, S, D]), got shape {tuple(x.shape)}"
        )
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x dtype must be in {SUPPORTED_DTYPES}, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    device = x.device
    if require_cuda and device.type != "cuda":
        raise ValueError(f"CUDA tensor required, got device {device!r}")

    hidden_dim = int(x.shape[-1])
    num_rows = int(x.shape[0]) if x.ndim == 2 else int(x.shape[0] * x.shape[1])
    if num_rows >= 2**31:
        raise ValueError(f"row count {num_rows} exceeds Int32 grid_x domain")

    if basis.device != device:
        raise ValueError(f"basis must be on {device}, got {basis.device}")
    if basis.dtype != torch.float32:
        raise ValueError(f"basis must have dtype torch.float32, got {basis.dtype}")
    if basis.ndim != 2 or not basis.is_contiguous():
        raise ValueError(
            f"basis must be contiguous FP32[K, D], got shape {tuple(basis.shape)}"
        )
    rank = int(basis.shape[0])
    if int(basis.shape[1]) != hidden_dim:
        raise ValueError(
            f"basis width ({basis.shape[1]}) does not match x hidden_dim ({hidden_dim})"
        )
    validate_steering_geometry(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype_code=_DTYPE_TO_CODE[x.dtype],
        vec_aligned=False,
    )

    if scale.device != device:
        raise ValueError(f"scale must be on {device}, got {scale.device}")
    if scale.dtype != torch.float32:
        raise ValueError(f"scale must have dtype torch.float32, got {scale.dtype}")
    if not scale.is_contiguous():
        raise ValueError("scale must be contiguous")

    if scale.ndim == 0 or scale.shape == (1,):
        rows_per_scale = 0
    elif x.ndim == 2 and scale.shape == (x.shape[0],):
        rows_per_scale = 1
    elif x.ndim == 3 and scale.shape == (x.shape[0],):
        rows_per_scale = int(x.shape[1])
    elif x.ndim == 3 and scale.shape == (x.shape[0], x.shape[1]):
        rows_per_scale = 1
    else:
        raise ValueError(
            f"scale shape {tuple(scale.shape)} is incompatible with x shape {tuple(x.shape)}"
        )

    strength_mode, strength_tensor, strength_scalars = _validate_strength(
        strength, rank=rank, device=device
    )

    if out is None:
        out_tensor = torch.empty_like(x)
    else:
        if not isinstance(out, torch.Tensor):
            raise ValueError(f"out must be a torch.Tensor, got {type(out).__name__}")
        if out.device != device:
            raise ValueError(f"out must be on {device}, got {out.device}")
        if out.dtype != x.dtype:
            raise ValueError(f"out dtype ({out.dtype}) must match x dtype ({x.dtype})")
        if out.shape != x.shape:
            raise ValueError(
                f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"
            )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        out_tensor = out

    # Alias validation: exact in-place out == x is allowed; partial x/out overlap
    # and any overlap between out and basis, scale, or strength tensors are rejected.
    out_span = _tensor_byte_span(out_tensor)
    if out_span is not None:
        if not _is_exact_same_buffer(x, out_tensor) and _spans_overlap(
            _tensor_byte_span(x), out_span
        ):
            raise ValueError(
                "out may alias x exactly in-place, but partial overlap is forbidden"
            )
        if _spans_overlap(_tensor_byte_span(basis), out_span):
            raise ValueError("out must not overlap basis")
        if _spans_overlap(_tensor_byte_span(scale), out_span):
            raise ValueError("out must not overlap scale")
        if strength_tensor is not None and _spans_overlap(
            _tensor_byte_span(strength_tensor), out_span
        ):
            raise ValueError("out must not overlap strength")

    return (
        out_tensor,
        num_rows,
        hidden_dim,
        rank,
        rows_per_scale,
        strength_mode,
        strength_tensor,
        strength_scalars,
    )


def _can_use_vec16(
    x: torch.Tensor, basis: torch.Tensor, out: torch.Tensor, hidden_dim: int
) -> bool:
    vec_elems = 4 if x.dtype == torch.float32 else 8
    return (
        hidden_dim % vec_elems == 0
        and (x.data_ptr() % 16) == 0
        and (basis.data_ptr() % 16) == 0
        and (out.data_ptr() % 16) == 0
    )


def _run_compiled_carrier(
    carrier: CompiledSubspaceSteering,
    *,
    x: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
    strength_mode: int,
    strength_tensor: torch.Tensor | None,
    strength_scalars: tuple[float, float, float, float],
    out: torch.Tensor,
    num_rows: int,
    rows_per_scale: int,
) -> torch.Tensor:
    if num_rows == 0:
        return out
    vec_aligned = carrier.key.vec_aligned
    dtype_code = carrier.key.dtype_code
    x_align = 16 if vec_aligned else (4 if dtype_code == "fp32" else 2)
    basis_align = 16 if vec_aligned else 4
    s_ptr_tensor = strength_tensor if strength_tensor is not None else scale
    ptrs = (
        make_ptr(
            cutlass.Uint8, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=x_align
        ),
        make_ptr(
            cutlass.Float32,
            basis.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=basis_align,
        ),
        make_ptr(
            cutlass.Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(
            cutlass.Float32,
            s_ptr_tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Uint8,
            out.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=x_align,
        ),
    )
    with torch.cuda.device(x.device):
        run_compiled(
            carrier.compiled,
            (
                *ptrs,
                Int32(num_rows),
                Int32(rows_per_scale),
                Int32(strength_mode),
                Float32(strength_scalars[0]),
                Float32(strength_scalars[1]),
                Float32(strength_scalars[2]),
                Float32(strength_scalars[3]),
                current_cuda_stream(),
            ),
        )
    return out


def fused_subspace_steering(
    x: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
    *,
    strength: float | Sequence[float] | torch.Tensor = 1.0,
    out: torch.Tensor | None = None,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Apply single-launch fused rank-K orthogonal subspace steering on SM120 CUDA."""
    _require_strict_bool(use_pdl, "use_pdl")
    (
        out_tensor,
        num_rows,
        hidden_dim,
        rank,
        rows_per_scale,
        strength_mode,
        strength_tensor,
        strength_scalars,
    ) = _validate_inputs(
        x=x,
        basis=basis,
        scale=scale,
        strength=strength,
        out=out,
        require_cuda=True,
    )
    if num_rows == 0:
        return out_tensor
    vec_aligned = _can_use_vec16(x, basis, out_tensor, hidden_dim)
    carrier = compile_fused_subspace_steering(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype=x.dtype,
        vec_aligned=vec_aligned,
        use_pdl=use_pdl,
        device=x.device,
    )
    return _run_compiled_carrier(
        carrier,
        x=x,
        basis=basis,
        scale=scale,
        strength_mode=strength_mode,
        strength_tensor=strength_tensor,
        strength_scalars=strength_scalars,
        out=out_tensor,
        num_rows=num_rows,
        rows_per_scale=rows_per_scale,
    )


def fused_subspace_steering_reference(
    x: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
    *,
    strength: float | Sequence[float] | torch.Tensor = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference (CPU and GPU) with bitwise-exact stock identity bypass."""
    (
        out_tensor,
        num_rows,
        hidden_dim,
        rank,
        rows_per_scale,
        strength_mode,
        strength_tensor,
        strength_scalars,
    ) = _validate_inputs(
        x=x,
        basis=basis,
        scale=scale,
        strength=strength,
        out=out,
        require_cuda=False,
    )
    if num_rows == 0:
        return out_tensor

    x_2d = x.reshape(num_rows, hidden_dim)
    out_2d = out_tensor.reshape(num_rows, hidden_dim)
    same_buffer = _is_exact_same_buffer(x, out_tensor)

    scale_flat = scale.reshape(-1)
    if rows_per_scale == 0:
        scale_rows = scale_flat[0].expand(num_rows)
    elif rows_per_scale == 1:
        scale_rows = scale_flat
    else:
        scale_rows = scale_flat.repeat_interleave(rows_per_scale)

    # Exact raw-bit zero check matches +0.0 and -0.0 without FP round-trip.
    zero_mask = (scale_rows.contiguous().view(torch.int32) & 0x7FFFFFFF) == 0

    if not same_buffer:
        raw_dtype = torch.int32 if x.dtype == torch.float32 else torch.uint16
        out_2d.view(raw_dtype).copy_(x_2d.view(raw_dtype))

    active_mask = ~zero_mask
    if bool(active_mask.any().item()):
        if strength_mode == 0:
            strength_vec = torch.tensor(
                strength_scalars[:rank], dtype=torch.float32, device=x.device
            )
        elif strength_mode == 1:
            assert strength_tensor is not None
            strength_vec = strength_tensor.reshape(1).expand(rank)
        else:
            assert strength_tensor is not None
            strength_vec = strength_tensor

        x_active = x_2d[active_mask].to(torch.float32)
        proj = x_active @ basis.t()
        coeff = (
            scale_rows[active_mask].unsqueeze(-1) * strength_vec.unsqueeze(0)
        ) * proj
        y_active = (x_active - coeff @ basis).to(x.dtype)
        out_2d[active_mask] = y_active

    return out_tensor


# ---------------------------------------------------------------------------
# PreparationSession integration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class SubspaceSteeringQuery:
    hidden_dim: int
    rank: int
    dtype_code: str = "bf16"
    vec_aligned: bool = True
    use_pdl: bool = False

    def __post_init__(self) -> None:
        validate_steering_geometry(
            hidden_dim=self.hidden_dim,
            rank=self.rank,
            dtype_code=self.dtype_code,
            vec_aligned=self.vec_aligned,
            use_pdl=self.use_pdl,
        )


TUNING = make_fixed_contract(
    component_id=FUSED_SUBSPACE_STEERING_COMPILE_ID,
    query_type=SubspaceSteeringQuery,
    backend="cute",
)


@program_cache(scope="preparation")
def compile_subspace_steering_program(
    query_payload, ordinal: int
) -> CompiledSubspaceSteering:
    query = SubspaceSteeringQuery(**dict(query_payload))
    return compile_fused_subspace_steering(
        hidden_dim=query.hidden_dim,
        rank=query.rank,
        dtype=query.dtype_code,
        vec_aligned=query.vec_aligned,
        use_pdl=query.use_pdl,
        device=ordinal,
    )


@dataclass(frozen=True)
class SubspaceSteeringState:
    query: SubspaceSteeringQuery
    carrier: CompiledSubspaceSteering

    @property
    def __b12x_dependencies__(self):
        return (self.carrier,)

    def run(
        self,
        x: torch.Tensor,
        basis: torch.Tensor,
        scale: torch.Tensor,
        *,
        strength: float | Sequence[float] | torch.Tensor = 1.0,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        (
            out_tensor,
            num_rows,
            hidden_dim,
            rank,
            rows_per_scale,
            strength_mode,
            strength_tensor,
            strength_scalars,
        ) = _validate_inputs(
            x=x,
            basis=basis,
            scale=scale,
            strength=strength,
            out=out,
            require_cuda=True,
        )
        if (
            hidden_dim != self.query.hidden_dim
            or rank != self.query.rank
            or _DTYPE_TO_CODE[x.dtype] != self.query.dtype_code
        ):
            raise ValueError(
                "Input geometry or dtype does not match prepared SubspaceSteeringState"
            )
        if x.device.index != self.carrier.key.device_ordinal:
            raise ValueError(
                f"Input device cuda:{x.device.index} does not match prepared "
                f"SubspaceSteeringState device cuda:{self.carrier.key.device_ordinal}"
            )
        if self.query.vec_aligned and not _can_use_vec16(
            x, basis, out_tensor, hidden_dim
        ):
            raise ValueError(
                "Prepared vectorized SubspaceSteeringState requires 16-byte aligned pointers"
            )
        return _run_compiled_carrier(
            self.carrier,
            x=x,
            basis=basis,
            scale=scale,
            strength_mode=strength_mode,
            strength_tensor=strength_tensor,
            strength_scalars=strength_scalars,
            out=out_tensor,
            num_rows=num_rows,
            rows_per_scale=rows_per_scale,
        )


def plan(
    query: SubspaceSteeringQuery,
    *,
    device: torch.device | str | int,
    invocation=FrozenMapping(),
    override=None,
) -> Plan:
    """Create a preparation Plan for ``FusedSubspaceSteeringKernel``."""
    if not isinstance(query, SubspaceSteeringQuery):
        raise TypeError("subspace steering plan requires SubspaceSteeringQuery")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("subspace steering batch/sequence extents are runtime inputs")
    target = _resolve_cuda_device(device, require_available=False)
    if target is None:
        raise ValueError(
            f"subspace steering requires a valid CUDA device, got {device!r}"
        )

    def materialize(selection, detected):
        del selection
        ordinal = (
            target.index
            if target.index is not None
            else (None if detected is None else detected.ordinal)
        )
        carrier = compile_fused_subspace_steering(
            hidden_dim=query.hidden_dim,
            rank=query.rank,
            dtype=query.dtype_code,
            vec_aligned=query.vec_aligned,
            use_pdl=query.use_pdl,
            device=ordinal,
        )
        load_programs(carrier)
        return SubspaceSteeringState(query=query, carrier=carrier)

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.norm._fused_subspace_steering:compile_subspace_steering_program",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
        _device=target,
    )


__all__ = [
    "CompiledSubspaceSteering",
    "FUSED_SUBSPACE_STEERING_COMPILE_ID",
    "FUSED_SUBSPACE_STEERING_COMPILE_VERSION",
    "FusedSubspaceSteeringKernel",
    "FusedSubspaceSteeringKey",
    "MAX_HIDDEN_DIM",
    "SUPPORTED_DTYPES",
    "SUPPORTED_RANKS",
    "SubspaceSteeringQuery",
    "SubspaceSteeringState",
    "TUNING",
    "clear_caches",
    "compile_fused_subspace_steering",
    "compile_subspace_steering_program",
    "fused_subspace_steering",
    "fused_subspace_steering_reference",
    "is_supported",
    "plan",
    "validate_steering_geometry",
]
