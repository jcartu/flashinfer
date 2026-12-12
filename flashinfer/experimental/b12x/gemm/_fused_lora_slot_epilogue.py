"""Single-launch SM12x dynamic LoRA adapter slot epilogue kernel.

Computes::

    out[m, n] = base_out[m, n] + scale_m * ((x[m, :] @ A[slot_m]^T) @ B[slot_m])[n]

with fixed-VA pre-allocated adapter slot pools ``lora_a: [S, R, K]`` and
``lora_b: [S, R, N]`` plus device-resident ``slot_indices`` and ``lora_scales``
so callers can hot-swap or disable LoRA adapters between CUDA graph replays
without graph recapture.

When ``slot_m < 0``, ``slot_m >= S``, or ``scale_m == 0.0``, the CTA takes a
fast bypass that never reads ``x``, ``lora_a``, or ``lora_b`` (preserving
``base_out`` bit-for-bit, with zero ``base_out``/``x``/``lora_a``/``lora_b``
global memory traffic when ``out is base_out``).
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_u16,
    ld_global_v4_u32,
    st_global_u16,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

SUPPORTED_RANKS: tuple[int, ...] = (4, 8, 16, 32, 64)
MAX_FEATURES: int = 65536
MAX_SLOTS: int = 1024

_THREADS = 256
_WARPS = _THREADS // 32
_PDL_ENV_VAR = "B12X_FUSED_LORA_SLOT_EPILOGUE_PDL"
_LOCK = RLock()
_PROGRAM_CACHE: dict[tuple[object, ...], _Carrier] = {}
_WARM_CACHE: dict[tuple[object, ...], _Carrier] = {}
register_program_cache(_PROGRAM_CACHE, mirrors=(_WARM_CACHE,), lock=_LOCK)
_DEVICE_RE = re.compile(r"cuda(?::(0|[1-9][0-9]{0,2}))?\Z")
_DTYPES = (torch.bfloat16, torch.float16)
_CUTE_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
}


@dsl_user_op
def _ld_global_i32(base_ptr: Int64, *, loc=None, ip=None) -> Int32:
    """Load a signed 32-bit integer from coherent global memory."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _ptr_to_int64(pointer: cute.Pointer) -> Int64:
    return get_ptr_as_int64(
        cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),))),
        Int64(0),
    )


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@cute.jit
def _unpack_bf16x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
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
def _unpack_fp16x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    f0, f1 = f16x2_to_f32x2(w0)
    f2, f3 = f16x2_to_f32x2(w1)
    f4, f5 = f16x2_to_f32x2(w2)
    f6, f7 = f16x2_to_f32x2(w3)
    return (f0, f1, f2, f3, f4, f5, f6, f7)


class _LoraSlotKernel:
    """CTA-per-row SM12x CuTe-DSL kernel for fused dynamic LoRA slot epilogue."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        dtype_name: str,
        use_pdl: bool,
        vec_k: int,
        vec_n: int,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.dtype_name = dtype_name
        self.use_pdl = use_pdl
        self.vec_k = vec_k
        self.vec_n = vec_n
        self.r_chunk = 4 if rank == 4 else 8
        self.num_r_chunks = rank // self.r_chunk
        self.num_k_vecs = in_features // 8 if vec_k == 8 else in_features
        self.num_n_vecs = out_features // 8 if vec_n == 8 else out_features
        self.k_iters = (self.num_k_vecs + _THREADS - 1) // _THREADS
        self.n_iters = (self.num_n_vecs + _THREADS - 1) // _THREADS

    @cute.jit
    def _unpack_vec8(self, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            return _unpack_bf16x8(w0, w1, w2, w3)
        return _unpack_fp16x8(w0, w1, w2, w3)

    @cute.jit
    def _store_vec8_f32(
        self,
        addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        v4: Float32,
        v5: Float32,
        v6: Float32,
        v7: Float32,
    ):
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            st_global_v4_u32(
                addr,
                pack_f32x2_to_bf16x2(v0, v1),
                pack_f32x2_to_bf16x2(v2, v3),
                pack_f32x2_to_bf16x2(v4, v5),
                pack_f32x2_to_bf16x2(v6, v7),
            )
        else:
            st_global_v4_u32(
                addr,
                pack_f32x2_to_f16x2(v0, v1),
                pack_f32x2_to_f16x2(v2, v3),
                pack_f32x2_to_f16x2(v4, v5),
                pack_f32x2_to_f16x2(v6, v7),
            )

    @cute.jit
    def _load_scalar_f32(self, addr: Int64) -> Float32:
        bits = ld_global_u16(addr)
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            return u32_as_f32(Uint32(bits) << Uint32(16))
        f0, _ = f16x2_to_f32x2(Uint32(bits))
        return f0

    @cute.jit
    def _store_scalar_f32(self, addr: Int64, value: Float32):
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            packed = pack_f32x2_to_bf16x2(value, Float32(0.0))
        else:
            packed = pack_f32x2_to_f16x2(value, Float32(0.0))
        st_global_u16(addr, packed)

    @cute.jit
    def __call__(
        self,
        base_out_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        lora_a_ptr: cute.Pointer,
        lora_b_ptr: cute.Pointer,
        slot_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        num_rows: Int32,
        num_slots: Int32,
        slot_stride: Int32,
        scale_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            base_out_ptr,
            x_ptr,
            lora_a_ptr,
            lora_b_ptr,
            slot_ptr,
            scale_ptr,
            out_ptr,
            num_slots,
            slot_stride,
            scale_stride,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        base_out_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        lora_a_ptr: cute.Pointer,
        lora_b_ptr: cute.Pointer,
        slot_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        num_slots: Int32,
        slot_stride: Int32,
        scale_stride: Int32,
    ):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        allocator = cutlass.memory.SmemAllocator()
        smem_reduce = allocator.allocate_tensor(
            Float32,
            cute.make_layout((_WARPS, self.r_chunk)),
            byte_alignment=16,
        )
        smem_h = allocator.allocate_tensor(
            Float32,
            cute.make_layout((self.rank,)),
            byte_alignment=16,
        )

        # Wait strictly before reading any producer-written inputs or control tensors.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        base_out_addr = _ptr_to_int64(base_out_ptr)
        out_addr = _ptr_to_int64(out_ptr)
        slot_addr = _ptr_to_int64(slot_ptr)
        scale_addr = _ptr_to_int64(scale_ptr)

        slot_idx = _ld_global_i32(
            slot_addr + Int64(row) * Int64(slot_stride) * Int64(4)
        )
        scale_val = ld_global_f32(
            scale_addr + Int64(row) * Int64(scale_stride) * Int64(4)
        )

        row_n_bytes = Int64(self.out_features) * Int64(2)
        base_row_addr = base_out_addr + Int64(row) * row_n_bytes
        out_row_addr = out_addr + Int64(row) * row_n_bytes

        disabled = (
            (slot_idx < Int32(0))
            | (slot_idx >= num_slots)
            | (scale_val == Float32(0.0))
        )

        if disabled:
            # Fast bypass: zero global memory traffic when in-place; raw bit copy
            # without touching x/lora_a/lora_b when out-of-place.
            if base_out_addr != out_addr:
                if cutlass.const_expr(self.vec_n == 8):
                    for n_iter in cutlass.range(self.n_iters, unroll=1):
                        n_vec = tid + Int32(n_iter * _THREADS)
                        if n_vec < Int32(self.num_n_vecs):
                            voff = Int64(n_vec) * Int64(16)
                            w0, w1, w2, w3 = ld_global_v4_u32(base_row_addr + voff)
                            st_global_v4_u32(out_row_addr + voff, w0, w1, w2, w3)
                else:
                    for n_iter in cutlass.range(self.n_iters, unroll=1):
                        col = tid + Int32(n_iter * _THREADS)
                        if col < Int32(self.out_features):
                            boff = Int64(col) * Int64(2)
                            raw_u16 = ld_global_u16(base_row_addr + boff)
                            st_global_u16(out_row_addr + boff, Uint32(raw_u16))
        else:
            row_k_bytes = Int64(self.in_features) * Int64(2)
            x_row_addr = _ptr_to_int64(x_ptr) + Int64(row) * row_k_bytes
            a_slot_addr = (
                _ptr_to_int64(lora_a_ptr)
                + Int64(slot_idx) * Int64(self.rank) * row_k_bytes
            )
            b_slot_addr = (
                _ptr_to_int64(lora_b_ptr)
                + Int64(slot_idx) * Int64(self.rank) * row_n_bytes
            )

            # Phase 1: Shrink h[0..R] = scale * (x[row, :] @ A[slot, :, :]^T) into SMEM.
            acc = cute.make_rmem_tensor((self.r_chunk,), Float32)
            for chunk_idx in cutlass.range(self.num_r_chunks, unroll=1):
                r_base = Int32(chunk_idx) * Int32(self.r_chunk)
                for rl in cutlass.range_constexpr(self.r_chunk):
                    acc[rl] = Float32(0.0)

                if cutlass.const_expr(self.vec_k == 8):
                    for k_iter in cutlass.range(self.k_iters, unroll=1):
                        k_vec = tid + Int32(k_iter * _THREADS)
                        if k_vec < Int32(self.num_k_vecs):
                            k_byte = Int64(k_vec) * Int64(16)
                            xw0, xw1, xw2, xw3 = ld_global_v4_u32(x_row_addr + k_byte)
                            x0, x1, x2, x3, x4, x5, x6, x7 = self._unpack_vec8(
                                xw0, xw1, xw2, xw3
                            )
                            for rl in cutlass.range_constexpr(self.r_chunk):
                                a_addr = (
                                    a_slot_addr
                                    + Int64(r_base + Int32(rl)) * row_k_bytes
                                    + k_byte
                                )
                                aw0, aw1, aw2, aw3 = ld_global_v4_u32(a_addr)
                                a0, a1, a2, a3, a4, a5, a6, a7 = self._unpack_vec8(
                                    aw0, aw1, aw2, aw3
                                )
                                dot = (
                                    x0 * a0
                                    + x1 * a1
                                    + x2 * a2
                                    + x3 * a3
                                    + x4 * a4
                                    + x5 * a5
                                    + x6 * a6
                                    + x7 * a7
                                )
                                acc[rl] = acc[rl] + dot
                else:
                    for k_iter in cutlass.range(self.k_iters, unroll=1):
                        col = tid + Int32(k_iter * _THREADS)
                        if col < Int32(self.in_features):
                            k_byte = Int64(col) * Int64(2)
                            xv = self._load_scalar_f32(x_row_addr + k_byte)
                            for rl in cutlass.range_constexpr(self.r_chunk):
                                a_addr = (
                                    a_slot_addr
                                    + Int64(r_base + Int32(rl)) * row_k_bytes
                                    + k_byte
                                )
                                av = self._load_scalar_f32(a_addr)
                                acc[rl] = acc[rl] + xv * av

                for rl in cutlass.range_constexpr(self.r_chunk):
                    wsum = warp_reduce(acc[rl], _add)
                    if lane == Int32(0):
                        smem_reduce[warp, rl] = wsum
                cute.arch.sync_threads()

                if warp == Int32(0):
                    for rl in cutlass.range_constexpr(self.r_chunk):
                        val = Float32(0.0)
                        if lane < Int32(_WARPS):
                            val = smem_reduce[lane, rl]
                        total = warp_reduce(val, _add)
                        if lane == Int32(0):
                            smem_h[r_base + Int32(rl)] = total * scale_val
                cute.arch.sync_threads()

            # Phase 2: Expand + residual add out[row, :] = base_out[row, :] + h @ B[slot].
            if cutlass.const_expr(self.vec_n == 8):
                for n_iter in cutlass.range(self.n_iters, unroll=1):
                    n_vec = tid + Int32(n_iter * _THREADS)
                    if n_vec < Int32(self.num_n_vecs):
                        n_byte = Int64(n_vec) * Int64(16)
                        bw0, bw1, bw2, bw3 = ld_global_v4_u32(base_row_addr + n_byte)
                        y0, y1, y2, y3, y4, y5, y6, y7 = self._unpack_vec8(
                            bw0, bw1, bw2, bw3
                        )
                        b_col_addr = b_slot_addr + n_byte
                        for r in cutlass.range(self.rank, unroll=1):
                            hr = smem_h[r]
                            w0, w1, w2, w3 = ld_global_v4_u32(
                                b_col_addr + Int64(r) * row_n_bytes
                            )
                            b0, b1, b2, b3, b4, b5, b6, b7 = self._unpack_vec8(
                                w0, w1, w2, w3
                            )
                            y0 = y0 + hr * b0
                            y1 = y1 + hr * b1
                            y2 = y2 + hr * b2
                            y3 = y3 + hr * b3
                            y4 = y4 + hr * b4
                            y5 = y5 + hr * b5
                            y6 = y6 + hr * b6
                            y7 = y7 + hr * b7
                        self._store_vec8_f32(
                            out_row_addr + n_byte, y0, y1, y2, y3, y4, y5, y6, y7
                        )
            else:
                for n_iter in cutlass.range(self.n_iters, unroll=1):
                    col = tid + Int32(n_iter * _THREADS)
                    if col < Int32(self.out_features):
                        n_byte = Int64(col) * Int64(2)
                        yv = self._load_scalar_f32(base_row_addr + n_byte)
                        b_col_addr = b_slot_addr + n_byte
                        for r in cutlass.range(self.rank, unroll=1):
                            hr = smem_h[r]
                            bv = self._load_scalar_f32(
                                b_col_addr + Int64(r) * row_n_bytes
                            )
                            yv = yv + hr * bv
                        self._store_scalar_f32(out_row_addr + n_byte, yv)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class _Carrier:
    raw: object


def _validate_device(device) -> torch.device | None:
    if device is None:
        return None
    if type(device) is int:
        if not 0 <= device < 128:
            raise ValueError("CUDA device ordinal must be in [0, 128)")
        return torch.device("cuda", device)
    if isinstance(device, str):
        match = _DEVICE_RE.fullmatch(device)
        if match is None:
            raise ValueError("device must be cuda or cuda:N with a canonical ordinal")
        if match.group(1) is not None and int(match.group(1)) >= 128:
            raise ValueError("CUDA device ordinal must be in [0, 128)")
        device = torch.device(device)
    if not isinstance(device, torch.device) or device.type != "cuda":
        raise ValueError("device must be a CUDA device")
    if device.index is not None and not 0 <= device.index < 128:
        raise ValueError("CUDA device ordinal must be in [0, 128)")
    return device


def is_supported(device=None) -> bool:
    """Return support through the standard SM12x gate, rejecting malformed devices."""
    try:
        validated = _validate_device(device)
        return default_is_supported(validated)
    except (TypeError, ValueError, RuntimeError):
        return False


def _same_exact_buffer(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.data_ptr() == right.data_ptr()
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
    )


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.nbytes == 0 or right.nbytes == 0:
        return False
    a, b = left.data_ptr(), right.data_ptr()
    return a < b + right.nbytes and b < a + left.nbytes


def _reject_aliases(
    inputs: tuple[tuple[str, torch.Tensor], ...],
    out_tensor: torch.Tensor,
) -> None:
    """Reject illegal output-vs-input storage overlaps.

    Read-only input-to-input aliasing is allowed. Exact-buffer in-place
    ``out == base_out`` (same dtype, shape, stride, and data_ptr) is permitted
    only when ``out`` does not overlap any other input tensor.
    """
    for in_name, in_tensor in inputs:
        if not _tensors_overlap(out_tensor, in_tensor):
            continue
        if in_name == "base_out" and _same_exact_buffer(out_tensor, in_tensor):
            continue
        raise ValueError(f"{in_name} and out must not overlap")


def _compile_spec(key: tuple[object, ...]) -> KernelCompileSpec:
    # Strip process-local CUDA ordinal (key[0]) so disk-cache specs stay rank-invariant.
    return KernelCompileSpec.from_key("gemm.fused_lora_slot_epilogue", 1, key[1:])


class FusedLoraSlotEpilogueKernel:
    """Fused dynamic LoRA adapter slot epilogue with zero-recapture CUDA graph swapping."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        dtype: torch.dtype,
        *,
        use_pdl: bool | None = None,
        device=None,
    ) -> None:
        if type(in_features) is not int or not 1 <= in_features <= MAX_FEATURES:
            raise ValueError(
                f"in_features must be an int in [1, {MAX_FEATURES}], excluding bool"
            )
        if type(out_features) is not int or not 1 <= out_features <= MAX_FEATURES:
            raise ValueError(
                f"out_features must be an int in [1, {MAX_FEATURES}], excluding bool"
            )
        if type(rank) is not int or rank not in SUPPORTED_RANKS:
            raise ValueError(
                f"rank must be an int in {SUPPORTED_RANKS}, excluding bool"
            )
        if dtype not in _DTYPES:
            raise TypeError("dtype must be torch.bfloat16 or torch.float16")
        if use_pdl is not None and type(use_pdl) is not bool:
            raise TypeError("use_pdl must be bool or None")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.dtype = dtype
        self.use_pdl = use_pdl
        self.device = _validate_device(device)

    def _resolve_use_pdl(self, ordinal: int) -> bool:
        if self.use_pdl is not None:
            return self.use_pdl
        return sm120_consumer_pdl_enabled(
            ordinal,
            env_var=_PDL_ENV_VAR,
            default=False,
        )

    def _select_vec_width(
        self, feature_dim: int, tensors: tuple[torch.Tensor, ...]
    ) -> int:
        if feature_dim % 8 != 0:
            return 1
        if all(tensor.data_ptr() % 16 == 0 for tensor in tensors):
            return 8
        return 1

    def _compile_device(self, key: tuple[object, ...]):
        (
            ordinal,
            in_features,
            out_features,
            rank,
            dtype_name,
            use_pdl,
            vec_k,
            vec_n,
        ) = key
        # Enforce SM12x support unless running inside CPU-side compile planning.
        if not planning() and not is_supported(ordinal):
            raise RuntimeError(
                f"FusedLoraSlotEpilogueKernel requires an SM12x (SM120/SM121) CUDA device (got cuda:{ordinal})"
            )
        entry = _LoraSlotKernel(
            in_features,
            out_features,
            rank,
            dtype_name,
            use_pdl,
            vec_k,
            vec_n,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
        cute_dtype = _CUTE_DTYPES[getattr(torch, dtype_name)]
        align_k = 16 if vec_k == 8 else 2
        align_n = 16 if vec_n == 8 else 2
        base_out_p = make_ptr(
            cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_n
        )
        x_p = make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_k)
        a_p = make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_k)
        b_p = make_ptr(cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_n)
        slot_p = make_ptr(Int32, 16, cutlass.AddressSpace.gmem, assumed_align=4)
        scale_p = make_ptr(Float32, 16, cutlass.AddressSpace.gmem, assumed_align=4)
        out_p = make_ptr(
            cute_dtype, 16, cutlass.AddressSpace.gmem, assumed_align=align_n
        )
        has_cuda = torch.cuda.is_available()
        device_ctx = torch.cuda.device(ordinal) if has_cuda else nullcontext()
        with device_ctx:
            stream = (
                current_cuda_stream() if has_cuda else cute.runtime.make_fake_stream()
            )
            return compile_cute(
                entry,
                base_out_p,
                x_p,
                a_p,
                b_p,
                slot_p,
                scale_p,
                out_p,
                Int32(1),
                Int32(1),
                Int32(0),
                Int32(0),
                stream,
                compile_spec=_compile_spec(key),
            )

    def _key(
        self,
        ordinal: int,
        *,
        vec_k: int,
        vec_n: int,
    ) -> tuple[object, ...]:
        return (
            ordinal,
            self.in_features,
            self.out_features,
            self.rank,
            str(self.dtype).removeprefix("torch."),
            self._resolve_use_pdl(ordinal),
            vec_k,
            vec_n,
        )

    @staticmethod
    def _observe(carrier: _Carrier) -> None:
        for program in carrier.__b12x_programs__:
            record_program(program, carrier.raw)
        retain_program_carriers(carrier)

    def _resolve_program(self, key: tuple[object, ...]) -> _Carrier:
        if planning() or compile_only_launches_enabled():
            raw = self._compile_device(key)
            carrier = attach_programs(_Carrier(raw), raw)
            retain_program_carriers(carrier)
            return carrier
        with _LOCK:
            carrier = _PROGRAM_CACHE.get(key)
        if carrier is not None:
            self._observe(carrier)
            return carrier
        raw = self._compile_device(key)
        compiled = attach_programs(_Carrier(raw), raw)
        with _LOCK:
            carrier = _PROGRAM_CACHE.setdefault(key, compiled)
        self._observe(carrier)
        return carrier

    def __call__(
        self,
        base_out: torch.Tensor,
        x: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        slot_indices: torch.Tensor,
        lora_scales: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if base_out.ndim != 2 or base_out.shape[1] != self.out_features:
            raise ValueError(
                f"base_out must have shape [M, {self.out_features}], got {tuple(base_out.shape)}"
            )
        rows = base_out.shape[0]
        if (
            not 0 <= rows < 2**31
            or rows * self.out_features * 2 >= 2**63
            or rows * self.in_features * 2 >= 2**63
        ):
            raise ValueError("input shape exceeds signed launch or Int64 offset limits")
        if (
            base_out.dtype != self.dtype
            or not base_out.is_cuda
            or not base_out.is_contiguous()
        ):
            raise ValueError(
                "base_out must be a contiguous CUDA tensor of the configured dtype"
            )
        if self.device is not None and self.device.index is not None:
            if base_out.device.index != self.device.index:
                raise ValueError("base_out is on a different CUDA device")

        if x.ndim != 2 or x.shape != (rows, self.in_features):
            raise ValueError(
                f"x must have shape [{rows}, {self.in_features}], got {tuple(x.shape)}"
            )
        if lora_a.ndim != 3 or lora_a.shape[1:] != (self.rank, self.in_features):
            raise ValueError(
                f"lora_a must have shape [S, {self.rank}, {self.in_features}], got {tuple(lora_a.shape)}"
            )
        num_slots = lora_a.shape[0]
        if not 1 <= num_slots <= MAX_SLOTS:
            raise ValueError(f"num_slots must be in [1, {MAX_SLOTS}], got {num_slots}")
        if lora_b.ndim != 3 or lora_b.shape != (
            num_slots,
            self.rank,
            self.out_features,
        ):
            raise ValueError(
                f"lora_b must have shape [{num_slots}, {self.rank}, {self.out_features}], got {tuple(lora_b.shape)}"
            )
        if (
            num_slots * self.rank * self.in_features * 2 >= 2**63
            or num_slots * self.rank * self.out_features * 2 >= 2**63
        ):
            raise ValueError("adapter pool exceeds signed Int64 byte offset limit")

        for name, tensor in (("x", x), ("lora_a", lora_a), ("lora_b", lora_b)):
            if (
                tensor.dtype != self.dtype
                or not tensor.is_cuda
                or not tensor.is_contiguous()
                or tensor.device != base_out.device
            ):
                raise ValueError(
                    f"{name} must be a contiguous same-device native-dtype CUDA tensor"
                )

        if (
            slot_indices.ndim != 1
            or slot_indices.dtype != torch.int32
            or not slot_indices.is_cuda
            or not slot_indices.is_contiguous()
            or slot_indices.device != base_out.device
        ):
            raise ValueError(
                "slot_indices must be a contiguous rank-1 int32 CUDA tensor on the same device"
            )
        if (
            lora_scales.ndim != 1
            or lora_scales.dtype != torch.float32
            or not lora_scales.is_cuda
            or not lora_scales.is_contiguous()
            or lora_scales.device != base_out.device
        ):
            raise ValueError(
                "lora_scales must be a contiguous rank-1 float32 CUDA tensor on the same device"
            )

        if rows == 0:
            if slot_indices.shape[0] not in (0, 1):
                raise ValueError(
                    "slot_indices must have length 0 or 1 when base_out has 0 rows"
                )
            if lora_scales.shape[0] not in (0, 1):
                raise ValueError(
                    "lora_scales must have length 0 or 1 when base_out has 0 rows"
                )
        else:
            if slot_indices.shape[0] not in (1, rows):
                raise ValueError(
                    f"slot_indices must have length 1 or {rows}, got {slot_indices.shape[0]}"
                )
            if lora_scales.shape[0] not in (1, rows):
                raise ValueError(
                    f"lora_scales must have length 1 or {rows}, got {lora_scales.shape[0]}"
                )

        if out is None:
            out = torch.empty_like(base_out)
        elif (
            out.shape != base_out.shape
            or out.dtype != self.dtype
            or not out.is_cuda
            or not out.is_contiguous()
            or out.device != base_out.device
        ):
            raise ValueError(
                "out must match base_out shape, dtype, contiguity, and device"
            )

        _reject_aliases(
            (
                ("base_out", base_out),
                ("x", x),
                ("lora_a", lora_a),
                ("lora_b", lora_b),
                ("slot_indices", slot_indices),
                ("lora_scales", lora_scales),
            ),
            out,
        )

        # Return empty outputs strictly before compilation or SM12x gating.
        if rows == 0:
            return out

        vec_k = self._select_vec_width(self.in_features, (x, lora_a))
        vec_n = self._select_vec_width(self.out_features, (base_out, lora_b, out))
        ordinal = 0 if base_out.device.index is None else int(base_out.device.index)
        key = self._key(ordinal, vec_k=vec_k, vec_n=vec_n)

        if planning() or compile_only_launches_enabled():
            self._resolve_program(key)
            return out

        slot_stride = 0 if slot_indices.shape[0] == 1 else 1
        scale_stride = 0 if lora_scales.shape[0] == 1 else 1

        with torch.cuda.device(base_out.device):
            capturing = torch.cuda.is_current_stream_capturing()
            with _LOCK:
                carrier = _WARM_CACHE.get(key)
            if carrier is not None:
                self._observe(carrier)
            elif capturing:
                raise RuntimeError(
                    "compile and warm FusedLoraSlotEpilogueKernel before CUDA graph capture"
                )
            else:
                carrier = self._resolve_program(key)
                load_programs(carrier)

            cute_dtype = _CUTE_DTYPES[self.dtype]
            align_k = 16 if vec_k == 8 else 2
            align_n = 16 if vec_n == 8 else 2
            run_compiled(
                carrier.raw,
                (
                    make_ptr(
                        cute_dtype,
                        base_out.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=align_n,
                    ),
                    make_ptr(
                        cute_dtype,
                        x.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=align_k,
                    ),
                    make_ptr(
                        cute_dtype,
                        lora_a.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=align_k,
                    ),
                    make_ptr(
                        cute_dtype,
                        lora_b.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=align_n,
                    ),
                    make_ptr(
                        Int32,
                        slot_indices.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        Float32,
                        lora_scales.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    make_ptr(
                        cute_dtype,
                        out.data_ptr(),
                        cutlass.AddressSpace.gmem,
                        assumed_align=align_n,
                    ),
                    Int32(rows),
                    Int32(num_slots),
                    Int32(slot_stride),
                    Int32(scale_stride),
                    current_cuda_stream(),
                ),
            )
        if not capturing:
            with _LOCK:
                if _PROGRAM_CACHE.get(key) is carrier:
                    _WARM_CACHE[key] = carrier
        return out


def fused_lora_slot_epilogue(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_indices: torch.Tensor,
    lora_scales: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """Apply a dynamic LoRA adapter slot epilogue in a single SM12x kernel launch."""
    if base_out.ndim != 2 or x.ndim != 2 or lora_a.ndim != 3:
        raise ValueError("expected base_out [M, N], x [M, K], and lora_a [S, R, K]")
    kernel = FusedLoraSlotEpilogueKernel(
        in_features=int(x.shape[1]),
        out_features=int(base_out.shape[1]),
        rank=int(lora_a.shape[1]),
        dtype=base_out.dtype,
        use_pdl=use_pdl,
    )
    return kernel(
        base_out,
        x,
        lora_a,
        lora_b,
        slot_indices,
        lora_scales,
        out=out,
    )


__all__ = [
    "FusedLoraSlotEpilogueKernel",
    "MAX_FEATURES",
    "MAX_SLOTS",
    "SUPPORTED_RANKS",
    "fused_lora_slot_epilogue",
    "is_supported",
]
