# SPDX-License-Identifier: Apache-2.0
"""SM120 CuTe-DSL multi-LoRA SGMV/BGMV shrink and expand-add kernels with PDL."""

from __future__ import annotations

from typing import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_u32,
    st_global_f32,
    st_global_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from ._preparation import (
    _EXPAND_DECODE_MAX_T,
    _PDL_ENV_VAR,
    pdl_enabled,
    use_decode_expand,
    use_decode_shrink,
)

_SHRINK_DECODE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_SHRINK_SGMV_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_EXPAND_DECODE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_EXPAND_SGMV_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_SHRINK_DECODE_CACHE)
register_program_cache(_SHRINK_SGMV_CACHE)
register_program_cache(_EXPAND_DECODE_CACHE)
register_program_cache(_EXPAND_SGMV_CACHE)


def clear_kernel_caches() -> None:
    """Clear compiled CuTe-DSL kernel caches for multi-LoRA SGMV."""
    _SHRINK_DECODE_CACHE.clear()
    _SHRINK_SGMV_CACHE.clear()
    _EXPAND_DECODE_CACHE.clear()
    _EXPAND_SGMV_CACHE.clear()


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack two packed BF16 values from a Uint32 to exact Float32 via bit-shift."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [packed.ir_value(loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 r_lo, r_hi;\n"
        "shl.b32 r_lo, $2, 16;\n"
        "and.b32 r_hi, $2, 0xffff0000;\n"
        "mov.b32 $0, r_lo;\n"
        "mov.b32 $1, r_hi;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo_f32 = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    hi_f32 = llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    return Float32(lo_f32), Float32(hi_f32)


@dsl_user_op
def _ld_global_nc_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    """Load an Int32 from global memory through the read-only cache."""
    val = llvm.inline_asm(
        T.i32(),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.s32 $0, [$1];",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


class _LoraShrinkDecodeKernel:
    """Vectorized 128-bit decode GEMV for Stage 1 shrink: h[t, r] = dot(x[t], A[s, r]).

    1 CTA (128 threads = 4 warps) cooperates across K for a single (t, r) output.
    Produces 100% deterministic FP32 outputs with zero atomics and early-skips
    tokens with slot_id < 0, slot_id >= num_slots, or scale == 0.0.
    """

    def __init__(self, *, k_dim: int, rank: int, use_pdl: bool) -> None:
        self.k_dim = int(k_dim)
        self.rank = int(rank)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        a_base_ptr: Int64,
        a_slot_stride_bytes: Int64,
        h_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_tokens: Int32,
        num_slots: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            a_base_ptr,
            a_slot_stride_bytes,
            h_ptr,
            slot_ids_ptr,
            scales_ptr,
            num_slots,
        ).launch(
            # Stage 1 is the PDL producer (calls griddepcontrol_launch_dependents
            # for Stage 2); intentionally omit use_pdl=True here because Stage 1 has
            # no griddepcontrol_wait() and must not overlap with upstream kernels.
            grid=(num_tokens, self.rank, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        a_base_ptr: Int64,
        a_slot_stride_bytes: Int64,
        h_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_slots: Int32,
    ):
        t_idx, r_idx, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        t = Int32(t_idx)
        r = Int32(r_idx)
        thread = Int32(tid)
        lane = thread & Int32(31)
        warp = thread >> Int32(5)

        slot = _ld_global_nc_i32(slot_ids_ptr + t.to(Int64) * Int64(4))
        scale = ld_global_nc_f32(scales_ptr + t.to(Int64) * Int64(4))
        active = (slot >= Int32(0)) & (slot < num_slots) & (scale != Float32(0.0))

        allocator = cutlass.utils.SmemAllocator()
        partials = allocator.allocate_tensor(
            Float32, cute.make_layout((4,)), byte_alignment=16
        )

        if active:
            x_row_addr = x_ptr + t.to(Int64) * Int64(self.k_dim * 2)
            a_row_addr = (
                a_base_ptr
                + slot.to(Int64) * a_slot_stride_bytes
                + r.to(Int64) * Int64(self.k_dim * 2)
            )
            vec16_aligned = ((x_row_addr & Int64(15)) == Int64(0)) & (
                (a_row_addr & Int64(15)) == Int64(0)
            )
            acc = Float32(0.0)
            k_vecs = self.k_dim // 8
            if vec16_aligned:
                steps = (k_vecs + 127) // 128
                for step in cutlass.range(steps, unroll=1):
                    vec_idx = thread + Int32(step * 128)
                    if vec_idx < Int32(k_vecs):
                        byte_off = vec_idx.to(Int64) * Int64(16)
                        x0, x1, x2, x3 = ld_global_nc_v4_u32(x_row_addr + byte_off)
                        a0, a1, a2, a3 = ld_global_nc_v4_u32(a_row_addr + byte_off)
                        xf0, xf1 = _bf16x2_to_f32x2(x0)
                        af0, af1 = _bf16x2_to_f32x2(a0)
                        acc = acc + xf0 * af0 + xf1 * af1
                        xf2, xf3 = _bf16x2_to_f32x2(x1)
                        af2, af3 = _bf16x2_to_f32x2(a1)
                        acc = acc + xf2 * af2 + xf3 * af3
                        xf4, xf5 = _bf16x2_to_f32x2(x2)
                        af4, af5 = _bf16x2_to_f32x2(a2)
                        acc = acc + xf4 * af4 + xf5 * af5
                        xf6, xf7 = _bf16x2_to_f32x2(x3)
                        af6, af7 = _bf16x2_to_f32x2(a3)
                        acc = acc + xf6 * af6 + xf7 * af7
            else:
                pairs = self.k_dim // 2
                steps = (pairs + 127) // 128
                for step in cutlass.range(steps, unroll=1):
                    pair_idx = thread + Int32(step * 128)
                    if pair_idx < Int32(pairs):
                        byte_off = pair_idx.to(Int64) * Int64(4)
                        xp = ld_global_nc_u32(x_row_addr + byte_off)
                        ap = ld_global_nc_u32(a_row_addr + byte_off)
                        xf0, xf1 = _bf16x2_to_f32x2(xp)
                        af0, af1 = _bf16x2_to_f32x2(ap)
                        acc = acc + xf0 * af0 + xf1 * af1

            for stage in cutlass.range_constexpr(5):
                acc = acc + cute.arch.shuffle_sync_down(acc, offset=16 >> stage)
            if lane == Int32(0):
                partials[warp] = acc
            cute.arch.sync_threads()
            if thread == Int32(0):
                total = (
                    Float32(partials[0])
                    + Float32(partials[1])
                    + Float32(partials[2])
                    + Float32(partials[3])
                )
                h_off = (t.to(Int64) * Int64(self.rank) + r.to(Int64)) * Int64(4)
                st_global_f32(h_ptr + h_off, total)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class _LoraShrinkSgmvKernel:
    """Tensor-Core BF16 m16n8k16 masked-adapter SGMV for Stage 1 shrink (T > 64 and T * R > 8192).

    Tile: BM=16 tokens, BN=8 rank columns, BK=128 (4 warps split-K: 32 K per warp).
    Groups matching adapter slots inside each 16-token tile so homogeneous tiles
    execute a single Tensor-Core pass and inactive tiles exit with zero weight loads.
    """

    def __init__(self, *, k_dim: int, rank: int, use_pdl: bool) -> None:
        self.k_dim = int(k_dim)
        self.rank = int(rank)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        a_base_ptr: Int64,
        a_slot_stride_bytes: Int64,
        h_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_tokens: Int32,
        num_slots: Int32,
        stream: cuda.CUstream,
    ):
        grid_m = (num_tokens + Int32(15)) // Int32(16)
        grid_r = Int32(self.rank // 8)
        self.kernel(
            x_ptr,
            a_base_ptr,
            a_slot_stride_bytes,
            h_ptr,
            slot_ids_ptr,
            scales_ptr,
            num_tokens,
            num_slots,
        ).launch(
            # Stage 1 PDL producer: omit use_pdl=True on launch.
            grid=(grid_m, grid_r, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        a_base_ptr: Int64,
        a_slot_stride_bytes: Int64,
        h_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_tokens: Int32,
        num_slots: Int32,
    ):
        bm_idx, br_idx, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        t0 = Int32(bm_idx) * Int32(16)
        r0 = Int32(br_idx) * Int32(8)
        thread = Int32(tid)
        warp = thread >> Int32(5)
        lane = thread & Int32(31)
        group_id = lane >> Int32(2)
        tid_in_group = lane & Int32(3)

        allocator = cutlass.utils.SmemAllocator()
        # 16 tokens x 68 u32 (136 bf16, padded +8 bf16 to avoid bank conflicts)
        x_smem = allocator.allocate_tensor(
            Uint32, cute.make_layout((16, 68), stride=(68, 1)), byte_alignment=16
        )
        # 8 rank rows x 68 u32
        a_smem = allocator.allocate_tensor(
            Uint32, cute.make_layout((8, 68), stride=(68, 1)), byte_alignment=16
        )
        slot_smem = allocator.allocate_tensor(
            Int32, cute.make_layout((16,)), byte_alignment=16
        )
        active_smem = allocator.allocate_tensor(
            Int32, cute.make_layout((16,)), byte_alignment=16
        )
        red_smem = allocator.allocate_tensor(
            Float32,
            cute.make_layout((4, 16, 8), stride=(128, 8, 1)),
            byte_alignment=16,
        )

        if thread < Int32(16):
            tok = t0 + thread
            s_val = Int32(-1)
            is_act = Int32(0)
            if tok < num_tokens:
                s_val = _ld_global_nc_i32(slot_ids_ptr + tok.to(Int64) * Int64(4))
                sc_val = ld_global_nc_f32(scales_ptr + tok.to(Int64) * Int64(4))
                if (s_val >= Int32(0)) & (s_val < num_slots) & (sc_val != Float32(0.0)):
                    is_act = Int32(1)
            slot_smem[thread] = s_val
            active_smem[thread] = is_act
        cute.arch.sync_threads()

        rem_mask = Int32(0)
        for i in cutlass.range_constexpr(16):
            if active_smem[i] != Int32(0):
                rem_mask = rem_mask | Int32(1 << i)

        if rem_mask != Int32(0):
            x_vec16 = ((x_ptr & Int64(15)) == Int64(0)) & (
                (Int64(self.k_dim * 2) & Int64(15)) == Int64(0)
            )
            a_vec16 = (
                ((a_base_ptr & Int64(15)) == Int64(0))
                & ((a_slot_stride_bytes & Int64(15)) == Int64(0))
                & ((Int64(self.k_dim * 2) & Int64(15)) == Int64(0))
            )
            k_tiles = (self.k_dim + 127) // 128
            # 16 rows x 16 vec8 (128 bf16) = 256 vec8 -> 128 threads x 2 loads
            x_load_row_base = thread >> Int32(4)
            x_load_vec = thread & Int32(15)
            # 8 rows x 16 vec8 (128 bf16) = 128 vec8 -> 128 threads x 1 load
            a_load_row = thread >> Int32(4)
            a_load_vec = thread & Int32(15)

            while rem_mask != Int32(0):
                leader = Int32(0)
                for i in cutlass.range_constexpr(16):
                    if ((rem_mask >> Int32(i)) & Int32(1)) != Int32(0):
                        leader = Int32(i)
                cur_slot = slot_smem[leader]
                match_mask = Int32(0)
                for i in cutlass.range_constexpr(16):
                    if (((rem_mask >> Int32(i)) & Int32(1)) != Int32(0)) & (
                        slot_smem[i] == cur_slot
                    ):
                        match_mask = match_mask | Int32(1 << i)
                rem_mask = rem_mask ^ match_mask

                a_slot_ptr = a_base_ptr + cur_slot.to(Int64) * a_slot_stride_bytes
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)

                for kt in cutlass.range(k_tiles, unroll=1):
                    k_base = kt * Int32(128)
                    # Load x_smem[16, 64 u32]: 2 x 128-bit loads per thread
                    k_elem = k_base + x_load_vec * Int32(8)
                    for xpart in cutlass.range_constexpr(2):
                        x_row = x_load_row_base + Int32(xpart * 8)
                        tok = t0 + x_row
                        u0, u1, u2, u3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if (((match_mask >> x_row) & Int32(1)) != Int32(0)) & (
                            k_elem < Int32(self.k_dim)
                        ):
                            addr = (
                                x_ptr
                                + tok.to(Int64) * Int64(self.k_dim * 2)
                                + k_elem.to(Int64) * Int64(2)
                            )
                            if x_vec16:
                                u0, u1, u2, u3 = ld_global_nc_v4_u32(addr)
                            else:
                                u0 = ld_global_nc_u32(addr)
                                u1 = ld_global_nc_u32(addr + Int64(4))
                                u2 = ld_global_nc_u32(addr + Int64(8))
                                u3 = ld_global_nc_u32(addr + Int64(12))
                        x_smem[x_row, x_load_vec * Int32(4) + Int32(0)] = u0
                        x_smem[x_row, x_load_vec * Int32(4) + Int32(1)] = u1
                        x_smem[x_row, x_load_vec * Int32(4) + Int32(2)] = u2
                        x_smem[x_row, x_load_vec * Int32(4) + Int32(3)] = u3

                    # Load a_smem[8, 64 u32]: 1 x 128-bit load per thread across all 128 threads
                    ak_elem = k_base + a_load_vec * Int32(8)
                    au0, au1, au2, au3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if ak_elem < Int32(self.k_dim):
                        a_addr = (
                            a_slot_ptr
                            + (r0 + a_load_row).to(Int64) * Int64(self.k_dim * 2)
                            + ak_elem.to(Int64) * Int64(2)
                        )
                        if a_vec16:
                            au0, au1, au2, au3 = ld_global_nc_v4_u32(a_addr)
                        else:
                            au0 = ld_global_nc_u32(a_addr)
                            au1 = ld_global_nc_u32(a_addr + Int64(4))
                            au2 = ld_global_nc_u32(a_addr + Int64(8))
                            au3 = ld_global_nc_u32(a_addr + Int64(12))
                    a_smem[a_load_row, a_load_vec * Int32(4) + Int32(0)] = au0
                    a_smem[a_load_row, a_load_vec * Int32(4) + Int32(1)] = au1
                    a_smem[a_load_row, a_load_vec * Int32(4) + Int32(2)] = au2
                    a_smem[a_load_row, a_load_vec * Int32(4) + Int32(3)] = au3

                    cute.arch.sync_threads()

                    # Each warp owns 32 K elements = 16 u32 columns (2 x m16n8k16 MMAs)
                    for ksub in cutlass.range_constexpr(2):
                        ku = warp * Int32(16) + Int32(ksub * 8) + tid_in_group
                        ma0 = x_smem[group_id, ku]
                        ma1 = x_smem[group_id + Int32(8), ku]
                        ma2 = x_smem[group_id, ku + Int32(4)]
                        ma3 = x_smem[group_id + Int32(8), ku + Int32(4)]
                        mb0 = a_smem[group_id, ku]
                        mb1 = a_smem[group_id, ku + Int32(4)]
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            d0, d1, d2, d3, ma0, ma1, ma2, ma3, mb0, mb1
                        )
                    cute.arch.sync_threads()

                # Warp split-K reduction through red_smem[4, 16, 8]
                col0 = tid_in_group * Int32(2)
                red_smem[warp, group_id, col0] = d0
                red_smem[warp, group_id, col0 + Int32(1)] = d1
                red_smem[warp, group_id + Int32(8), col0] = d2
                red_smem[warp, group_id + Int32(8), col0 + Int32(1)] = d3
                cute.arch.sync_threads()

                # 128 threads == 16 * 8 outputs -> 1 thread per output element
                out_row = thread >> Int32(3)
                out_col = thread & Int32(7)
                if ((match_mask >> out_row) & Int32(1)) != Int32(0):
                    val = (
                        Float32(red_smem[0, out_row, out_col])
                        + Float32(red_smem[1, out_row, out_col])
                        + Float32(red_smem[2, out_row, out_col])
                        + Float32(red_smem[3, out_row, out_col])
                    )
                    h_off = (
                        (t0 + out_row).to(Int64) * Int64(self.rank)
                        + (r0 + out_col).to(Int64)
                    ) * Int64(4)
                    st_global_f32(h_ptr + h_off, val)
                cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class _LoraExpandDecodeKernel:
    """Vectorized decode kernel for Stage 2 expand-add (T <= 16), SM120 PDL consumer.

    Supports both B layouts:
      - ``b_layout == "nr"``: ``B[slot, n, r]`` (4 lanes cooperate per output col n)
      - ``b_layout == "rn"``: ``B_t[slot, r, n]`` (128 threads x 2 contiguous n cols)
    Prefetches slot_id, scale, and y before unconditional ``griddepcontrol_wait()``.
    """

    def __init__(self, *, n_dim: int, rank: int, b_layout: str, use_pdl: bool) -> None:
        self.n_dim = int(n_dim)
        self.rank = int(rank)
        self.b_layout = str(b_layout)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        h_ptr: Int64,
        b_base_ptr: Int64,
        b_slot_stride_bytes: Int64,
        y_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_tokens: Int32,
        num_slots: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.b_layout == "nr"):
            # 128 threads / 4 lanes per col = 32 output cols per CTA
            grid_n = (Int32(self.n_dim) + Int32(31)) // Int32(32)
        else:
            # 128 threads x 2 output cols per thread = 256 output cols per CTA
            grid_n = (Int32(self.n_dim) + Int32(255)) // Int32(256)
        self.kernel(
            h_ptr,
            b_base_ptr,
            b_slot_stride_bytes,
            y_ptr,
            slot_ids_ptr,
            scales_ptr,
            num_slots,
        ).launch(
            grid=(num_tokens, grid_n, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        h_ptr: Int64,
        b_base_ptr: Int64,
        b_slot_stride_bytes: Int64,
        y_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_slots: Int32,
    ):
        t_idx, n_block, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        t = Int32(t_idx)
        thread = Int32(tid)

        # Prefetch read-only metadata before PDL wait
        slot = _ld_global_nc_i32(slot_ids_ptr + t.to(Int64) * Int64(4))
        scale = ld_global_nc_f32(scales_ptr + t.to(Int64) * Int64(4))
        active = (slot >= Int32(0)) & (slot < num_slots) & (scale != Float32(0.0))

        allocator = cutlass.utils.SmemAllocator()
        h_smem = allocator.allocate_tensor(
            Float32, cute.make_layout((self.rank,)), byte_alignment=16
        )

        # Prefetch y before PDL wait (y is never mutated by Stage 1)
        if cutlass.const_expr(self.b_layout == "rn"):
            n0 = Int32(n_block) * Int32(256) + thread * Int32(2)
            y_packed = Uint32(0)
            y_in_bounds = active & (n0 < Int32(self.n_dim))
            if y_in_bounds:
                y_addr = y_ptr + (
                    t.to(Int64) * Int64(self.n_dim) + n0.to(Int64)
                ) * Int64(2)
                y_packed = ld_global_u32(y_addr)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            if active:
                if thread < Int32(self.rank):
                    h_off = (t.to(Int64) * Int64(self.rank) + thread.to(Int64)) * Int64(
                        4
                    )
                    h_smem[thread] = Float32(BFloat16(ld_global_f32(h_ptr + h_off)))
                cute.arch.sync_threads()
                if n0 < Int32(self.n_dim):
                    b_slot_addr = (
                        b_base_ptr
                        + slot.to(Int64) * b_slot_stride_bytes
                        + n0.to(Int64) * Int64(2)
                    )
                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    for r in cutlass.range(self.rank, unroll=4):
                        hv = Float32(h_smem[r])
                        bp = ld_global_nc_u32(
                            b_slot_addr + Int32(r).to(Int64) * Int64(self.n_dim * 2)
                        )
                        b0, b1 = _bf16x2_to_f32x2(bp)
                        acc0 = acc0 + hv * b0
                        acc1 = acc1 + hv * b1
                    y0, y1 = _bf16x2_to_f32x2(y_packed)
                    out_packed = pack_f32x2_to_bf16x2(
                        y0 + scale * acc0, y1 + scale * acc1
                    )
                    y_addr = y_ptr + (
                        t.to(Int64) * Int64(self.n_dim) + n0.to(Int64)
                    ) * Int64(2)
                    st_global_u32(y_addr, out_packed)
        else:
            # b_layout == "nr": B[slot, n, r] contiguous in r.
            # 4 lanes per n col -> 32 cols per CTA (16 pairs of cols for u32 y I/O).
            col_in_cta = thread >> Int32(2)
            r_lane = thread & Int32(3)
            n_col = Int32(n_block) * Int32(32) + col_in_cta
            y_pair_idx = thread >> Int32(3)
            y_pair_col = Int32(n_block) * Int32(32) + y_pair_idx * Int32(2)
            y_packed = Uint32(0)
            if (
                active
                & ((thread & Int32(7)) == Int32(0))
                & (y_pair_col < Int32(self.n_dim))
            ):
                y_addr = y_ptr + (
                    t.to(Int64) * Int64(self.n_dim) + y_pair_col.to(Int64)
                ) * Int64(2)
                y_packed = ld_global_u32(y_addr)

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            if active:
                if thread < Int32(self.rank):
                    h_off = (t.to(Int64) * Int64(self.rank) + thread.to(Int64)) * Int64(
                        4
                    )
                    h_smem[thread] = Float32(BFloat16(ld_global_f32(h_ptr + h_off)))
                cute.arch.sync_threads()

                acc = Float32(0.0)
                if n_col < Int32(self.n_dim):
                    b_row_addr = (
                        b_base_ptr
                        + slot.to(Int64) * b_slot_stride_bytes
                        + n_col.to(Int64) * Int64(self.rank * 2)
                    )
                    r_pairs = self.rank // 2
                    for step in cutlass.range_constexpr(r_pairs // 4):
                        p_idx = r_lane + Int32(step * 4)
                        bp = ld_global_nc_u32(b_row_addr + p_idx.to(Int64) * Int64(4))
                        b0, b1 = _bf16x2_to_f32x2(bp)
                        r0_i = p_idx * Int32(2)
                        acc = (
                            acc
                            + Float32(h_smem[r0_i]) * b0
                            + Float32(h_smem[r0_i + Int32(1)]) * b1
                        )
                # Reduce across the 4 lanes of each n_col
                acc = acc + cute.arch.shuffle_sync_down(acc, offset=2)
                acc = acc + cute.arch.shuffle_sync_down(acc, offset=1)
                # Gather odd column sum from lane + 4 into lane 0 of each 8-lane pair
                odd_acc = cute.arch.shuffle_sync_down(acc, offset=4)
                if ((thread & Int32(7)) == Int32(0)) & (y_pair_col < Int32(self.n_dim)):
                    y0, y1 = _bf16x2_to_f32x2(y_packed)
                    out_packed = pack_f32x2_to_bf16x2(
                        y0 + scale * acc, y1 + scale * odd_acc
                    )
                    y_addr = y_ptr + (
                        t.to(Int64) * Int64(self.n_dim) + y_pair_col.to(Int64)
                    ) * Int64(2)
                    st_global_u32(y_addr, out_packed)


class _LoraExpandSgmvKernel:
    """Tensor-Core BF16 m16n8k16 masked-adapter SGMV for Stage 2 expand-add (T > 16).

    Tile: BM=16 tokens, BN=64 output columns (4 warps = 128 threads, each warp
    computes two 16x8 tiles = 16x16 outputs). SM120 PDL consumer: prefetches
    slot_ids and scales before unconditional ``griddepcontrol_wait()``.
    """

    def __init__(self, *, n_dim: int, rank: int, b_layout: str, use_pdl: bool) -> None:
        self.n_dim = int(n_dim)
        self.rank = int(rank)
        self.b_layout = str(b_layout)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        h_ptr: Int64,
        b_base_ptr: Int64,
        b_slot_stride_bytes: Int64,
        y_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_tokens: Int32,
        num_slots: Int32,
        stream: cuda.CUstream,
    ):
        grid_m = (num_tokens + Int32(15)) // Int32(16)
        grid_n = (Int32(self.n_dim) + Int32(63)) // Int32(64)
        self.kernel(
            h_ptr,
            b_base_ptr,
            b_slot_stride_bytes,
            y_ptr,
            slot_ids_ptr,
            scales_ptr,
            num_tokens,
            num_slots,
        ).launch(
            grid=(grid_m, grid_n, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        h_ptr: Int64,
        b_base_ptr: Int64,
        b_slot_stride_bytes: Int64,
        y_ptr: Int64,
        slot_ids_ptr: Int64,
        scales_ptr: Int64,
        num_tokens: Int32,
        num_slots: Int32,
    ):
        bm_idx, bn_idx, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        t0 = Int32(bm_idx) * Int32(16)
        n0 = Int32(bn_idx) * Int32(64)
        thread = Int32(tid)
        warp = thread >> Int32(5)
        lane = thread & Int32(31)
        group_id = lane >> Int32(2)
        tid_in_group = lane & Int32(3)

        r_pad = ((self.rank + 15) // 16) * 16
        r_u32 = r_pad // 2
        r_u32_stride = r_u32 + 4

        allocator = cutlass.utils.SmemAllocator()
        # h_smem: 16 tokens x r_pad bf16 packed as Uint32
        h_smem = allocator.allocate_tensor(
            Uint32,
            cute.make_layout((16, r_u32_stride), stride=(r_u32_stride, 1)),
            byte_alignment=16,
        )
        # b_smem: 64 output cols x 16 bf16 (8 u32) per K-step, padded to 12 u32
        b_smem = allocator.allocate_tensor(
            Uint32,
            cute.make_layout((64, 12), stride=(12, 1)),
            byte_alignment=16,
        )
        slot_smem = allocator.allocate_tensor(
            Int32, cute.make_layout((16,)), byte_alignment=16
        )
        scale_smem = allocator.allocate_tensor(
            Float32, cute.make_layout((16,)), byte_alignment=16
        )
        active_smem = allocator.allocate_tensor(
            Int32, cute.make_layout((16,)), byte_alignment=16
        )

        # Prefetch read-only metadata before PDL wait
        if thread < Int32(16):
            tok = t0 + thread
            s_val = Int32(-1)
            sc_val = Float32(0.0)
            is_act = Int32(0)
            if tok < num_tokens:
                s_val = _ld_global_nc_i32(slot_ids_ptr + tok.to(Int64) * Int64(4))
                sc_val = ld_global_nc_f32(scales_ptr + tok.to(Int64) * Int64(4))
                if (s_val >= Int32(0)) & (s_val < num_slots) & (sc_val != Float32(0.0)):
                    is_act = Int32(1)
            slot_smem[thread] = s_val
            scale_smem[thread] = sc_val
            active_smem[thread] = is_act
        cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        rem_mask = Int32(0)
        for i in cutlass.range_constexpr(16):
            if active_smem[i] != Int32(0):
                rem_mask = rem_mask | Int32(1 << i)

        if rem_mask != Int32(0):
            # Load h[t0..t0+16, 0..rank] (FP32 -> packed BF16x2 in h_smem)
            total_pairs = 16 * r_u32
            load_steps = (total_pairs + 127) // 128
            for step in cutlass.range_constexpr(load_steps):
                idx = thread + Int32(step * 128)
                if idx < Int32(total_pairs):
                    row = idx // Int32(r_u32)
                    pcol = idx % Int32(r_u32)
                    r_elem = pcol * Int32(2)
                    packed = Uint32(0)
                    if (((rem_mask >> row) & Int32(1)) != Int32(0)) & (
                        r_elem < Int32(self.rank)
                    ):
                        h_base = h_ptr + (
                            (t0 + row).to(Int64) * Int64(self.rank) + r_elem.to(Int64)
                        ) * Int64(4)
                        hv0 = ld_global_f32(h_base)
                        hv1 = ld_global_f32(h_base + Int64(4))
                        packed = pack_f32x2_to_bf16x2(hv0, hv1)
                    h_smem[row, pcol] = packed
            cute.arch.sync_threads()

            r_steps = r_pad // 16
            while rem_mask != Int32(0):
                leader = Int32(0)
                for i in cutlass.range_constexpr(16):
                    if ((rem_mask >> Int32(i)) & Int32(1)) != Int32(0):
                        leader = Int32(i)
                cur_slot = slot_smem[leader]
                match_mask = Int32(0)
                for i in cutlass.range_constexpr(16):
                    if (((rem_mask >> Int32(i)) & Int32(1)) != Int32(0)) & (
                        slot_smem[i] == cur_slot
                    ):
                        match_mask = match_mask | Int32(1 << i)
                rem_mask = rem_mask ^ match_mask

                b_slot_ptr = b_base_ptr + cur_slot.to(Int64) * b_slot_stride_bytes
                # Warp owns 2 adjacent 16x8 output tiles: n_sub0 = warp*16, n_sub1 = warp*16 + 8
                d0_0, d1_0, d2_0, d3_0 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                d0_1, d1_1, d2_1, d3_1 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )

                for rs in cutlass.range_constexpr(r_steps):
                    r_base = rs * 16
                    # Load b_smem[64, 8 u32] = 512 u32 -> 128 threads x 4 u32
                    if cutlass.const_expr(self.b_layout == "nr"):
                        for bstep in cutlass.range_constexpr(4):
                            bidx = thread + Int32(bstep * 128)
                            bn_row = bidx >> Int32(3)
                            bp_col = bidx & Int32(7)
                            r_el = Int32(r_base) + bp_col * Int32(2)
                            n_el = n0 + bn_row
                            bu = Uint32(0)
                            if (n_el < Int32(self.n_dim)) & (r_el < Int32(self.rank)):
                                b_addr = b_slot_ptr + (
                                    n_el.to(Int64) * Int64(self.rank) + r_el.to(Int64)
                                ) * Int64(2)
                                bu = ld_global_nc_u32(b_addr)
                            b_smem[bn_row, bp_col] = bu
                    else:
                        # b_layout == "rn": B_t[slot, r, n] contiguous along n.
                        # 64 cols = 32 n-pairs x 8 r-pairs = 256 pairs -> 128 threads x 2
                        for bstep in cutlass.range_constexpr(2):
                            bidx = thread + Int32(bstep * 128)
                            n_pair = bidx & Int32(31)
                            r_pair = bidx >> Int32(5)
                            n_el = n0 + n_pair * Int32(2)
                            r_el = Int32(r_base) + r_pair * Int32(2)
                            u_r0 = Uint32(0)
                            u_r1 = Uint32(0)
                            if (n_el < Int32(self.n_dim)) & (r_el < Int32(self.rank)):
                                addr0 = b_slot_ptr + (
                                    r_el.to(Int64) * Int64(self.n_dim) + n_el.to(Int64)
                                ) * Int64(2)
                                u_r0 = ld_global_nc_u32(addr0)
                                u_r1 = ld_global_nc_u32(addr0 + Int64(self.n_dim * 2))
                            # Transpose 2x2 bf16 block:
                            # u_r0 = (r0_n0, r0_n1), u_r1 = (r1_n0, r1_n1)
                            # -> col n0: (r0_n0, r1_n0), col n1: (r0_n1, r1_n1)
                            col0_u = (u_r0 & Uint32(0xFFFF)) | (
                                (u_r1 & Uint32(0xFFFF)) << Uint32(16)
                            )
                            col1_u = (u_r0 >> Uint32(16)) | (u_r1 & Uint32(0xFFFF0000))
                            b_smem[n_pair * Int32(2), r_pair] = col0_u
                            b_smem[n_pair * Int32(2) + Int32(1), r_pair] = col1_u

                    cute.arch.sync_threads()

                    hu = Int32(rs * 8) + tid_in_group
                    ma0 = h_smem[group_id, hu]
                    ma1 = h_smem[group_id + Int32(8), hu]
                    ma2 = h_smem[group_id, hu + Int32(4)]
                    ma3 = h_smem[group_id + Int32(8), hu + Int32(4)]

                    wn0 = warp * Int32(16) + group_id
                    mb0_0 = b_smem[wn0, tid_in_group]
                    mb1_0 = b_smem[wn0, tid_in_group + Int32(4)]
                    d0_0, d1_0, d2_0, d3_0 = bf16_mma_m16n8k16_f32(
                        d0_0, d1_0, d2_0, d3_0, ma0, ma1, ma2, ma3, mb0_0, mb1_0
                    )

                    wn1 = wn0 + Int32(8)
                    mb0_1 = b_smem[wn1, tid_in_group]
                    mb1_1 = b_smem[wn1, tid_in_group + Int32(4)]
                    d0_1, d1_1, d2_1, d3_1 = bf16_mma_m16n8k16_f32(
                        d0_1, d1_1, d2_1, d3_1, ma0, ma1, ma2, ma3, mb0_1, mb1_1
                    )
                    cute.arch.sync_threads()

                # Epilogue: scale & add in-place to y ONLY for matched active rows
                n_col0 = n0 + warp * Int32(16) + tid_in_group * Int32(2)
                n_col1 = n_col0 + Int32(8)
                row0 = group_id
                row1 = group_id + Int32(8)

                if ((match_mask >> row0) & Int32(1)) != Int32(0):
                    sc0 = Float32(scale_smem[row0])
                    y_row0 = y_ptr + (t0 + row0).to(Int64) * Int64(self.n_dim * 2)
                    if n_col0 < Int32(self.n_dim):
                        addr = y_row0 + n_col0.to(Int64) * Int64(2)
                        y0, y1 = _bf16x2_to_f32x2(ld_global_u32(addr))
                        st_global_u32(
                            addr,
                            pack_f32x2_to_bf16x2(y0 + sc0 * d0_0, y1 + sc0 * d1_0),
                        )
                    if n_col1 < Int32(self.n_dim):
                        addr = y_row0 + n_col1.to(Int64) * Int64(2)
                        y0, y1 = _bf16x2_to_f32x2(ld_global_u32(addr))
                        st_global_u32(
                            addr,
                            pack_f32x2_to_bf16x2(y0 + sc0 * d0_1, y1 + sc0 * d1_1),
                        )

                if ((match_mask >> row1) & Int32(1)) != Int32(0):
                    sc1 = Float32(scale_smem[row1])
                    y_row1 = y_ptr + (t0 + row1).to(Int64) * Int64(self.n_dim * 2)
                    if n_col0 < Int32(self.n_dim):
                        addr = y_row1 + n_col0.to(Int64) * Int64(2)
                        y0, y1 = _bf16x2_to_f32x2(ld_global_u32(addr))
                        st_global_u32(
                            addr,
                            pack_f32x2_to_bf16x2(y0 + sc1 * d2_0, y1 + sc1 * d3_0),
                        )
                    if n_col1 < Int32(self.n_dim):
                        addr = y_row1 + n_col1.to(Int64) * Int64(2)
                        y0, y1 = _bf16x2_to_f32x2(ld_global_u32(addr))
                        st_global_u32(
                            addr,
                            pack_f32x2_to_bf16x2(y0 + sc1 * d2_1, y1 + sc1 * d3_1),
                        )


def compile_shrink_decode(
    *, k_dim: int, rank: int, device_index: int | None, use_pdl: bool
) -> Callable[..., None]:
    spec_key = (int(k_dim), int(rank), bool(use_pdl))
    cache_key = (device_index, *spec_key)
    cached = _SHRINK_DECODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    kernel = _LoraShrinkDecodeKernel(k_dim=k_dim, rank=rank, use_pdl=use_pdl)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    with torch.cuda.device(device_index):
        raw = b12x_compile(
            kernel,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.lora_sgmv.shrink_decode", 1, spec_key
            ),
        )

    def launch(
        x_ptr: int,
        a_base_ptr: int,
        a_slot_stride_bytes: int,
        h_ptr: int,
        slot_ids_ptr: int,
        scales_ptr: int,
        num_tokens: int,
        num_slots: int,
    ) -> None:
        raw(
            Int64(x_ptr),
            Int64(a_base_ptr),
            Int64(a_slot_stride_bytes),
            Int64(h_ptr),
            Int64(slot_ids_ptr),
            Int64(scales_ptr),
            Int32(num_tokens),
            Int32(num_slots),
            current_cuda_stream(),
        )

    attach_programs(launch, raw)
    _SHRINK_DECODE_CACHE[cache_key] = launch
    return launch


def compile_shrink_sgmv(
    *, k_dim: int, rank: int, device_index: int | None, use_pdl: bool
) -> Callable[..., None]:
    spec_key = (int(k_dim), int(rank), bool(use_pdl))
    cache_key = (device_index, *spec_key)
    cached = _SHRINK_SGMV_CACHE.get(cache_key)
    if cached is not None:
        return cached
    kernel = _LoraShrinkSgmvKernel(k_dim=k_dim, rank=rank, use_pdl=use_pdl)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    with torch.cuda.device(device_index):
        raw = b12x_compile(
            kernel,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.lora_sgmv.shrink_sgmv", 1, spec_key
            ),
        )

    def launch(
        x_ptr: int,
        a_base_ptr: int,
        a_slot_stride_bytes: int,
        h_ptr: int,
        slot_ids_ptr: int,
        scales_ptr: int,
        num_tokens: int,
        num_slots: int,
    ) -> None:
        raw(
            Int64(x_ptr),
            Int64(a_base_ptr),
            Int64(a_slot_stride_bytes),
            Int64(h_ptr),
            Int64(slot_ids_ptr),
            Int64(scales_ptr),
            Int32(num_tokens),
            Int32(num_slots),
            current_cuda_stream(),
        )

    attach_programs(launch, raw)
    _SHRINK_SGMV_CACHE[cache_key] = launch
    return launch


def compile_expand_decode(
    *,
    n_dim: int,
    rank: int,
    b_layout: str,
    device_index: int | None,
    use_pdl: bool,
) -> Callable[..., None]:
    spec_key = (int(n_dim), int(rank), str(b_layout), bool(use_pdl))
    cache_key = (device_index, *spec_key)
    cached = _EXPAND_DECODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    kernel = _LoraExpandDecodeKernel(
        n_dim=n_dim, rank=rank, b_layout=b_layout, use_pdl=use_pdl
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    with torch.cuda.device(device_index):
        raw = b12x_compile(
            kernel,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.lora_sgmv.expand_decode", 1, spec_key
            ),
        )

    def launch(
        h_ptr: int,
        b_base_ptr: int,
        b_slot_stride_bytes: int,
        y_ptr: int,
        slot_ids_ptr: int,
        scales_ptr: int,
        num_tokens: int,
        num_slots: int,
    ) -> None:
        raw(
            Int64(h_ptr),
            Int64(b_base_ptr),
            Int64(b_slot_stride_bytes),
            Int64(y_ptr),
            Int64(slot_ids_ptr),
            Int64(scales_ptr),
            Int32(num_tokens),
            Int32(num_slots),
            current_cuda_stream(),
        )

    attach_programs(launch, raw)
    _EXPAND_DECODE_CACHE[cache_key] = launch
    return launch


def compile_expand_sgmv(
    *,
    n_dim: int,
    rank: int,
    b_layout: str,
    device_index: int | None,
    use_pdl: bool,
) -> Callable[..., None]:
    spec_key = (int(n_dim), int(rank), str(b_layout), bool(use_pdl))
    cache_key = (device_index, *spec_key)
    cached = _EXPAND_SGMV_CACHE.get(cache_key)
    if cached is not None:
        return cached
    kernel = _LoraExpandSgmvKernel(
        n_dim=n_dim, rank=rank, b_layout=b_layout, use_pdl=use_pdl
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    with torch.cuda.device(device_index):
        raw = b12x_compile(
            kernel,
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int64(16),
            Int32(16),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.lora_sgmv.expand_sgmv", 1, spec_key
            ),
        )

    def launch(
        h_ptr: int,
        b_base_ptr: int,
        b_slot_stride_bytes: int,
        y_ptr: int,
        slot_ids_ptr: int,
        scales_ptr: int,
        num_tokens: int,
        num_slots: int,
    ) -> None:
        raw(
            Int64(h_ptr),
            Int64(b_base_ptr),
            Int64(b_slot_stride_bytes),
            Int64(y_ptr),
            Int64(slot_ids_ptr),
            Int64(scales_ptr),
            Int32(num_tokens),
            Int32(num_slots),
            current_cuda_stream(),
        )

    attach_programs(launch, raw)
    _EXPAND_SGMV_CACHE[cache_key] = launch
    return launch
