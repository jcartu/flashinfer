"""Tensor-core GEMV for up to 32 BF16 rows with optional single-launch split-K.

At decode row counts the projection streams the weight once, so its cost is
the weight read.  Each CTA owns 16 output features and its warps split K into
64-wide (or 32-wide for K % 64 == 32 or K == 128) chunks.  Weights are the
``m16n8k16`` MMA's 16-row A operand and each 8-row slice of the live rows its
8-column B operand, so one weight fragment serves up to 32 rows (four 8-row
tiles).  For skinny N, ``split_k > 1`` fans K across multiple CTAs per 16-row
N tile and reduces FP32 partials inside the same launch via coalesced 128-bit
L2-coherent vector loads/stores and an atomic arrival counter reset by the last
CTA before exit (CUDA-graph safe).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cs_v4_u32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import current_cuda_stream, zero_u32_async
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    dsmem_partials_smem_bytes,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr


@dsl_user_op
def _ld_global_cs_v4_u32_unordered(addr: Int64, *, loc=None, ip=None):
    """Streaming (.cs / evict-first) 128-bit global load with ``has_side_effects=False``.

    Used on non-PDL launches so LLVM retains load/MMA scheduling freedom; PDL
    launches use canonical ``ld_global_cs_v4_u32`` (``has_side_effects=True``)
    to prevent hoisting global reads ahead of ``griddepcontrol_wait()``.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


TC_DEFAULT_MAX_ROWS = 64
TC_MAX_ROWS = TC_DEFAULT_MAX_ROWS
_TC_HARD_MAX_ROWS = 64
TC_MAX_WARPS = 8
TC_K_MULTIPLE = 32
TC_SMALL_K = 16
TC_SMALL_K_MAX_ROWS = 256
TC_SMALL_K_N_MULTIPLE = 64
TC_SPLIT_K_VALUES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 28, 40, 56, 80)
_LANES = 32


def bf16_tc_gemv_persistent_flags_enabled() -> bool:
    """Return True when BF16 TC split-K uses a per-call self-resetting zero flags buffer.

    The kernel self-resets ``flags[n_tile] = 0`` via ``st.global.release.gpu.u32``
    before exit, so reusing a dedicated per-call pre-zeroed 128 B buffer
    eliminates per-launch ``zero_u32_async`` (``cudaMemsetAsync``) graph nodes
    without aliasing across concurrent calls sharing a ``Plan(shared=True)``.
    """
    return True


def bf16_tc_gemv_max_rows() -> int:
    """Return active row limit for BF16 TensorCoreGemvKernel."""
    return TC_MAX_ROWS


def tc_chunk_k(k: int) -> int:
    """Return K-elements per warp chunk (64 when K >= 256 and K % 64 == 0, else 32)."""
    return 64 if (int(k) >= 256 and int(k) % 64 == 0) else 32


def tc_splitk_partials_bytes(max_rows: int, n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    n_blocks = (int(n) + 15) // 16
    m_tiles = (int(max_rows) + 7) // 8
    return align_up(n_blocks * int(split_k) * m_tiles * 128 * 4, SCRATCH_ALIGN_BYTES)


def tc_splitk_scratch_bytes(max_rows: int, n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    n_blocks = (int(n) + 15) // 16
    m_tiles = (int(max_rows) + 7) // 8
    return n_blocks * int(split_k) * m_tiles * 128 * 4


def tc_splitk_flags_bytes(n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    return ((int(n) + 15) // 16) * 4


def tc_splitk_workspace_bytes(max_rows: int, n: int, split_k: int) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return tc_splitk_partials_bytes(max_rows, n, split_k) + align_up(
        tc_splitk_flags_bytes(n, split_k), SCRATCH_ALIGN_BYTES
    )


@dsl_user_op
def _st_global_wb_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


class TensorCoreGemvKernel:
    """``out[m, n] = alpha * sum_k x[m, k] * w[n, k] (+ bias[n])`` for up to 64 live rows."""

    def __init__(
        self,
        n: int,
        k: int,
        max_rows: int = 8,
        split_k: int = 1,
        has_alpha: bool = False,
        use_pdl: bool = False,
        use_dsmem: bool = False,
        *,
        has_bias: bool = False,
    ):
        if k <= 0 or k % TC_K_MULTIPLE:
            raise ValueError(
                f"tensor-core GEMV requires K to be a positive multiple of {TC_K_MULTIPLE}"
            )
        if not 1 <= max_rows <= _TC_HARD_MAX_ROWS:
            raise ValueError(f"tensor-core GEMV supports 1..{_TC_HARD_MAX_ROWS} rows")
        self.chunk_k = tc_chunk_k(k)
        chunks = int(k) // self.chunk_k
        if split_k <= 0 or chunks % int(split_k):
            raise ValueError(f"split_k={split_k} must divide K/{self.chunk_k}={chunks}")
        self.n, self.k = int(n), int(k)
        self.has_alpha = bool(has_alpha)
        self.has_bias = bool(has_bias)
        self.max_m_tiles = (int(max_rows) + 7) // 8
        self.split_k = int(split_k)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        self.chunks_per_split = chunks // self.split_k
        self.warps = min(TC_MAX_WARPS, self.chunks_per_split)
        while self.chunks_per_split % self.warps:
            self.warps -= 1
        self.chunks_per_warp = self.chunks_per_split // self.warps

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            scratch,
            flags,
            rows,
            x_stride,
            weight_stride,
            output_stride,
            alpha,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + 15) // 16, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + 15) // 16, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
    ):
        result_dtype = output.element_type
        thread, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(thread) // _LANES
        lane = Int32(thread) % _LANES
        group = lane // 4
        quad = lane % 4
        first = Int32(n_tile) * 16
        row_a = cutlass.min(first + group, Int32(self.n - 1))
        row_b = cutlass.min(first + group + 8, Int32(self.n - 1))
        weight_base = get_ptr_as_int64(weight, Int64(0))
        x_base = get_ptr_as_int64(x, Int64(0))

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        for step in cutlass.range(
            self.chunks_per_warp,
            unroll_full=(self.max_m_tiles <= 4 or self.chunks_per_warp <= 2),
        ):
            chunk = split_chunk_base + warp * self.chunks_per_warp + step
            if cutlass.const_expr(self.chunk_k == 64):
                offset = Int64(chunk * 128 + quad * 32)
                pa = weight_base + Int64(row_a) * weight_stride * 2 + offset
                pb = weight_base + Int64(row_b) * weight_stride * 2 + offset
                if cutlass.const_expr(self.use_pdl):
                    wa0, wa1, wa2, wa3 = ld_global_cs_v4_u32(pa)
                    wa4, wa5, wa6, wa7 = ld_global_cs_v4_u32(pa + Int64(16))
                    wb0, wb1, wb2, wb3 = ld_global_cs_v4_u32(pb)
                    wb4, wb5, wb6, wb7 = ld_global_cs_v4_u32(pb + Int64(16))
                else:
                    wa0, wa1, wa2, wa3 = _ld_global_cs_v4_u32_unordered(pa)
                    wa4, wa5, wa6, wa7 = _ld_global_cs_v4_u32_unordered(pa + Int64(16))
                    wb0, wb1, wb2, wb3 = _ld_global_cs_v4_u32_unordered(pb)
                    wb4, wb5, wb6, wb7 = _ld_global_cs_v4_u32_unordered(pb + Int64(16))
                wa = (wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7)
                wb = (wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                    px = x_base + Int64(token) * x_stride * 2 + offset
                    if cutlass.const_expr(self.use_pdl):
                        x0, x1, x2, x3 = ld_global_v4_u32(px)
                        x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                    else:
                        x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                        x4, x5, x6, x7 = ld_global_nc_v4_u32(px + Int64(16))
                    xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                    a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    for s in cutlass.range_constexpr(4):
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa[2 * s],
                            wb[2 * s],
                            wa[2 * s + 1],
                            wb[2 * s + 1],
                            xs[2 * s],
                            xs[2 * s + 1],
                        )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3
            else:
                offset = Int64(chunk * 64 + quad * 16)
                pa = weight_base + Int64(row_a) * weight_stride * 2 + offset
                pb = weight_base + Int64(row_b) * weight_stride * 2 + offset
                if cutlass.const_expr(self.use_pdl):
                    wa0, wa1, wa2, wa3 = ld_global_cs_v4_u32(pa)
                    wb0, wb1, wb2, wb3 = ld_global_cs_v4_u32(pb)
                else:
                    wa0, wa1, wa2, wa3 = _ld_global_cs_v4_u32_unordered(pa)
                    wb0, wb1, wb2, wb3 = _ld_global_cs_v4_u32_unordered(pb)
                wa = (wa0, wa1, wa2, wa3)
                wb = (wb0, wb1, wb2, wb3)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                    px = x_base + Int64(token) * x_stride * 2 + offset
                    if cutlass.const_expr(self.use_pdl):
                        x0, x1, x2, x3 = ld_global_v4_u32(px)
                    else:
                        x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                    xs = (x0, x1, x2, x3)
                    a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    for s in cutlass.range_constexpr(2):
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa[2 * s],
                            wb[2 * s],
                            wa[2 * s + 1],
                            wb[2 * s + 1],
                            xs[2 * s],
                            xs[2 * s + 1],
                        )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        if cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                base = ((mt * self.warps + warp) * _LANES + lane) * 4
                for e in cutlass.range_constexpr(4):
                    partials[base + e] = acc[mt, e]
            cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    for e in cutlass.range_constexpr(4):
                        total = (
                            acc[mt, e]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w in cutlass.range_constexpr(self.warps):
                                total = (
                                    total
                                    + partials[
                                        ((mt * self.warps + w) * _LANES + lane) * 4 + e
                                    ]
                                )
                        feature = first + group + (8 if e >= 2 else 0)
                        row = Int32(mt * 8) + quad * 2 + (e % 2)
                        if feature < self.n and row < rows:
                            if cutlass.const_expr(self.has_alpha):
                                total = total * alpha
                            if cutlass.const_expr(self.has_bias):
                                total = total + Float32(bias[Int64(feature)])
                            output[Int64(row) * output_stride + Int64(feature)] = (
                                total.to(result_dtype)
                            )
        elif cutlass.const_expr(self.use_dsmem):
            # SM120 hardware DSMEM cluster reduction across cluster=(1, split_k, 1):
            # zero L2 scratch traffic, zero atomic contention, exact sp=0..split_k-1 FP32 order.
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    p_out = (mt * self.warps * _LANES + lane) * 4
                    partials[p_out + 0] = t0
                    partials[p_out + 1] = t1
                    partials[p_out + 2] = t2
                    partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        dsm_off = partials_addr + Int32(
                            (mt * self.warps * _LANES + lane) * 16
                        )
                        for sp in cutlass.range_constexpr(self.split_k):
                            v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        if cutlass.const_expr(self.has_alpha):
                            s0 = s0 * alpha
                            s1 = s1 * alpha
                            s2 = s2 * alpha
                            s3 = s3 * alpha
                        f_lo = first + group
                        f_hi = first + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.n:
                            if cutlass.const_expr(self.has_bias):
                                b_lo = Float32(bias[Int64(f_lo)])
                                s0 = s0 + b_lo
                                s1 = s1 + b_lo
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_lo)] = s0.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_lo)] = s1.to(
                                    result_dtype
                                )
                        if f_hi < self.n:
                            if cutlass.const_expr(self.has_bias):
                                b_hi = Float32(bias[Int64(f_hi)])
                                s2 = s2 + b_hi
                                s3 = s3 + b_hi
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_hi)] = s2.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_hi)] = s3.to(
                                    result_dtype
                                )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    vaddr = scratch_base + (
                        sbase + Int64((mt * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(thread) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        lane_off = Int64((mt * _LANES + lane) * 4)
                        for sp in cutlass.range_constexpr(self.split_k):
                            raddr = scratch_base + (
                                tbase + Int64(sp) * tile_elems + lane_off
                            ) * Int64(4)
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        if cutlass.const_expr(self.has_alpha):
                            s0 = s0 * alpha
                            s1 = s1 * alpha
                            s2 = s2 * alpha
                            s3 = s3 * alpha
                        f_lo = first + group
                        f_hi = first + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.n:
                            if cutlass.const_expr(self.has_bias):
                                b_lo = Float32(bias[Int64(f_lo)])
                                s0 = s0 + b_lo
                                s1 = s1 + b_lo
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_lo)] = s0.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_lo)] = s1.to(
                                    result_dtype
                                )
                        if f_hi < self.n:
                            if cutlass.const_expr(self.has_bias):
                                b_hi = Float32(bias[Int64(f_hi)])
                                s2 = s2 + b_hi
                                s3 = s3 + b_hi
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_hi)] = s2.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_hi)] = s3.to(
                                    result_dtype
                                )
                cute.arch.sync_threads()
                if Int32(thread) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class SmallK16GemmKernel:
    """Single-step ``m16n8k16`` BF16 GEMM for ``K == 16``, ``N % 64 == 0``."""

    def __init__(self, n: int):
        if n <= 0 or n % TC_SMALL_K_N_MULTIPLE:
            raise ValueError(
                f"small-K16 GEMM requires N to be a positive multiple of {TC_SMALL_K_N_MULTIPLE}"
            )
        self.n = int(n)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
        ).launch(
            grid=((rows + Int32(15)) // Int32(16), self.n // 64, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bm, bn, _ = cute.arch.block_idx()
        warp = Int32(tid) // Int32(32)
        lane = Int32(tid) % Int32(32)
        group = lane // Int32(4)
        quad = lane % Int32(4)

        m0 = Int32(bm) * Int32(16)
        n0 = Int32(bn) * Int32(64) + warp * Int32(16)

        x_base = get_ptr_as_int64(x, Int64(0))
        w_base = get_ptr_as_int64(weight, Int64(0))

        rm_a = cutlass.min(m0 + group, rows - Int32(1))
        rm_b = cutlass.min(m0 + group + Int32(8), rows - Int32(1))
        x_row_bytes = x_stride * Int64(2)
        w_row_bytes = weight_stride * Int64(2)
        q_off = Int64(quad * Int32(4))

        a0 = ld_global_nc_u32(x_base + Int64(rm_a) * x_row_bytes + q_off)
        a2 = ld_global_nc_u32(x_base + Int64(rm_a) * x_row_bytes + q_off + Int64(16))
        a1 = ld_global_nc_u32(x_base + Int64(rm_b) * x_row_bytes + q_off)
        a3 = ld_global_nc_u32(x_base + Int64(rm_b) * x_row_bytes + q_off + Int64(16))

        rn0 = n0 + group
        b00 = ld_global_nc_u32(w_base + Int64(rn0) * w_row_bytes + q_off)
        b01 = ld_global_nc_u32(w_base + Int64(rn0) * w_row_bytes + q_off + Int64(16))
        rn1 = n0 + Int32(8) + group
        b10 = ld_global_nc_u32(w_base + Int64(rn1) * w_row_bytes + q_off)
        b11 = ld_global_nc_u32(w_base + Int64(rn1) * w_row_bytes + q_off + Int64(16))

        z = Float32(0.0)
        c00, c01, c02, c03 = bf16_mma_m16n8k16_f32(z, z, z, z, a0, a1, a2, a3, b00, b01)
        c10, c11, c12, c13 = bf16_mma_m16n8k16_f32(z, z, z, z, a0, a1, a2, a3, b10, b11)

        r0 = m0 + group
        r1 = m0 + group + Int32(8)
        col0 = n0 + quad * Int32(2)
        col1 = n0 + Int32(8) + quad * Int32(2)
        if r0 < rows:
            base0 = Int64(r0) * output_stride
            output[base0 + Int64(col0)] = c00.to(BFloat16)
            output[base0 + Int64(col0 + Int32(1))] = c01.to(BFloat16)
            output[base0 + Int64(col1)] = c10.to(BFloat16)
            output[base0 + Int64(col1 + Int32(1))] = c11.to(BFloat16)
        if r1 < rows:
            base1 = Int64(r1) * output_stride
            output[base1 + Int64(col0)] = c02.to(BFloat16)
            output[base1 + Int64(col0 + Int32(1))] = c03.to(BFloat16)
            output[base1 + Int64(col1)] = c12.to(BFloat16)
            output[base1 + Int64(col1 + Int32(1))] = c13.to(BFloat16)


@program_cache
def compile_small_k16_projection(ordinal: int, n: int):
    """Compile one SmallK16GemmKernel for BF16 K=16 projections."""
    kernel = SmallK16GemmKernel(n)
    key = (int(n),)
    fake_x = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_w = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_y = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2)
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            fake_x,
            fake_w,
            fake_y,
            Int32(1),
            Int64(TC_SMALL_K),
            Int64(TC_SMALL_K),
            Int64(n),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.bf16_projection.small_k16", 1, key
            ),
        )

    def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
        if bias is not None:
            raise ValueError("small-K16 GEMM does not support bias")
        if float(alpha) != 1.0:
            raise ValueError("small-K16 GEMM does not support alpha != 1.0")
        del scratch, flags
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    make_ptr(
                        BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(
                        BFloat16,
                        weight.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=2,
                    ),
                    Int32(x.shape[0]),
                    Int64(x.stride(0)),
                    Int64(weight.stride(0)),
                    Int64(out.stride(0)),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@program_cache
def _compile_tc_projection_cached(
    ordinal: int,
    max_rows: int,
    split_k: int,
    n: int,
    k: int,
    output_dtype: str,
    has_alpha: bool,
    use_pdl: bool,
    use_dsmem: bool,
    bias_dtype: str | None = None,
):
    """Compile one TensorCoreGemvKernel for up to 64 rows and optional split-K."""
    y_type = getattr(torch, output_dtype)
    ct_y = Float32 if y_type == torch.float32 else BFloat16
    b_type = torch.bfloat16 if bias_dtype is None else getattr(torch, bias_dtype)
    ct_b = Float32 if b_type == torch.float32 else BFloat16
    max_m_tiles = (int(max_rows) + 7) // 8
    has_alpha = bool(has_alpha)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    kernel = TensorCoreGemvKernel(
        n,
        k,
        max_rows=max_m_tiles * 8,
        split_k=split_k,
        has_alpha=has_alpha,
        use_pdl=use_pdl,
        use_dsmem=use_dsmem,
        has_bias=(bias_dtype is not None),
    )
    key = (
        max_m_tiles,
        int(split_k),
        int(n),
        int(k),
        output_dtype,
        bias_dtype,
        has_alpha,
        use_pdl,
        use_dsmem,
    )
    fake_x = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_w = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_b = make_ptr(ct_b, 16, cute.AddressSpace.gmem, assumed_align=b_type.itemsize)
    fake_y = make_ptr(ct_y, 16, cute.AddressSpace.gmem, assumed_align=y_type.itemsize)
    fake_sc = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_fl = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            fake_x,
            fake_w,
            fake_b,
            fake_y,
            fake_sc,
            fake_fl,
            Int32(1),
            Int64(k),
            Int64(k),
            Int64(n),
            Float32(1.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.bf16_projection.tc_multirow", 9, key
            ),
        )

    partials_bytes = tc_splitk_partials_bytes(max_m_tiles * 8, n, split_k)
    flags_bytes = tc_splitk_flags_bytes(n, split_k)
    required_workspace = tc_splitk_workspace_bytes(max_m_tiles * 8, n, split_k)

    def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
        b_tensor = x if bias is None else bias
        with torch.cuda.device(ordinal):
            cu_stream = current_cuda_stream()
            if split_k > 1 and not use_dsmem:
                if scratch is None:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        "(or a combined workspace)"
                    )
                if flags is None:
                    scratch_u8 = scratch.view(-1).view(torch.uint8)
                    if scratch_u8.numel() < required_workspace:
                        raise ValueError(
                            "split_k > 1 without DSMEM requires scratch and flags buffers "
                            f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                        )
                    flags = scratch_u8[
                        partials_bytes : partials_bytes + flags_bytes
                    ].view(torch.uint32)
                    zero_u32_async(flags, cu_stream)
                else:
                    if scratch.numel() * scratch.element_size() < partials_bytes:
                        raise ValueError(
                            f"split_k > 1 without DSMEM requires at least {partials_bytes} scratch bytes, "
                            f"got {scratch.numel() * scratch.element_size()}"
                        )
                    if flags.dtype != torch.uint32 or not flags.is_contiguous():
                        raise ValueError(
                            "split_k > 1 flags must be a contiguous uint32 tensor"
                        )
                    if flags.numel() * flags.element_size() < flags_bytes:
                        raise ValueError(
                            f"split_k > 1 requires at least {flags_bytes} flag bytes, "
                            f"got {flags.numel() * flags.element_size()}"
                        )
            sc_ptr = (
                make_ptr(
                    Float32,
                    scratch.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if scratch is not None
                else make_ptr(
                    Float32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            fl_ptr = (
                make_ptr(
                    Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
                if flags is not None
                else make_ptr(
                    Uint32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            run_compiled(
                raw,
                (
                    make_ptr(
                        BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(
                        BFloat16,
                        weight.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        ct_b,
                        b_tensor.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=b_type.itemsize,
                    ),
                    make_ptr(
                        ct_y,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=y_type.itemsize,
                    ),
                    sc_ptr,
                    fl_ptr,
                    Int32(x.shape[0]),
                    Int64(x.stride(0)),
                    Int64(weight.stride(0)),
                    Int64(out.stride(0)),
                    Float32(float(alpha)),
                    cu_stream,
                ),
            )

    run.use_dsmem = use_dsmem
    return attach_programs(run, raw)


def _tc_warps(k: int, split_k: int) -> int:
    if int(k) <= 0 or int(k) % TC_K_MULTIPLE != 0 or int(split_k) <= 0:
        return 1
    chunk_k = tc_chunk_k(k)
    chunks = int(k) // chunk_k
    if chunks % int(split_k) != 0:
        return 1
    chunks_per_split = chunks // int(split_k)
    w = min(TC_MAX_WARPS, chunks_per_split)
    while w > 1 and chunks_per_split % w:
        w -= 1
    return w


def tc_gemv_auto_dsmem(
    ordinal: int,
    max_rows: int,
    split_k: int,
    n: int,
    k: int,
) -> bool:
    warps = _tc_warps(k, split_k)
    max_m_tiles = (int(max_rows) + 7) // 8
    n_blocks = (int(n) + 15) // 16
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=warps,
        max_rows=max_rows,
        n_tiles=1,
        estimated_regs_per_thread=44 + 10 * max_m_tiles,
        max_rows_for_split4=8,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def compile_tc_projection(
    ordinal: int,
    max_rows: int,
    split_k: int,
    n: int,
    k: int,
    output_dtype: str,
    bias_dtype: str | None = None,
    *,
    has_alpha: bool = False,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
):
    if int(k) == TC_SMALL_K:
        if (
            output_dtype != "bfloat16"
            or bias_dtype is not None
            or int(split_k) != 1
            or bool(has_alpha)
        ):
            raise ValueError(
                "small-K16 GEMM requires BF16 output without bias, alpha, or split_k"
            )
        return compile_small_k16_projection(ordinal, n)
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_BF16_GEMV_PDL", default=True)
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = tc_gemv_auto_dsmem(ordinal, max_rows, split_k, n, k)
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem and not sm120_dsmem_cluster_feasible(
            ordinal, num_splits=split_k
        ):
            raise ValueError(
                f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
            )
    launcher = _compile_tc_projection_cached(
        ordinal,
        max_rows,
        split_k,
        n,
        k,
        output_dtype,
        bool(has_alpha),
        resolved_pdl,
        resolved_dsmem,
        bias_dtype,
    )
    if resolved_dsmem:
        warps = _tc_warps(k, split_k)
        n_blocks = (int(n) + 15) // 16
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=warps * _LANES,
            dynamic_smem_bytes=dsmem_partials_smem_bytes(warps, max_rows, 1),
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_tc_projection_cached(
                    ordinal,
                    max_rows,
                    split_k,
                    n,
                    k,
                    output_dtype,
                    bool(has_alpha),
                    resolved_pdl,
                    False,
                    bias_dtype,
                )
            raise RuntimeError(
                f"Compiled TensorCoreGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_tc_projection.cache_clear = _compile_tc_projection_cached.cache_clear
compile_tc_projection.cache_info = _compile_tc_projection_cached.cache_info
