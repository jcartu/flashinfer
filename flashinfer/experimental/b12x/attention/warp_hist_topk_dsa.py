"""SM120 fused order-preserving radix-histogram top-K, sort, and page-table gather.

``fused_radix_topk_page_gather`` fuses the multi-kernel sparse-attention
selection tail used by DeepSeek DSA / MSA 1M-context decode and verification:
1. Per-row ``seq_lens`` bounding and ``NaN`` / ``-inf`` masking with zero
   intermediate ``[B, N]`` HBM mask write.
2. Exact 32-bit IEEE-754 order-preserving radix-histogram top-K selection
   (11 + 10 + 11 bits, canonicalizing ``-0.0 == +0.0``) for
   ``K in (128, 256, 512, 1024, 2048)`` with exact deterministic lowest-index
   tie-breaking even when all ``N`` scores tie identically.
3. In-SMEM ascending Bitonic Sort of selected logical token positions.
4. Fused physical KV page-table gather (``page_table[req, pos // page_size] *
   page_size + (pos % page_size)``), unmapped-page compaction, ``-1`` tail
   padding, and optional sorted logical-index and score emission.

Two execution modes are compiled and auto-selected (or explicitly selectable):
- ``num_splits == 1``: Single-launch 1-CTA-per-row megakernel
  (``WarpHistTopkDsaSingleKernel``, zero workspace, PDL entry + exit).
- ``num_splits > 1``: 2-phase multi-CTA split-N engine
  (``SplitCoarseHistKernel`` + ``SplitFilterAndGatherKernel``) that saturates
  SM120 HBM bandwidth at small batch / 1M context via a lock-free last-CTA
  ``atom.acq_rel.gpu.global.add.s32`` barrier and self-resetting workspace
  (zero per-step ``cudaMemset``, CUDA-graph safe, PDL entry on Phase 1 and
  PDL exit on Phase 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    atomic_add_shared_i32,
    red_add_global_i32,
    red_add_shared_i32,
)
from b12x._lib.intrinsics.memory import get_ptr_as_int64, shared_ptr_to_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

SUPPORTED_TOPK = (128, 256, 512, 1024, 2048)
SUPPORTED_SCORE_DTYPES = ("float32", "float16", "bfloat16")
ScoreDtypeName = Literal["float32", "float16", "bfloat16"]

_THREADS = 1024
_COARSE_BINS = 2048  # 11 bits [31:21]
_MID_BINS = 1024  # 10 bits [20:11]
_LOW_BINS = 2048  # 11 bits [10:0]
_SMEM_EQ_CAP = 3072  # 3072 * 8B = 24 KiB -> worst-case K=2048 static SMEM 45,120 B = 44.06 KiB (< 48 KiB)
_WS_EQ_CAP = 16384  # 16384 * 8B = 128 KiB/row in L2-resident workspace
_MAX_SPLITS = 64
_MAX_INT32 = 0x7FFFFFFF
_MAX_SEQ_LEN = _MAX_INT32 - _THREADS
_COMPILE_VERSION = 1

_DTYPES = {
    torch.float32: Float32,
    torch.float16: Float16,
    torch.bfloat16: BFloat16,
    torch.int32: Int32,
}


# =============================================================================
# PTX Intrinsics (IEEE-754 Bit Casts & GPU-Scope Acq-Rel Global Atomics)
# =============================================================================


@dsl_user_op
def _f32_to_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_to_i32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _i32_to_u32(val: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atomic_add_global_acq_rel_i32(
    addr: Int64, val: Int32, *, loc=None, ip=None
) -> Int32:
    """GPU-scope release-acquire global int32 atomic add (PTX sm_70+)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# Shared Device Helpers (Radix Keys, Histogram Suffix Sums, Bitonic Sort, Gather)
# =============================================================================


@cute.jit
def _score_to_valid_and_key32(val: Float32) -> tuple[Int32, Uint32]:
    """Map FP32 score to ``(valid, order_preserving_u32)``; masks NaN and -inf."""
    bits = _f32_to_u32(val)
    abs_bits = bits & Uint32(0x7FFFFFFF)
    is_nan = abs_bits > Uint32(0x7F800000)
    is_neg_inf = bits == Uint32(0xFF800000)
    valid = Int32(0) if (is_nan or is_neg_inf) else Int32(1)
    # Canonicalize -0.0 -> +0.0 so -0.0 and +0.0 tie identically (lower idx wins).
    canon = Uint32(0) if bits == Uint32(0x80000000) else bits
    key = Uint32(0)
    if (canon & Uint32(0x80000000)) != Uint32(0):
        key = canon ^ Uint32(0xFFFFFFFF)
    else:
        key = canon | Uint32(0x80000000)
    return valid, key


@cute.jit
def _scan_inclusive_1024_i32(scan: cute.Tensor, tid: Int32) -> Int32:
    """In-place 1024-lane Hillis-Steele inclusive prefix sum in SMEM."""
    cute.arch.sync_threads()
    for offset in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        prev_idx = tid - Int32(offset) if tid >= Int32(offset) else Int32(0)
        v_prev = scan[prev_idx] if tid >= Int32(offset) else Int32(0)
        v_cur = scan[tid]
        cute.arch.sync_threads()
        scan[tid] = v_cur + v_prev
        cute.arch.sync_threads()
    return scan[tid]


@cute.jit
def _find_cutoff_desc_2048(
    hist: cute.Tensor,
    scan: cute.Tensor,
    scalars: cute.Tensor,
    tid: Int32,
    need: Int32,
) -> tuple[Int32, Int32, Int32, Int32]:
    """Find descending cutoff bin in a 2048-bin histogram.

    Returns ``(total_count, cutoff_bin, gt_count, eq_count)``.
    If ``total_count == 0`` or ``need <= 0`` or ``total_count < need``,
    ``cutoff_bin = 0``, ``gt_count = total_count``, ``eq_count = 0``.
    """
    b_hi = Int32(2047) - Int32(2) * tid
    b_lo = b_hi - Int32(1)
    c_hi = hist[b_hi]
    c_lo = hist[b_lo]
    scan[tid] = c_hi + c_lo
    after_lo = _scan_inclusive_1024_i32(scan, tid)
    prev_idx = tid - Int32(1) if tid > Int32(0) else Int32(0)
    before_hi = scan[prev_idx] if tid > Int32(0) else Int32(0)
    after_hi = before_hi + c_hi
    if tid == Int32(0):
        scalars[0] = Int32(0)
        scalars[1] = Int32(0)
        scalars[2] = Int32(0)
        scalars[3] = Int32(0)
    cute.arch.sync_threads()
    if tid == Int32(1023):
        scalars[0] = after_lo
    if need > Int32(0):
        if before_hi < need and after_hi >= need:
            scalars[1] = b_hi
            scalars[2] = before_hi
            scalars[3] = c_hi
        elif after_hi < need and after_lo >= need:
            scalars[1] = b_lo
            scalars[2] = after_hi
            scalars[3] = c_lo
    cute.arch.sync_threads()
    total_cnt = scalars[0]
    cut_bin = scalars[1]
    gt_cnt = scalars[2]
    eq_cnt = scalars[3]
    cute.arch.sync_threads()
    if total_cnt < need or need <= Int32(0):
        cut_bin = Int32(0)
        gt_cnt = total_cnt
        eq_cnt = Int32(0)
    return total_cnt, cut_bin, gt_cnt, eq_cnt


@cute.jit
def _find_cutoff_desc_1024(
    hist: cute.Tensor,
    scan: cute.Tensor,
    scalars: cute.Tensor,
    tid: Int32,
    need: Int32,
) -> tuple[Int32, Int32, Int32, Int32]:
    """Find descending cutoff bin in a 1024-bin histogram."""
    b_idx = Int32(1023) - tid
    c_val = hist[b_idx]
    scan[tid] = c_val
    after = _scan_inclusive_1024_i32(scan, tid)
    prev_idx = tid - Int32(1) if tid > Int32(0) else Int32(0)
    before = scan[prev_idx] if tid > Int32(0) else Int32(0)
    if tid == Int32(0):
        scalars[0] = Int32(0)
        scalars[1] = Int32(0)
        scalars[2] = Int32(0)
        scalars[3] = Int32(0)
    cute.arch.sync_threads()
    if tid == Int32(1023):
        scalars[0] = after
    if need > Int32(0) and before < need and after >= need:
        scalars[1] = b_idx
        scalars[2] = before
        scalars[3] = c_val
    cute.arch.sync_threads()
    total_cnt = scalars[0]
    cut_bin = scalars[1]
    gt_cnt = scalars[2]
    eq_cnt = scalars[3]
    cute.arch.sync_threads()
    if total_cnt < need or need <= Int32(0):
        cut_bin = Int32(0)
        gt_cnt = total_cnt
        eq_cnt = Int32(0)
    return total_cnt, cut_bin, gt_cnt, eq_cnt


@cute.jit
def _find_cutoff_asc_1024(
    hist: cute.Tensor,
    scan: cute.Tensor,
    scalars: cute.Tensor,
    tid: Int32,
    need: Int32,
) -> tuple[Int32, Int32, Int32, Int32]:
    """Find ascending cutoff bin in a 1024-bin histogram (lowest indices first)."""
    c_val = hist[tid]
    scan[tid] = c_val
    after = _scan_inclusive_1024_i32(scan, tid)
    prev_idx = tid - Int32(1) if tid > Int32(0) else Int32(0)
    before = scan[prev_idx] if tid > Int32(0) else Int32(0)
    if tid == Int32(0):
        scalars[0] = Int32(0)
        scalars[1] = Int32(0)
        scalars[2] = Int32(0)
        scalars[3] = Int32(0)
    cute.arch.sync_threads()
    if tid == Int32(1023):
        scalars[0] = after
    if need > Int32(0) and before < need and after >= need:
        scalars[1] = tid
        scalars[2] = before
        scalars[3] = c_val
    cute.arch.sync_threads()
    total_cnt = scalars[0]
    cut_bin = scalars[1]
    lt_cnt = scalars[2]
    eq_cnt = scalars[3]
    cute.arch.sync_threads()
    if total_cnt < need or need <= Int32(0):
        cut_bin = Int32(1023)
        lt_cnt = total_cnt
        eq_cnt = Int32(0)
    return total_cnt, cut_bin, lt_cnt, eq_cnt


@cute.jit
def _find_cutoff_asc_2048(
    hist: cute.Tensor,
    scan: cute.Tensor,
    scalars: cute.Tensor,
    tid: Int32,
    need: Int32,
) -> tuple[Int32, Int32, Int32, Int32]:
    """Find ascending cutoff bin in a 2048-bin histogram (lowest indices first)."""
    b_lo = Int32(2) * tid
    b_hi = b_lo + Int32(1)
    c_lo = hist[b_lo]
    c_hi = hist[b_hi]
    scan[tid] = c_lo + c_hi
    after_hi = _scan_inclusive_1024_i32(scan, tid)
    prev_idx = tid - Int32(1) if tid > Int32(0) else Int32(0)
    before_lo = scan[prev_idx] if tid > Int32(0) else Int32(0)
    after_lo = before_lo + c_lo
    if tid == Int32(0):
        scalars[0] = Int32(0)
        scalars[1] = Int32(0)
        scalars[2] = Int32(0)
        scalars[3] = Int32(0)
    cute.arch.sync_threads()
    if tid == Int32(1023):
        scalars[0] = after_hi
    if need > Int32(0):
        if before_lo < need and after_lo >= need:
            scalars[1] = b_lo
            scalars[2] = before_lo
            scalars[3] = c_lo
        elif after_lo < need and after_hi >= need:
            scalars[1] = b_hi
            scalars[2] = after_lo
            scalars[3] = c_hi
    cute.arch.sync_threads()
    total_cnt = scalars[0]
    cut_bin = scalars[1]
    lt_cnt = scalars[2]
    eq_cnt = scalars[3]
    cute.arch.sync_threads()
    if total_cnt < need or need <= Int32(0):
        cut_bin = Int32(2047)
        lt_cnt = total_cnt
        eq_cnt = Int32(0)
    return total_cnt, cut_bin, lt_cnt, eq_cnt


@cute.jit
def _bitonic_sort_asc_smem(
    sel_idx: cute.Tensor,
    tid: Int32,
    topk: cutlass.Constexpr[int],
):
    """In-place ascending Bitonic Sort of ``topk`` int32s in SMEM (1024 threads).

    Uses the disjoint pair-bijection ``p in [0, topk // 2)`` so every thread
    operates on a strictly disjoint ``(i, j)`` pair with 1 barrier per step.
    """
    half_k = cutlass.const_expr(topk // 2)
    sizes = (
        (2, 4, 8, 16, 32, 64, 128)
        if cutlass.const_expr(topk == 128)
        else (2, 4, 8, 16, 32, 64, 128, 256)
        if cutlass.const_expr(topk == 256)
        else (2, 4, 8, 16, 32, 64, 128, 256, 512)
        if cutlass.const_expr(topk == 512)
        else (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
        if cutlass.const_expr(topk == 1024)
        else (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
    )
    strides_all = (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
    for size in sizes:
        for stride in strides_all:
            if cutlass.const_expr(stride < size):
                if tid < Int32(half_k):
                    blk = tid // Int32(stride)
                    off = tid & Int32(stride - 1)
                    i = blk * Int32(2 * stride) + off
                    j = i + Int32(stride)
                    vi = sel_idx[i]
                    vj = sel_idx[j]
                    asc = (i & Int32(size)) == Int32(0)
                    do_swap = (vi > vj) if asc else (vi < vj)
                    if do_swap:
                        sel_idx[i] = vj
                        sel_idx[j] = vi
                cute.arch.sync_threads()


@cute.jit
def _refine_buffered_candidates(
    eq_key: cute.Tensor,
    eq_idx: cute.Tensor,
    eq_base: Int64,
    eq_count: Int32,
    b0: Int32,
    need_from_b0: Int32,
    hist: cute.Tensor,
    hist_smem: Int32,
    scan: cute.Tensor,
    scalars: cute.Tensor,
    sel_idx: cute.Tensor,
    sel_cnt_smem: Int32,
    tid: Int32,
):
    """Exact 32-bit refinement + deterministic lowest-index tie-break over buffered candidates.

    Works identically whether ``eq_key``/``eq_idx`` live in SMEM (``eq_base = 0``)
    or L2-resident workspace (``eq_base = row * WS_EQ_CAP``).
    Appends exactly ``need_from_b0`` logical indices to ``sel_idx``.
    """
    # Pass 2: 10-bit mid digit [20:11] over eq_key[eq_base .. eq_base + eq_count).
    hist[tid] = Int32(0)
    cute.arch.sync_threads()
    for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
        k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
        d1 = Int32((k32 >> Uint32(11)) & Uint32(0x3FF))
        red_add_shared_i32(hist_smem + d1 * Int32(4), Int32(1))
    cute.arch.sync_threads()
    _, b1, gt1, _ = _find_cutoff_desc_1024(hist, scan, scalars, tid, need_from_b0)
    need_from_b1 = need_from_b0 - gt1

    # Pass 3: 11-bit low digit [10:0] filtered to d1 == b1.
    hist[tid] = Int32(0)
    hist[tid + Int32(_THREADS)] = Int32(0)
    cute.arch.sync_threads()
    for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
        k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
        d1 = Int32((k32 >> Uint32(11)) & Uint32(0x3FF))
        if d1 == b1:
            d2 = Int32(k32 & Uint32(0x7FF))
            red_add_shared_i32(hist_smem + d2 * Int32(4), Int32(1))
    cute.arch.sync_threads()
    _, b2, gt2, eq2 = _find_cutoff_desc_2048(hist, scan, scalars, tid, need_from_b1)
    need_ties = need_from_b1 - gt2
    thresh_key32 = (Uint32(b0) << Uint32(21)) | (Uint32(b1) << Uint32(11)) | Uint32(b2)

    # Emit all buffered elements strictly above thresh_key32.
    for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
        k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
        if k32 > thresh_key32:
            pos = atomic_add_shared_i32(sel_cnt_smem, Int32(1))
            sel_idx[pos] = Int32(eq_idx[eq_base + Int64(off)])
    cute.arch.sync_threads()

    if need_ties > Int32(0):
        if need_ties >= eq2:
            # Every tied element at thresh_key32 fits.
            for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
                k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
                if k32 == thresh_key32:
                    pos = atomic_add_shared_i32(sel_cnt_smem, Int32(1))
                    sel_idx[pos] = Int32(eq_idx[eq_base + Int64(off)])
            cute.arch.sync_threads()
        else:
            # Exact deterministic lowest-index tie-break via 3-pass ascending radix
            # select on 31-bit non-negative token_idx: [30:21] (10b), [20:11] (10b), [10:0] (11b).
            hist[tid] = Int32(0)
            cute.arch.sync_threads()
            for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
                k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
                if k32 == thresh_key32:
                    lidx = Int32(eq_idx[eq_base + Int64(off)])
                    t0 = (lidx >> Int32(21)) & Int32(0x3FF)
                    red_add_shared_i32(hist_smem + t0 * Int32(4), Int32(1))
            cute.arch.sync_threads()
            _, cut_t0, lt_t0, _ = _find_cutoff_asc_1024(
                hist, scan, scalars, tid, need_ties
            )
            need_t1 = need_ties - lt_t0

            hist[tid] = Int32(0)
            cute.arch.sync_threads()
            for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
                k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
                if k32 == thresh_key32:
                    lidx = Int32(eq_idx[eq_base + Int64(off)])
                    t0 = (lidx >> Int32(21)) & Int32(0x3FF)
                    if t0 == cut_t0:
                        t1 = (lidx >> Int32(11)) & Int32(0x3FF)
                        red_add_shared_i32(hist_smem + t1 * Int32(4), Int32(1))
            cute.arch.sync_threads()
            _, cut_t1, lt_t1, _ = _find_cutoff_asc_1024(
                hist, scan, scalars, tid, need_t1
            )
            need_t2 = need_t1 - lt_t1

            hist[tid] = Int32(0)
            hist[tid + Int32(_THREADS)] = Int32(0)
            cute.arch.sync_threads()
            for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
                k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
                if k32 == thresh_key32:
                    lidx = Int32(eq_idx[eq_base + Int64(off)])
                    t0 = (lidx >> Int32(21)) & Int32(0x3FF)
                    t1 = (lidx >> Int32(11)) & Int32(0x3FF)
                    if t0 == cut_t0 and t1 == cut_t1:
                        t2 = lidx & Int32(0x7FF)
                        red_add_shared_i32(hist_smem + t2 * Int32(4), Int32(1))
            cute.arch.sync_threads()
            _, cut_t2, _, _ = _find_cutoff_asc_2048(hist, scan, scalars, tid, need_t2)
            thresh_idx = (cut_t0 << Int32(21)) | (cut_t1 << Int32(11)) | cut_t2

            # Since every token_idx in a row is strictly unique, lidx <= thresh_idx
            # selects the EXACT need_ties smallest indices regardless of arrival order!
            for off in cutlass.range(tid, eq_count, Int32(_THREADS), unroll=1):
                k32 = _i32_to_u32(Int32(eq_key[eq_base + Int64(off)]))
                if k32 == thresh_key32:
                    lidx = Int32(eq_idx[eq_base + Int64(off)])
                    if lidx <= thresh_idx:
                        pos = atomic_add_shared_i32(sel_cnt_smem, Int32(1))
                        sel_idx[pos] = lidx
            cute.arch.sync_threads()


@cute.jit
def _overflow_hbm_exact_select(
    scores: cute.Tensor,
    row_score_base: Int64,
    seq_len: Int32,
    b0: Int32,
    gt0: Int32,
    topk: cutlass.Constexpr[int],
    hist: cute.Tensor,
    hist_smem: Int32,
    scan: cute.Tensor,
    scalars: cute.Tensor,
    sel_idx: cute.Tensor,
    sel_cnt_smem: Int32,
    tid: Int32,
):
    """Exact zero-overflow fallback when ``eq_count`` exceeds buffer capacity.

    Refines the cutoff bin directly over HBM in two radix passes (10b + 11b),
    then performs one strictly-ascending chunked scan with a 1024-lane SMEM
    prefix sum so tied elements are selected in exact ascending token-index order.
    """
    need_from_b0 = Int32(topk) - gt0

    # Pass 2: 10-bit d1 histogram over scores where d0 == b0.
    hist[tid] = Int32(0)
    cute.arch.sync_threads()
    for idx in cutlass.range(tid, seq_len, Int32(_THREADS), unroll=1):
        valid, k32 = _score_to_valid_and_key32(
            Float32(scores[row_score_base + Int64(idx)])
        )
        if valid != Int32(0):
            d0 = Int32((k32 >> Uint32(21)) & Uint32(0x7FF))
            if d0 == b0:
                d1 = Int32((k32 >> Uint32(11)) & Uint32(0x3FF))
                red_add_shared_i32(hist_smem + d1 * Int32(4), Int32(1))
    cute.arch.sync_threads()
    _, b1, gt1, _ = _find_cutoff_desc_1024(hist, scan, scalars, tid, need_from_b0)
    need_from_b1 = need_from_b0 - gt1

    # Pass 3: 11-bit d2 histogram over scores where d0 == b0 and d1 == b1.
    hist[tid] = Int32(0)
    hist[tid + Int32(_THREADS)] = Int32(0)
    cute.arch.sync_threads()
    for idx in cutlass.range(tid, seq_len, Int32(_THREADS), unroll=1):
        valid, k32 = _score_to_valid_and_key32(
            Float32(scores[row_score_base + Int64(idx)])
        )
        if valid != Int32(0):
            d0 = Int32((k32 >> Uint32(21)) & Uint32(0x7FF))
            d1 = Int32((k32 >> Uint32(11)) & Uint32(0x3FF))
            if d0 == b0 and d1 == b1:
                d2 = Int32(k32 & Uint32(0x7FF))
                red_add_shared_i32(hist_smem + d2 * Int32(4), Int32(1))
    cute.arch.sync_threads()
    _, b2, gt2, _ = _find_cutoff_desc_2048(hist, scan, scalars, tid, need_from_b1)
    need_ties = need_from_b1 - gt2
    thresh_key32 = (Uint32(b0) << Uint32(21)) | (Uint32(b1) << Uint32(11)) | Uint32(b2)

    # Pass 4: strictly-ascending chunked scan with deterministic tie prefix sum.
    if tid == Int32(0):
        scalars[4] = Int32(0)  # sel_cnt = 0
    cute.arch.sync_threads()
    eq_seen = Int32(0)
    for base in cutlass.range(Int32(0), seq_len, Int32(_THREADS), unroll=1):
        idx = base + tid
        is_gt = Int32(0)
        is_eq = Int32(0)
        if idx < seq_len:
            valid, k32 = _score_to_valid_and_key32(
                Float32(scores[row_score_base + Int64(idx)])
            )
            if valid != Int32(0):
                if k32 > thresh_key32:
                    is_gt = Int32(1)
                elif k32 == thresh_key32:
                    is_eq = Int32(1)
        scan[tid] = is_eq
        eq_incl = _scan_inclusive_1024_i32(scan, tid)
        chunk_eq_total = scan[Int32(1023)]
        cute.arch.sync_threads()
        eq_rank = eq_seen + (eq_incl - is_eq)
        take = is_gt != Int32(0) or (is_eq != Int32(0) and eq_rank < need_ties)
        if take:
            pos = atomic_add_shared_i32(sel_cnt_smem, Int32(1))
            sel_idx[pos] = idx
        eq_seen = eq_seen + chunk_eq_total
        cute.arch.sync_threads()


@cute.jit
def _sort_gather_and_emit(
    scores: cute.Tensor,
    row_score_base: Int64,
    page_table: cute.Tensor,
    request_ids: cute.Tensor,
    out_q2k_indices: cute.Tensor,
    out_logical_indices: cute.Tensor,
    out_scores: cute.Tensor,
    out_selected_counts: cute.Tensor,
    sel_idx: cute.Tensor,
    scan: cute.Tensor,
    row: Int32,
    sel_count: Int32,
    page_size: Int32,
    num_requests: Int32,
    max_pages: Int32,
    tid: Int32,
    topk: cutlass.Constexpr[int],
    has_page_table: cutlass.Constexpr[bool],
    has_request_ids: cutlass.Constexpr[bool],
    emit_logical: cutlass.Constexpr[bool],
    emit_scores: cutlass.Constexpr[bool],
):
    """Sort ``sel_idx`` ascending, gather physical KV slots, compact, and emit outputs."""
    neg_inf = _u32_to_f32(Uint32(0xFF800000))
    row_out_base = Int64(row) * Int64(topk)

    # Pad unused slots with INT32_MAX sentinel so ascending sort places valid tokens first.
    if cutlass.const_expr(topk <= _THREADS):
        if tid < Int32(topk):
            if tid >= sel_count:
                sel_idx[tid] = Int32(0x7FFFFFFF)
    else:
        if tid >= sel_count:
            sel_idx[tid] = Int32(0x7FFFFFFF)
        if tid + Int32(_THREADS) >= sel_count:
            sel_idx[tid + Int32(_THREADS)] = Int32(0x7FFFFFFF)
    cute.arch.sync_threads()

    if sel_count > Int32(1):
        _bitonic_sort_asc_smem(sel_idx, tid, topk)

    req = row
    if cutlass.const_expr(has_page_table and has_request_ids):
        req = Int32(request_ids[Int64(row)])
    req_ok = Int32(1) if (req >= Int32(0) and req < num_requests) else Int32(0)
    max_valid_page = Int32(0x7FFFFFFF) // page_size

    # Map each sorted logical position to physical KV slot and compact unmapped (-1) entries.
    if cutlass.const_expr(topk <= _THREADS):
        pslot = Int32(-1)
        lpos = Int32(0x7FFFFFFF)
        if tid < Int32(topk):
            lpos = sel_idx[tid]
            if lpos < Int32(0x7FFFFFFF):
                if cutlass.const_expr(has_page_table):
                    page_col = lpos // page_size
                    page_off = lpos - page_col * page_size
                    if (
                        req_ok != Int32(0)
                        and page_col >= Int32(0)
                        and page_col < max_pages
                    ):
                        phys_page = Int32(
                            page_table[Int64(req) * Int64(max_pages) + Int64(page_col)]
                        )
                        if (
                            phys_page >= Int32(0)
                            and phys_page <= max_valid_page
                            and (
                                phys_page < max_valid_page
                                or page_off
                                <= (Int32(0x7FFFFFFF) - phys_page * page_size)
                            )
                        ):
                            pslot = phys_page * page_size + page_off
                else:
                    pslot = lpos
        is_valid = Int32(1) if (tid < Int32(topk) and pslot >= Int32(0)) else Int32(0)
        scan[tid] = is_valid
        incl = _scan_inclusive_1024_i32(scan, tid)
        final_count = scan[Int32(topk - 1)]
        cute.arch.sync_threads()
        if tid < Int32(topk):
            if is_valid != Int32(0):
                dst = incl - Int32(1)
                out_q2k_indices[row_out_base + Int64(dst)] = pslot
                if cutlass.const_expr(emit_logical):
                    out_logical_indices[row_out_base + Int64(dst)] = lpos
                if cutlass.const_expr(emit_scores):
                    out_scores[row_out_base + Int64(dst)] = Float32(
                        scores[row_score_base + Int64(lpos)]
                    )
            if tid >= final_count:
                out_q2k_indices[row_out_base + Int64(tid)] = Int32(-1)
                if cutlass.const_expr(emit_logical):
                    out_logical_indices[row_out_base + Int64(tid)] = Int32(-1)
                if cutlass.const_expr(emit_scores):
                    out_scores[row_out_base + Int64(tid)] = neg_inf
        if tid == Int32(0):
            out_selected_counts[Int64(row)] = final_count
    else:
        # topk == 2048: each thread processes pair (2*tid, 2*tid + 1) for exact
        # order-preserving compaction via 1024-lane pair prefix sum.
        i0 = Int32(2) * tid
        i1 = i0 + Int32(1)
        lpos0 = sel_idx[i0]
        lpos1 = sel_idx[i1]
        pslot0 = Int32(-1)
        pslot1 = Int32(-1)
        if lpos0 < Int32(0x7FFFFFFF):
            if cutlass.const_expr(has_page_table):
                pc0 = lpos0 // page_size
                po0 = lpos0 - pc0 * page_size
                if req_ok != Int32(0) and pc0 >= Int32(0) and pc0 < max_pages:
                    pp0 = Int32(page_table[Int64(req) * Int64(max_pages) + Int64(pc0)])
                    if (
                        pp0 >= Int32(0)
                        and pp0 <= max_valid_page
                        and (
                            pp0 < max_valid_page
                            or po0 <= (Int32(0x7FFFFFFF) - pp0 * page_size)
                        )
                    ):
                        pslot0 = pp0 * page_size + po0
            else:
                pslot0 = lpos0
        if lpos1 < Int32(0x7FFFFFFF):
            if cutlass.const_expr(has_page_table):
                pc1 = lpos1 // page_size
                po1 = lpos1 - pc1 * page_size
                if req_ok != Int32(0) and pc1 >= Int32(0) and pc1 < max_pages:
                    pp1 = Int32(page_table[Int64(req) * Int64(max_pages) + Int64(pc1)])
                    if (
                        pp1 >= Int32(0)
                        and pp1 <= max_valid_page
                        and (
                            pp1 < max_valid_page
                            or po1 <= (Int32(0x7FFFFFFF) - pp1 * page_size)
                        )
                    ):
                        pslot1 = pp1 * page_size + po1
            else:
                pslot1 = lpos1

        v0 = Int32(1) if pslot0 >= Int32(0) else Int32(0)
        v1 = Int32(1) if pslot1 >= Int32(0) else Int32(0)
        scan[tid] = v0 + v1
        after_pair = _scan_inclusive_1024_i32(scan, tid)
        prev_idx = tid - Int32(1) if tid > Int32(0) else Int32(0)
        before_pair = scan[prev_idx] if tid > Int32(0) else Int32(0)
        final_count = scan[Int32(1023)]
        cute.arch.sync_threads()

        if v0 != Int32(0):
            dst0 = before_pair
            out_q2k_indices[row_out_base + Int64(dst0)] = pslot0
            if cutlass.const_expr(emit_logical):
                out_logical_indices[row_out_base + Int64(dst0)] = lpos0
            if cutlass.const_expr(emit_scores):
                out_scores[row_out_base + Int64(dst0)] = Float32(
                    scores[row_score_base + Int64(lpos0)]
                )
        if v1 != Int32(0):
            dst1 = before_pair + v0
            out_q2k_indices[row_out_base + Int64(dst1)] = pslot1
            if cutlass.const_expr(emit_logical):
                out_logical_indices[row_out_base + Int64(dst1)] = lpos1
            if cutlass.const_expr(emit_scores):
                out_scores[row_out_base + Int64(dst1)] = Float32(
                    scores[row_score_base + Int64(lpos1)]
                )
        if i0 >= final_count:
            out_q2k_indices[row_out_base + Int64(i0)] = Int32(-1)
            if cutlass.const_expr(emit_logical):
                out_logical_indices[row_out_base + Int64(i0)] = Int32(-1)
            if cutlass.const_expr(emit_scores):
                out_scores[row_out_base + Int64(i0)] = neg_inf
        if i1 >= final_count:
            out_q2k_indices[row_out_base + Int64(i1)] = Int32(-1)
            if cutlass.const_expr(emit_logical):
                out_logical_indices[row_out_base + Int64(i1)] = Int32(-1)
            if cutlass.const_expr(emit_scores):
                out_scores[row_out_base + Int64(i1)] = neg_inf
        if tid == Int32(0):
            out_selected_counts[Int64(row)] = final_count


# =============================================================================
# Kernel 1: Single-Launch 1-CTA-per-Row Megakernel (Zero Workspace)
# =============================================================================


class WarpHistTopkDsaSingleKernel:
    """Single-launch SM120 radix-histogram top-K + Bitonic sort + page-table gather."""

    def __init__(
        self,
        topk: int,
        score_dtype: ScoreDtypeName = "float32",
        *,
        has_page_table: bool = True,
        has_request_ids: bool = False,
        emit_logical: bool = True,
        emit_scores: bool = False,
        use_pdl: bool = False,
    ):
        if int(topk) not in SUPPORTED_TOPK:
            raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {topk}")
        if score_dtype not in SUPPORTED_SCORE_DTYPES:
            raise ValueError(
                f"score_dtype must be in {SUPPORTED_SCORE_DTYPES}, got {score_dtype!r}"
            )
        self.topk = int(topk)
        self.score_dtype = str(score_dtype)
        self.has_page_table = bool(has_page_table)
        self.has_request_ids = bool(has_request_ids)
        self.emit_logical = bool(emit_logical)
        self.emit_scores = bool(emit_scores)
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "hist": cute.struct.Align[cute.struct.MemRange[Int32, _COARSE_BINS], 16],
            "scan": cute.struct.Align[cute.struct.MemRange[Int32, _THREADS], 16],
            "sel_idx": cute.struct.Align[cute.struct.MemRange[Int32, self.topk], 16],
            "eq_idx": cute.struct.Align[cute.struct.MemRange[Int32, _SMEM_EQ_CAP], 16],
            "eq_key": cute.struct.Align[cute.struct.MemRange[Int32, _SMEM_EQ_CAP], 16],
            "scalars": cute.struct.Align[cute.struct.MemRange[Int32, 16], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        scores: cute.Pointer,
        seq_lens: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        out_q2k_indices: cute.Pointer,
        out_logical_indices: cute.Pointer,
        out_scores: cute.Pointer,
        out_selected_counts: cute.Pointer,
        batch_size: Int32,
        max_seq_len: Int32,
        page_size: Int32,
        num_requests: Int32,
        max_pages: Int32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((Int64(1) << Int64(40),))
        self.kernel(
            cute.make_tensor(scores, flat),
            cute.make_tensor(seq_lens, flat),
            cute.make_tensor(page_table, flat),
            cute.make_tensor(request_ids, flat),
            cute.make_tensor(out_q2k_indices, flat),
            cute.make_tensor(out_logical_indices, flat),
            cute.make_tensor(out_scores, flat),
            cute.make_tensor(out_selected_counts, flat),
            max_seq_len,
            page_size,
            num_requests,
            max_pages,
        ).launch(
            grid=(batch_size, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        scores: cute.Tensor,
        seq_lens: cute.Tensor,
        page_table: cute.Tensor,
        request_ids: cute.Tensor,
        out_q2k_indices: cute.Tensor,
        out_logical_indices: cute.Tensor,
        out_scores: cute.Tensor,
        out_selected_counts: cute.Tensor,
        max_seq_len: Int32,
        page_size: Int32,
        num_requests: Int32,
        max_pages: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        tid = Int32(tx)
        row = Int32(bx)
        row_score_base = Int64(row) * Int64(max_seq_len)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        hist = storage.hist.get_tensor(cute.make_layout((_COARSE_BINS,)))
        scan = storage.scan.get_tensor(cute.make_layout((_THREADS,)))
        sel_idx = storage.sel_idx.get_tensor(cute.make_layout((self.topk,)))
        eq_idx = storage.eq_idx.get_tensor(cute.make_layout((_SMEM_EQ_CAP,)))
        eq_key = storage.eq_key.get_tensor(cute.make_layout((_SMEM_EQ_CAP,)))
        scalars = storage.scalars.get_tensor(cute.make_layout((16,)))

        hist_smem = shared_ptr_to_u32(hist.iterator)
        scalars_smem = shared_ptr_to_u32(scalars.iterator)
        sel_cnt_smem = scalars_smem + Int32(4 * 4)  # scalars[4]
        eq_cnt_smem = scalars_smem + Int32(5 * 4)  # scalars[5]

        raw_len = Int32(seq_lens[Int64(row)])
        safe_max = cutlass.min(max_seq_len, Int32(_MAX_SEQ_LEN))
        seq_len = cutlass.max(Int32(0), cutlass.min(raw_len, safe_max))

        # Pass 1: 11-bit coarse histogram [31:21] (2048 bins).
        hist[tid] = Int32(0)
        hist[tid + Int32(_THREADS)] = Int32(0)
        if tid == Int32(0):
            scalars[4] = Int32(0)
            scalars[5] = Int32(0)
        cute.arch.sync_threads()

        for idx in cutlass.range(tid, seq_len, Int32(_THREADS), unroll=1):
            valid, k32 = _score_to_valid_and_key32(
                Float32(scores[row_score_base + Int64(idx)])
            )
            if valid != Int32(0):
                d0 = Int32((k32 >> Uint32(21)) & Uint32(0x7FF))
                red_add_shared_i32(hist_smem + d0 * Int32(4), Int32(1))
        cute.arch.sync_threads()

        total_valid, b0, gt0, eq0 = _find_cutoff_desc_2048(
            hist, scan, scalars, tid, Int32(self.topk)
        )

        sel_count = Int32(0)
        if total_valid == Int32(0):
            sel_count = Int32(0)
        elif total_valid <= Int32(self.topk):
            for idx in cutlass.range(tid, seq_len, Int32(_THREADS), unroll=1):
                valid, _ = _score_to_valid_and_key32(
                    Float32(scores[row_score_base + Int64(idx)])
                )
                if valid != Int32(0):
                    pos = atomic_add_shared_i32(sel_cnt_smem, Int32(1))
                    sel_idx[pos] = idx
            cute.arch.sync_threads()
            sel_count = total_valid
        elif eq0 <= Int32(_SMEM_EQ_CAP):
            # Fast buffered path: collect > b0 into sel_idx and == b0 into SMEM eq_idx/eq_key.
            for idx in cutlass.range(tid, seq_len, Int32(_THREADS), unroll=1):
                valid, k32 = _score_to_valid_and_key32(
                    Float32(scores[row_score_base + Int64(idx)])
                )
                if valid != Int32(0):
                    d0 = Int32((k32 >> Uint32(21)) & Uint32(0x7FF))
                    if d0 > b0:
                        pos = atomic_add_shared_i32(sel_cnt_smem, Int32(1))
                        sel_idx[pos] = idx
                    elif d0 == b0:
                        epos = atomic_add_shared_i32(eq_cnt_smem, Int32(1))
                        eq_idx[epos] = idx
                        eq_key[epos] = _u32_to_i32(k32)
            cute.arch.sync_threads()
            _refine_buffered_candidates(
                eq_key,
                eq_idx,
                Int64(0),
                eq0,
                b0,
                Int32(self.topk) - gt0,
                hist,
                hist_smem,
                scan,
                scalars,
                sel_idx,
                sel_cnt_smem,
                tid,
            )
            sel_count = Int32(self.topk)
        else:
            # Exact zero-overflow HBM rescan fallback for massive ties.
            _overflow_hbm_exact_select(
                scores,
                row_score_base,
                seq_len,
                b0,
                gt0,
                self.topk,
                hist,
                hist_smem,
                scan,
                scalars,
                sel_idx,
                sel_cnt_smem,
                tid,
            )
            sel_count = Int32(self.topk)

        _sort_gather_and_emit(
            scores,
            row_score_base,
            page_table,
            request_ids,
            out_q2k_indices,
            out_logical_indices,
            out_scores,
            out_selected_counts,
            sel_idx,
            scan,
            row,
            sel_count,
            page_size,
            num_requests,
            max_pages,
            tid,
            self.topk,
            self.has_page_table,
            self.has_request_ids,
            self.emit_logical,
            self.emit_scores,
        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Kernel 2A & 2B: 2-Phase Multi-CTA Split-N Engine (1M-Context Peak Bandwidth)
# =============================================================================


class SplitCoarseHistKernel:
    """Phase 1 of 2-phase split-N engine: parallel multi-SM 11-bit coarse histogram."""

    def __init__(
        self,
        score_dtype: ScoreDtypeName = "float32",
        *,
        use_pdl: bool = False,
    ):
        if score_dtype not in SUPPORTED_SCORE_DTYPES:
            raise ValueError(
                f"score_dtype must be in {SUPPORTED_SCORE_DTYPES}, got {score_dtype!r}"
            )
        self.score_dtype = str(score_dtype)
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "hist": cute.struct.Align[cute.struct.MemRange[Int32, _COARSE_BINS], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        scores: cute.Pointer,
        seq_lens: cute.Pointer,
        ws_hist: cute.Pointer,
        batch_size: Int32,
        num_splits: Int32,
        max_seq_len: Int32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((Int64(1) << Int64(40),))
        self.kernel(
            cute.make_tensor(scores, flat),
            cute.make_tensor(seq_lens, flat),
            cute.make_tensor(ws_hist, flat),
            num_splits,
            max_seq_len,
        ).launch(
            grid=(batch_size * num_splits, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        scores: cute.Tensor,
        seq_lens: cute.Tensor,
        ws_hist: cute.Tensor,
        num_splits: Int32,
        max_seq_len: Int32,
    ):
        # Overlap cleanly with upstream DSA indexer GEMM; retire naturally before
        # Phase 2 (which waits via griddepcontrol_wait before reading ws_hist).
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        tid = Int32(tx)
        flat_blk = Int32(bx)
        row = flat_blk // num_splits
        split_id = flat_blk - row * num_splits

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        hist = storage.hist.get_tensor(cute.make_layout((_COARSE_BINS,)))
        hist_smem = shared_ptr_to_u32(hist.iterator)

        raw_len = Int32(seq_lens[Int64(row)])
        safe_max = cutlass.min(max_seq_len, Int32(_MAX_SEQ_LEN))
        seq_len = cutlass.max(Int32(0), cutlass.min(raw_len, safe_max))

        chunk = Int32(
            (Int64(seq_len) + Int64(num_splits) - Int64(1)) // Int64(num_splits)
        )
        start = Int32(cutlass.min(Int64(split_id) * Int64(chunk), Int64(seq_len)))
        end = Int32(cutlass.min(Int64(start) + Int64(chunk), Int64(seq_len)))

        hist[tid] = Int32(0)
        hist[tid + Int32(_THREADS)] = Int32(0)
        cute.arch.sync_threads()

        row_score_base = Int64(row) * Int64(max_seq_len)
        for idx in cutlass.range(start + tid, end, Int32(_THREADS), unroll=1):
            valid, k32 = _score_to_valid_and_key32(
                Float32(scores[row_score_base + Int64(idx)])
            )
            if valid != Int32(0):
                d0 = Int32((k32 >> Uint32(21)) & Uint32(0x7FF))
                red_add_shared_i32(hist_smem + d0 * Int32(4), Int32(1))
        cute.arch.sync_threads()

        ws_row_base = Int64(row) * Int64(_COARSE_BINS)
        c0 = hist[tid]
        if c0 > Int32(0):
            red_add_global_i32(get_ptr_as_int64(ws_hist, ws_row_base + Int64(tid)), c0)
        c1 = hist[tid + Int32(_THREADS)]
        if c1 > Int32(0):
            red_add_global_i32(
                get_ptr_as_int64(ws_hist, ws_row_base + Int64(tid + Int32(_THREADS))),
                c1,
            )


class SplitFilterAndGatherKernel:
    """Phase 2 of 2-phase split-N engine: parallel filter + last-CTA refine/sort/gather/reset."""

    def __init__(
        self,
        topk: int,
        score_dtype: ScoreDtypeName = "float32",
        *,
        has_page_table: bool = True,
        has_request_ids: bool = False,
        emit_logical: bool = True,
        emit_scores: bool = False,
        use_pdl: bool = False,
    ):
        if int(topk) not in SUPPORTED_TOPK:
            raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {topk}")
        if score_dtype not in SUPPORTED_SCORE_DTYPES:
            raise ValueError(
                f"score_dtype must be in {SUPPORTED_SCORE_DTYPES}, got {score_dtype!r}"
            )
        self.topk = int(topk)
        self.score_dtype = str(score_dtype)
        self.has_page_table = bool(has_page_table)
        self.has_request_ids = bool(has_request_ids)
        self.emit_logical = bool(emit_logical)
        self.emit_scores = bool(emit_scores)
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "hist": cute.struct.Align[cute.struct.MemRange[Int32, _COARSE_BINS], 16],
            "scan": cute.struct.Align[cute.struct.MemRange[Int32, _THREADS], 16],
            "sel_idx": cute.struct.Align[cute.struct.MemRange[Int32, self.topk], 16],
            "scalars": cute.struct.Align[cute.struct.MemRange[Int32, 16], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        scores: cute.Pointer,
        seq_lens: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        ws_hist: cute.Pointer,
        ws_gt_idx: cute.Pointer,
        ws_eq_idx: cute.Pointer,
        ws_eq_key: cute.Pointer,
        ws_counters: cute.Pointer,
        out_q2k_indices: cute.Pointer,
        out_logical_indices: cute.Pointer,
        out_scores: cute.Pointer,
        out_selected_counts: cute.Pointer,
        batch_size: Int32,
        num_splits: Int32,
        max_seq_len: Int32,
        page_size: Int32,
        num_requests: Int32,
        max_pages: Int32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((Int64(1) << Int64(40),))
        self.kernel(
            cute.make_tensor(scores, flat),
            cute.make_tensor(seq_lens, flat),
            cute.make_tensor(page_table, flat),
            cute.make_tensor(request_ids, flat),
            cute.make_tensor(ws_hist, flat),
            cute.make_tensor(ws_gt_idx, flat),
            cute.make_tensor(ws_eq_idx, flat),
            cute.make_tensor(ws_eq_key, flat),
            cute.make_tensor(ws_counters, flat),
            cute.make_tensor(out_q2k_indices, flat),
            cute.make_tensor(out_logical_indices, flat),
            cute.make_tensor(out_scores, flat),
            cute.make_tensor(out_selected_counts, flat),
            num_splits,
            max_seq_len,
            page_size,
            num_requests,
            max_pages,
        ).launch(
            grid=(batch_size * num_splits, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        scores: cute.Tensor,
        seq_lens: cute.Tensor,
        page_table: cute.Tensor,
        request_ids: cute.Tensor,
        ws_hist: cute.Tensor,
        ws_gt_idx: cute.Tensor,
        ws_eq_idx: cute.Tensor,
        ws_eq_key: cute.Tensor,
        ws_counters: cute.Tensor,
        out_q2k_indices: cute.Tensor,
        out_logical_indices: cute.Tensor,
        out_scores: cute.Tensor,
        out_selected_counts: cute.Tensor,
        num_splits: Int32,
        max_seq_len: Int32,
        page_size: Int32,
        num_requests: Int32,
        max_pages: Int32,
    ):
        # Strictly wait for Phase 1 global ws_hist writes before ANY global read!
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        tid = Int32(tx)
        flat_blk = Int32(bx)
        row = flat_blk // num_splits
        split_id = flat_blk - row * num_splits
        row_score_base = Int64(row) * Int64(max_seq_len)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        hist = storage.hist.get_tensor(cute.make_layout((_COARSE_BINS,)))
        scan = storage.scan.get_tensor(cute.make_layout((_THREADS,)))
        sel_idx = storage.sel_idx.get_tensor(cute.make_layout((self.topk,)))
        scalars = storage.scalars.get_tensor(cute.make_layout((16,)))

        hist_smem = shared_ptr_to_u32(hist.iterator)
        scalars_smem = shared_ptr_to_u32(scalars.iterator)
        sel_cnt_smem = scalars_smem + Int32(4 * 4)

        raw_len = Int32(seq_lens[Int64(row)])
        safe_max = cutlass.min(max_seq_len, Int32(_MAX_SEQ_LEN))
        seq_len = cutlass.max(Int32(0), cutlass.min(raw_len, safe_max))
        chunk = Int32(
            (Int64(seq_len) + Int64(num_splits) - Int64(1)) // Int64(num_splits)
        )
        start = Int32(cutlass.min(Int64(split_id) * Int64(chunk), Int64(seq_len)))
        end = Int32(cutlass.min(Int64(start) + Int64(chunk), Int64(seq_len)))

        # Load Phase-1 coarse histogram from L2-resident ws_hist[row, 0..2047].
        ws_hist_base = Int64(row) * Int64(_COARSE_BINS)
        hist[tid] = Int32(ws_hist[ws_hist_base + Int64(tid)])
        hist[tid + Int32(_THREADS)] = Int32(
            ws_hist[ws_hist_base + Int64(tid + Int32(_THREADS))]
        )
        cute.arch.sync_threads()

        total_valid, b0, gt0, eq0 = _find_cutoff_desc_2048(
            hist, scan, scalars, tid, Int32(self.topk)
        )

        ws_gt_base = Int64(row) * Int64(self.topk)
        ws_eq_base = Int64(row) * Int64(_WS_EQ_CAP)
        ws_cnt_base = Int64(row) * Int64(4)
        gt_cnt_addr = get_ptr_as_int64(ws_counters, ws_cnt_base)
        eq_cnt_addr = get_ptr_as_int64(ws_counters, ws_cnt_base + Int64(1))
        done_cnt_addr = get_ptr_as_int64(ws_counters, ws_cnt_base + Int64(2))

        if total_valid > Int32(0) and total_valid <= Int32(self.topk):
            for idx in cutlass.range(start + tid, end, Int32(_THREADS), unroll=1):
                valid, _ = _score_to_valid_and_key32(
                    Float32(scores[row_score_base + Int64(idx)])
                )
                if valid != Int32(0):
                    pos = atomic_add_global_i32(gt_cnt_addr, Int32(1))
                    ws_gt_idx[ws_gt_base + Int64(pos)] = idx
        elif total_valid > Int32(self.topk) and eq0 <= Int32(_WS_EQ_CAP):
            for idx in cutlass.range(start + tid, end, Int32(_THREADS), unroll=1):
                valid, k32 = _score_to_valid_and_key32(
                    Float32(scores[row_score_base + Int64(idx)])
                )
                if valid != Int32(0):
                    d0 = Int32((k32 >> Uint32(21)) & Uint32(0x7FF))
                    if d0 > b0:
                        pos = atomic_add_global_i32(gt_cnt_addr, Int32(1))
                        ws_gt_idx[ws_gt_base + Int64(pos)] = idx
                    elif d0 == b0:
                        epos = atomic_add_global_i32(eq_cnt_addr, Int32(1))
                        ws_eq_idx[ws_eq_base + Int64(epos)] = idx
                        ws_eq_key[ws_eq_base + Int64(epos)] = _u32_to_i32(k32)

        # Unified release-acquire last-CTA arrival across ALL 4 branches so ws_hist
        # is never cleared while any sibling split is still reading it.
        cute.arch.sync_threads()
        if tid == Int32(0):
            prev = _atomic_add_global_acq_rel_i32(done_cnt_addr, Int32(1))
            scalars[6] = Int32(1) if prev == (num_splits - Int32(1)) else Int32(0)
        cute.arch.sync_threads()
        is_last = scalars[6]
        cute.arch.sync_threads()

        if is_last != Int32(0):
            # Self-reset workspace for this row (zero cudaMemset on CUDA-graph replay!).
            ws_hist[ws_hist_base + Int64(tid)] = Int32(0)
            ws_hist[ws_hist_base + Int64(tid + Int32(_THREADS))] = Int32(0)
            if tid < Int32(4):
                ws_counters[ws_cnt_base + Int64(tid)] = Int32(0)

            sel_count = Int32(0)
            if total_valid == Int32(0):
                sel_count = Int32(0)
            elif total_valid <= Int32(self.topk):
                if cutlass.const_expr(self.topk <= _THREADS):
                    if tid < total_valid:
                        sel_idx[tid] = Int32(ws_gt_idx[ws_gt_base + Int64(tid)])
                else:
                    if tid < total_valid:
                        sel_idx[tid] = Int32(ws_gt_idx[ws_gt_base + Int64(tid)])
                    if tid + Int32(_THREADS) < total_valid:
                        sel_idx[tid + Int32(_THREADS)] = Int32(
                            ws_gt_idx[ws_gt_base + Int64(tid + Int32(_THREADS))]
                        )
                cute.arch.sync_threads()
                sel_count = total_valid
            elif eq0 <= Int32(_WS_EQ_CAP):
                if cutlass.const_expr(self.topk <= _THREADS):
                    if tid < gt0:
                        sel_idx[tid] = Int32(ws_gt_idx[ws_gt_base + Int64(tid)])
                else:
                    if tid < gt0:
                        sel_idx[tid] = Int32(ws_gt_idx[ws_gt_base + Int64(tid)])
                    if tid + Int32(_THREADS) < gt0:
                        sel_idx[tid + Int32(_THREADS)] = Int32(
                            ws_gt_idx[ws_gt_base + Int64(tid + Int32(_THREADS))]
                        )
                if tid == Int32(0):
                    scalars[4] = gt0
                cute.arch.sync_threads()
                _refine_buffered_candidates(
                    ws_eq_key,
                    ws_eq_idx,
                    ws_eq_base,
                    eq0,
                    b0,
                    Int32(self.topk) - gt0,
                    hist,
                    hist_smem,
                    scan,
                    scalars,
                    sel_idx,
                    sel_cnt_smem,
                    tid,
                )
                sel_count = Int32(self.topk)
            else:
                _overflow_hbm_exact_select(
                    scores,
                    row_score_base,
                    seq_len,
                    b0,
                    gt0,
                    self.topk,
                    hist,
                    hist_smem,
                    scan,
                    scalars,
                    sel_idx,
                    sel_cnt_smem,
                    tid,
                )
                sel_count = Int32(self.topk)

            _sort_gather_and_emit(
                scores,
                row_score_base,
                page_table,
                request_ids,
                out_q2k_indices,
                out_logical_indices,
                out_scores,
                out_selected_counts,
                sel_idx,
                scan,
                row,
                sel_count,
                page_size,
                num_requests,
                max_pages,
                tid,
                self.topk,
                self.has_page_table,
                self.has_request_ids,
                self.emit_logical,
                self.emit_scores,
            )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Workspace, Output Allocation, Compile Cache, Validation, and Public Launcher
# =============================================================================


@dataclass
class WarpHistTopkWorkspace:
    """Reusable self-resetting device workspace for 2-phase split-N execution.

    Ownership contract:
    - Must be allocated via ``allocate_warp_hist_topk_workspace`` (or zeroed via
      ``reset_()``) before first use so ``hist`` and ``counters`` start at zero.
    - Must be exclusively owned by one in-flight call or CUDA graph at a time;
      cross-stream reuse must be event-ordered so Phase 2's self-reset completes
      before the next Phase 1 begins.
    """

    hist: torch.Tensor  # [B, 2048] int32 (zero-initialized, self-reset each step)
    gt_idx: torch.Tensor  # [B, K] int32
    eq_idx: torch.Tensor  # [B, 16384] int32
    eq_key: torch.Tensor  # [B, 16384] int32
    counters: torch.Tensor  # [B, 4] int32 (zero-initialized, self-reset each step)

    def reset_(self) -> None:
        """Zero the histogram and arrival counters (only needed outside normal self-reset)."""
        self.hist.zero_()
        self.counters.zero_()


@dataclass
class WarpHistTopkOutputs:
    """Caller-owned output tensors populated by ``fused_radix_topk_page_gather``."""

    q2k_indices: torch.Tensor  # [B, K] int32 (physical KV slots, -1 padded)
    selected_counts: torch.Tensor  # [B] int32 (number of valid emitted entries)
    logical_indices: torch.Tensor | None = None  # [B, K] int32 (ascending, -1 padded)
    scores: torch.Tensor | None = None  # [B, K] float32 (-inf padded)


def allocate_warp_hist_topk_workspace(
    batch_size: int,
    topk: int,
    *,
    device: torch.device | str,
) -> WarpHistTopkWorkspace:
    """Allocate a zero-initialized self-resetting workspace for split-N execution."""
    b = int(batch_size)
    k = int(topk)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {b}")
    if k not in SUPPORTED_TOPK:
        raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {k}")
    return WarpHistTopkWorkspace(
        hist=torch.zeros((b, _COARSE_BINS), dtype=torch.int32, device=device),
        gt_idx=torch.empty((b, k), dtype=torch.int32, device=device),
        eq_idx=torch.empty((b, _WS_EQ_CAP), dtype=torch.int32, device=device),
        eq_key=torch.empty((b, _WS_EQ_CAP), dtype=torch.int32, device=device),
        counters=torch.zeros((b, 4), dtype=torch.int32, device=device),
    )


def allocate_warp_hist_topk_outputs(
    batch_size: int,
    topk: int,
    *,
    device: torch.device | str,
    emit_logical: bool = True,
    emit_scores: bool = False,
) -> WarpHistTopkOutputs:
    """Allocate caller-owned contiguous output buffers for CUDA-graph execution."""
    b = int(batch_size)
    k = int(topk)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {b}")
    if k not in SUPPORTED_TOPK:
        raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {k}")
    return WarpHistTopkOutputs(
        q2k_indices=torch.empty((b, k), dtype=torch.int32, device=device),
        selected_counts=torch.empty((b,), dtype=torch.int32, device=device),
        logical_indices=(
            torch.empty((b, k), dtype=torch.int32, device=device)
            if emit_logical
            else None
        ),
        scores=(
            torch.empty((b, k), dtype=torch.float32, device=device)
            if emit_scores
            else None
        ),
    )


def choose_num_splits(batch_size: int, max_seq_len: int) -> int:
    """Choose optimal SM120 split-N factor (1 = single-launch, >1 = 2-phase split-N)."""
    b = int(batch_size)
    n = int(max_seq_len)
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {b}")
    if n <= 32768 or (b >= 32 and n <= 262144):
        return 1
    # Target ~128 active CTAs on SM120 (188 SMs) with at least 16k tokens per split.
    # Keep at least 2 splits for N > 262,144 so large batches retain the 16,384-entry
    # workspace cutoff buffer (_WS_EQ_CAP) instead of overflowing 3,072-entry SMEM.
    max_by_n = max(1, n // 16384)
    max_by_sms = max(2 if n > 262144 else 1, 128 // b)
    return min(_MAX_SPLITS, 32, max_by_n, max_by_sms)


def _pointer(tensor: torch.Tensor):
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError("raw device pointer operand must not have lazy neg/conj flags")
    if not tensor.is_contiguous():
        raise ValueError("raw device pointer operand must be contiguous")
    return make_ptr(
        _DTYPES[tensor.dtype],
        int(tensor.data_ptr()),
        cute.AddressSpace.gmem,
        assumed_align=tensor.element_size(),
    )


def _opt_pointer(tensor: torch.Tensor | None, default_dtype: torch.dtype):
    if tensor is None:
        return make_ptr(
            _DTYPES[default_dtype],
            16,
            cute.AddressSpace.gmem,
            assumed_align=default_dtype.itemsize,
        )
    return _pointer(tensor)


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    return start, start + nbytes


def _check_no_overlap(
    write_tensors: tuple[tuple[str, torch.Tensor], ...],
    other_tensors: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    """Reject destructive aliasing between written buffers and inputs/other outputs."""
    write_ranges = [(name, *_tensor_byte_range(t)) for name, t in write_tensors]
    for i, (name_a, sa, ea) in enumerate(write_ranges):
        if sa == ea:
            continue
        for name_b, sb, eb in write_ranges[i + 1 :]:
            if sb == eb:
                continue
            if sa < eb and sb < ea:
                raise ValueError(
                    f"warp_hist_topk_dsa written buffers {name_a!r} and {name_b!r} must not overlap"
                )
        for name_o, so, eo in ((n, *_tensor_byte_range(t)) for n, t in other_tensors):
            if so == eo:
                continue
            if sa < eo and so < ea:
                raise ValueError(
                    f"warp_hist_topk_dsa written buffer {name_a!r} must not overlap input {name_o!r}"
                )


def _require_tensor(
    t: torch.Tensor,
    name: str,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must reside on {device}, got {t.device}")
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.is_neg() or t.is_conj():
        raise ValueError(f"{name} must not have lazy neg/conj metadata flags")


def _forbid_cold_compile_during_capture(ordinal: int, target: str) -> None:
    if torch.cuda.is_available():
        with torch.cuda.device(ordinal):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"cold compilation of {target} is forbidden during CUDA stream capture; "
                    "warm or call compile_warp_hist_topk_dsa() before capture"
                )


@program_cache
def _compile_single_cached(
    ordinal: int,
    topk: int,
    score_dtype: ScoreDtypeName,
    has_page_table: bool,
    has_request_ids: bool,
    emit_logical: bool,
    emit_scores: bool,
    use_pdl: bool,
):
    key = (
        int(topk),
        str(score_dtype),
        bool(has_page_table),
        bool(has_request_ids),
        bool(emit_logical),
        bool(emit_scores),
        bool(use_pdl),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target="attention.warp_hist_topk_dsa.single",
        cache_key=key,
    )
    _forbid_cold_compile_during_capture(ordinal, "attention.warp_hist_topk_dsa.single")
    kernel = WarpHistTopkDsaSingleKernel(
        topk=topk,
        score_dtype=score_dtype,
        has_page_table=has_page_table,
        has_request_ids=has_request_ids,
        emit_logical=emit_logical,
        emit_scores=emit_scores,
        use_pdl=use_pdl,
    )
    score_torch_dtype = getattr(torch, score_dtype)
    ptr_dtypes = (
        score_torch_dtype,  # scores
        torch.int32,  # seq_lens
        torch.int32,  # page_table
        torch.int32,  # request_ids
        torch.int32,  # out_q2k_indices
        torch.int32,  # out_logical_indices
        torch.float32,  # out_scores
        torch.int32,  # out_selected_counts
    )
    fake = tuple(
        make_ptr(_DTYPES[dt], 16, cute.AddressSpace.gmem, assumed_align=dt.itemsize)
        for dt in ptr_dtypes
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int32(4096),
            Int32(64),
            Int32(1),
            Int32(64),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.warp_hist_topk_dsa.single", _COMPILE_VERSION, key
            ),
        )

    required_flags = (
        True,  # scores
        True,  # seq_lens
        bool(has_page_table),  # page_table
        bool(has_page_table and has_request_ids),  # request_ids
        True,  # out_q2k_indices
        bool(emit_logical),  # out_logical_indices
        bool(emit_scores),  # out_scores
        True,  # out_selected_counts
    )
    arg_names = (
        "scores",
        "seq_lens",
        "page_table",
        "request_ids",
        "out_q2k_indices",
        "out_logical_indices",
        "out_scores",
        "out_selected_counts",
    )

    def run(
        *tensors: torch.Tensor | None,
        batch_size: int,
        max_seq_len: int,
        page_size: int,
        num_requests: int,
        max_pages: int,
    ) -> None:
        if len(tensors) != len(ptr_dtypes):
            raise ValueError(
                f"expected {len(ptr_dtypes)} tensor arguments, got {len(tensors)}"
            )
        ptrs = []
        for t, dt, req, name in zip(tensors, ptr_dtypes, required_flags, arg_names):
            if req:
                if t is None:
                    raise ValueError(
                        f"{name} is required for this compiled warp_hist_topk_dsa specialization"
                    )
                ptrs.append(_pointer(t))
            else:
                ptrs.append(_opt_pointer(None, dt))
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    *ptrs,
                    Int32(batch_size),
                    Int32(max_seq_len),
                    Int32(page_size),
                    Int32(num_requests),
                    Int32(max_pages),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@program_cache
def _compile_split_phase1_cached(
    ordinal: int,
    score_dtype: ScoreDtypeName,
    use_pdl: bool,
):
    key = (str(score_dtype), bool(use_pdl))
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target="attention.warp_hist_topk_dsa.split_phase1",
        cache_key=key,
    )
    _forbid_cold_compile_during_capture(
        ordinal, "attention.warp_hist_topk_dsa.split_phase1"
    )
    kernel = SplitCoarseHistKernel(score_dtype=score_dtype, use_pdl=use_pdl)
    score_torch_dtype = getattr(torch, score_dtype)
    ptr_dtypes = (score_torch_dtype, torch.int32, torch.int32)
    fake = tuple(
        make_ptr(_DTYPES[dt], 16, cute.AddressSpace.gmem, assumed_align=dt.itemsize)
        for dt in ptr_dtypes
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int32(4),
            Int32(65536),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.warp_hist_topk_dsa.split_phase1", _COMPILE_VERSION, key
            ),
        )

    def run(
        scores: torch.Tensor,
        seq_lens: torch.Tensor,
        ws_hist: torch.Tensor,
        *,
        batch_size: int,
        num_splits: int,
        max_seq_len: int,
    ) -> None:
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    _pointer(scores),
                    _pointer(seq_lens),
                    _pointer(ws_hist),
                    Int32(batch_size),
                    Int32(num_splits),
                    Int32(max_seq_len),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@program_cache
def _compile_split_phase2_cached(
    ordinal: int,
    topk: int,
    score_dtype: ScoreDtypeName,
    has_page_table: bool,
    has_request_ids: bool,
    emit_logical: bool,
    emit_scores: bool,
    use_pdl: bool,
):
    key = (
        int(topk),
        str(score_dtype),
        bool(has_page_table),
        bool(has_request_ids),
        bool(emit_logical),
        bool(emit_scores),
        bool(use_pdl),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target="attention.warp_hist_topk_dsa.split_phase2",
        cache_key=key,
    )
    _forbid_cold_compile_during_capture(
        ordinal, "attention.warp_hist_topk_dsa.split_phase2"
    )
    kernel = SplitFilterAndGatherKernel(
        topk=topk,
        score_dtype=score_dtype,
        has_page_table=has_page_table,
        has_request_ids=has_request_ids,
        emit_logical=emit_logical,
        emit_scores=emit_scores,
        use_pdl=use_pdl,
    )
    score_torch_dtype = getattr(torch, score_dtype)
    ptr_dtypes = (
        score_torch_dtype,  # scores
        torch.int32,  # seq_lens
        torch.int32,  # page_table
        torch.int32,  # request_ids
        torch.int32,  # ws_hist
        torch.int32,  # ws_gt_idx
        torch.int32,  # ws_eq_idx
        torch.int32,  # ws_eq_key
        torch.int32,  # ws_counters
        torch.int32,  # out_q2k_indices
        torch.int32,  # out_logical_indices
        torch.float32,  # out_scores
        torch.int32,  # out_selected_counts
    )
    fake = tuple(
        make_ptr(_DTYPES[dt], 16, cute.AddressSpace.gmem, assumed_align=dt.itemsize)
        for dt in ptr_dtypes
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int32(4),
            Int32(65536),
            Int32(64),
            Int32(1),
            Int32(1024),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.warp_hist_topk_dsa.split_phase2", _COMPILE_VERSION, key
            ),
        )

    required_flags = (
        True,  # scores
        True,  # seq_lens
        bool(has_page_table),  # page_table
        bool(has_page_table and has_request_ids),  # request_ids
        True,  # ws_hist
        True,  # ws_gt_idx
        True,  # ws_eq_idx
        True,  # ws_eq_key
        True,  # ws_counters
        True,  # out_q2k_indices
        bool(emit_logical),  # out_logical_indices
        bool(emit_scores),  # out_scores
        True,  # out_selected_counts
    )
    arg_names = (
        "scores",
        "seq_lens",
        "page_table",
        "request_ids",
        "ws_hist",
        "ws_gt_idx",
        "ws_eq_idx",
        "ws_eq_key",
        "ws_counters",
        "out_q2k_indices",
        "out_logical_indices",
        "out_scores",
        "out_selected_counts",
    )

    def run(
        *tensors: torch.Tensor | None,
        batch_size: int,
        num_splits: int,
        max_seq_len: int,
        page_size: int,
        num_requests: int,
        max_pages: int,
    ) -> None:
        if len(tensors) != len(ptr_dtypes):
            raise ValueError(
                f"expected {len(ptr_dtypes)} tensor arguments, got {len(tensors)}"
            )
        ptrs = []
        for t, dt, req, name in zip(tensors, ptr_dtypes, required_flags, arg_names):
            if req:
                if t is None:
                    raise ValueError(
                        f"{name} is required for this compiled warp_hist_topk_dsa specialization"
                    )
                ptrs.append(_pointer(t))
            else:
                ptrs.append(_opt_pointer(None, dt))
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    *ptrs,
                    Int32(batch_size),
                    Int32(num_splits),
                    Int32(max_seq_len),
                    Int32(page_size),
                    Int32(num_requests),
                    Int32(max_pages),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@dataclass(frozen=True)
class PreparedWarpHistTopk:
    """Validated pre-compiled handle returned by ``compile_warp_hist_topk_dsa``."""

    ordinal: int
    topk: int
    score_dtype: ScoreDtypeName
    has_page_table: bool
    has_request_ids: bool
    emit_logical: bool
    emit_scores: bool
    split_mode: bool
    use_pdl: bool
    _compiled: object

    @property
    def __b12x_dependencies__(self):
        if self.split_mode:
            p1, p2 = self._compiled  # type: ignore[misc]
            return (p1, p2)
        return (self._compiled,)

    @property
    def __b12x_programs__(self):
        if self.split_mode:
            p1, p2 = self._compiled  # type: ignore[misc]
            return (
                *getattr(p1, "__b12x_programs__", ()),
                *getattr(p2, "__b12x_programs__", ()),
            )
        return getattr(self._compiled, "__b12x_programs__", ())

    def run(
        self,
        scores: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        page_table: torch.Tensor | None = None,
        page_size: int = 64,
        request_ids: torch.Tensor | None = None,
        outputs: WarpHistTopkOutputs | None = None,
        workspace: WarpHistTopkWorkspace | None = None,
        num_splits: int | None = None,
    ) -> WarpHistTopkOutputs:
        """Execute this prepared specialization with full shape/dtype/device/overlap checks."""
        if scores.ndim != 2:
            raise ValueError(f"scores must be 2D [B, N], got {tuple(scores.shape)}")
        expected_dtype = getattr(torch, self.score_dtype)
        if scores.dtype != expected_dtype:
            raise ValueError(
                f"scores dtype {scores.dtype} does not match prepared {expected_dtype}"
            )
        if scores.device != torch.device("cuda", self.ordinal):
            raise ValueError(
                f"scores device {scores.device} does not match prepared cuda:{self.ordinal}"
            )
        if (page_table is not None) != self.has_page_table:
            raise ValueError(
                f"page_table presence ({page_table is not None}) does not match "
                f"prepared has_page_table={self.has_page_table}"
            )
        if (request_ids is not None) != self.has_request_ids:
            raise ValueError(
                f"request_ids presence ({request_ids is not None}) does not match "
                f"prepared has_request_ids={self.has_request_ids}"
            )
        if not self.split_mode:
            if num_splits is not None and int(num_splits) != 1:
                raise ValueError(
                    f"single-launch prepared handle requires num_splits=1, got {num_splits}"
                )
            resolved_splits = 1
        else:
            if int(scores.shape[1]) == 0:
                raise ValueError(
                    "split-mode prepared handle requires max_seq_len >= 1; "
                    "use single-launch handle for max_seq_len == 0"
                )
            if num_splits is None:
                resolved_splits = max(
                    2, choose_num_splits(int(scores.shape[0]), int(scores.shape[1]))
                )
            else:
                resolved_splits = int(num_splits)
                if resolved_splits < 2:
                    raise ValueError(
                        f"split-mode prepared handle requires num_splits >= 2, got {resolved_splits}"
                    )
        return _launch_warp_hist_topk_dsa(
            scores,
            seq_lens,
            topk=self.topk,
            page_table=page_table,
            page_size=page_size,
            request_ids=request_ids,
            emit_logical=self.emit_logical,
            emit_scores=self.emit_scores,
            outputs=outputs,
            workspace=workspace,
            num_splits=resolved_splits,
            use_pdl=self.use_pdl,
            compiled=self._compiled,
        )


def compile_warp_hist_topk_dsa(
    ordinal: int,
    topk: int,
    *,
    score_dtype: ScoreDtypeName = "float32",
    has_page_table: bool = True,
    has_request_ids: bool = False,
    emit_logical: bool = True,
    emit_scores: bool = False,
    split_mode: bool = False,
    use_pdl: bool | None = None,
) -> PreparedWarpHistTopk:
    """Compile or fetch a validated SM120 single-launch or 2-phase split-N handle."""
    if has_request_ids and not has_page_table:
        raise ValueError("has_request_ids=True requires has_page_table=True")
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_WARP_HIST_TOPK_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    if not split_mode:
        compiled: object = _compile_single_cached(
            int(ordinal),
            int(topk),
            str(score_dtype),  # type: ignore[arg-type]
            bool(has_page_table),
            bool(has_request_ids),
            bool(emit_logical),
            bool(emit_scores),
            bool(resolved_pdl),
        )
    else:
        p1 = _compile_split_phase1_cached(
            int(ordinal),
            str(score_dtype),  # type: ignore[arg-type]
            bool(resolved_pdl),
        )
        p2 = _compile_split_phase2_cached(
            int(ordinal),
            int(topk),
            str(score_dtype),  # type: ignore[arg-type]
            bool(has_page_table),
            bool(has_request_ids),
            bool(emit_logical),
            bool(emit_scores),
            bool(resolved_pdl),
        )
        compiled = (p1, p2)
    return PreparedWarpHistTopk(
        ordinal=int(ordinal),
        topk=int(topk),
        score_dtype=str(score_dtype),  # type: ignore[arg-type]
        has_page_table=bool(has_page_table),
        has_request_ids=bool(has_request_ids),
        emit_logical=bool(emit_logical),
        emit_scores=bool(emit_scores),
        split_mode=bool(split_mode),
        use_pdl=bool(resolved_pdl),
        _compiled=compiled,
    )


def fused_radix_topk_page_gather(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int = 2048,
    page_table: torch.Tensor | None = None,
    page_size: int = 64,
    request_ids: torch.Tensor | None = None,
    emit_logical: bool = True,
    emit_scores: bool = False,
    outputs: WarpHistTopkOutputs | None = None,
    workspace: WarpHistTopkWorkspace | None = None,
    num_splits: int | None = None,
    use_pdl: bool | None = None,
) -> WarpHistTopkOutputs:
    """Run SM120 fused radix-histogram top-K, ascending sort, and physical page gather.

    CUDA-graph safe with zero host sync and zero dynamic allocation once
    ``outputs`` (and, for ``num_splits > 1``, an exclusively-owned zero-initialized
    ``workspace``) are preallocated and the exact specialization is warmed/compiled
    before stream capture.
    """
    return _launch_warp_hist_topk_dsa(
        scores,
        seq_lens,
        topk=topk,
        page_table=page_table,
        page_size=page_size,
        request_ids=request_ids,
        emit_logical=emit_logical,
        emit_scores=emit_scores,
        outputs=outputs,
        workspace=workspace,
        num_splits=num_splits,
        use_pdl=use_pdl,
        compiled=None,
    )


def _launch_warp_hist_topk_dsa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int = 2048,
    page_table: torch.Tensor | None = None,
    page_size: int = 64,
    request_ids: torch.Tensor | None = None,
    emit_logical: bool = True,
    emit_scores: bool = False,
    outputs: WarpHistTopkOutputs | None = None,
    workspace: WarpHistTopkWorkspace | None = None,
    num_splits: int | None = None,
    use_pdl: bool | None = None,
    compiled: object | None = None,
) -> WarpHistTopkOutputs:
    """Run SM120 fused radix-histogram top-K, ascending sort, and physical page gather.

    CUDA-graph safe with zero host sync and zero dynamic allocation once
    ``outputs`` (and, for ``num_splits > 1``, an exclusively-owned zero-initialized
    ``workspace``) are preallocated and the exact specialization is warmed/compiled
    before stream capture.
    """
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D [B, N], got {tuple(scores.shape)}")
    batch_size, max_seq_len = (int(x) for x in scores.shape)
    if not 1 <= batch_size <= _MAX_INT32:
        raise ValueError(f"batch_size must be in [1, {_MAX_INT32}], got {batch_size}")
    if not 0 <= max_seq_len <= _MAX_SEQ_LEN:
        raise ValueError(
            f"max_seq_len must be in [0, {_MAX_SEQ_LEN}], got {max_seq_len}"
        )
    if int(topk) not in SUPPORTED_TOPK:
        raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {topk}")
    if not 1 <= int(page_size) <= _MAX_INT32:
        raise ValueError(f"page_size must be in [1, {_MAX_INT32}], got {page_size}")

    device = scores.device
    if device.type != "cuda":
        raise ValueError(
            f"fused_radix_topk_page_gather requires CUDA tensors, got {device}"
        )
    ordinal = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    device = torch.device("cuda", ordinal)

    _require_tensor(
        scores,
        "scores",
        (batch_size, max_seq_len),
        (torch.float32, torch.float16, torch.bfloat16),
        device,
    )
    _require_tensor(seq_lens, "seq_lens", (batch_size,), (torch.int32,), device)

    has_page_table = page_table is not None
    has_request_ids = request_ids is not None
    if has_request_ids and not has_page_table:
        raise ValueError("request_ids requires page_table to be provided")

    if has_page_table:
        assert page_table is not None
        if page_table.ndim != 2:
            raise ValueError(
                f"page_table must be 2D [R, max_pages], got {tuple(page_table.shape)}"
            )
        num_requests, max_pages = (int(x) for x in page_table.shape)
        if not 1 <= num_requests <= _MAX_INT32 or not 0 <= max_pages <= _MAX_INT32:
            raise ValueError(f"invalid page_table shape {tuple(page_table.shape)}")
        if not has_request_ids and num_requests < batch_size:
            raise ValueError(
                f"page_table rows ({num_requests}) must be >= batch_size ({batch_size}) "
                "when request_ids is None"
            )
        _require_tensor(
            page_table,
            "page_table",
            (num_requests, max_pages),
            (torch.int32,),
            device,
        )
    else:
        num_requests = batch_size
        max_pages = 0

    if has_request_ids:
        assert request_ids is not None
        _require_tensor(
            request_ids, "request_ids", (batch_size,), (torch.int32,), device
        )

    if outputs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "outputs must be preallocated when calling fused_radix_topk_page_gather "
                "during CUDA stream capture"
            )
        outputs = allocate_warp_hist_topk_outputs(
            batch_size,
            topk,
            device=device,
            emit_logical=emit_logical,
            emit_scores=emit_scores,
        )
    else:
        _require_tensor(
            outputs.q2k_indices,
            "outputs.q2k_indices",
            (batch_size, topk),
            (torch.int32,),
            device,
        )
        _require_tensor(
            outputs.selected_counts,
            "outputs.selected_counts",
            (batch_size,),
            (torch.int32,),
            device,
        )
        if emit_logical:
            if outputs.logical_indices is None:
                raise ValueError(
                    "outputs.logical_indices must be provided when emit_logical=True"
                )
            _require_tensor(
                outputs.logical_indices,
                "outputs.logical_indices",
                (batch_size, topk),
                (torch.int32,),
                device,
            )
        if emit_scores:
            if outputs.scores is None:
                raise ValueError(
                    "outputs.scores must be provided when emit_scores=True"
                )
            _require_tensor(
                outputs.scores,
                "outputs.scores",
                (batch_size, topk),
                (torch.float32,),
                device,
            )

    pt_arg: torch.Tensor | None = page_table if has_page_table else None
    req_arg: torch.Tensor | None = request_ids if has_request_ids else None
    out_log_arg: torch.Tensor | None = outputs.logical_indices if emit_logical else None
    out_sc_arg: torch.Tensor | None = outputs.scores if emit_scores else None

    resolved_splits = (
        choose_num_splits(batch_size, max_seq_len)
        if num_splits is None
        else int(num_splits)
    )
    if not 1 <= resolved_splits <= _MAX_SPLITS:
        raise ValueError(
            f"num_splits must be in [1, {_MAX_SPLITS}], got {resolved_splits}"
        )
    # Collapse to single launch when N is small (no work to split cleanly).
    if max_seq_len == 0:
        resolved_splits = 1
    if resolved_splits > 1 and batch_size * resolved_splits > _MAX_INT32:
        raise ValueError(
            f"batch_size * num_splits ({batch_size * resolved_splits}) exceeds int32 grid limit"
        )

    write_list: list[tuple[str, torch.Tensor]] = [
        ("outputs.q2k_indices", outputs.q2k_indices),
        ("outputs.selected_counts", outputs.selected_counts),
    ]
    if emit_logical and outputs.logical_indices is not None:
        write_list.append(("outputs.logical_indices", outputs.logical_indices))
    if emit_scores and outputs.scores is not None:
        write_list.append(("outputs.scores", outputs.scores))

    readonly_list: list[tuple[str, torch.Tensor]] = [
        ("scores", scores),
        ("seq_lens", seq_lens),
    ]
    if has_page_table and page_table is not None:
        readonly_list.append(("page_table", page_table))
    if has_request_ids and request_ids is not None:
        readonly_list.append(("request_ids", request_ids))

    score_dtype_name: ScoreDtypeName = (
        "float32"
        if scores.dtype == torch.float32
        else "float16"
        if scores.dtype == torch.float16
        else "bfloat16"
    )

    if resolved_splits == 1:
        _check_no_overlap(tuple(write_list), tuple(readonly_list))
        if compiled is not None:
            fn = compiled
        else:
            prepared = compile_warp_hist_topk_dsa(
                ordinal,
                topk,
                score_dtype=score_dtype_name,
                has_page_table=has_page_table,
                has_request_ids=has_request_ids,
                emit_logical=emit_logical,
                emit_scores=emit_scores,
                split_mode=False,
                use_pdl=use_pdl,
            )
            fn = prepared._compiled
        fn(  # type: ignore[operator]
            scores,
            seq_lens,
            pt_arg,
            req_arg,
            outputs.q2k_indices,
            out_log_arg,
            out_sc_arg,
            outputs.selected_counts,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            page_size=int(page_size),
            num_requests=num_requests,
            max_pages=max_pages,
        )
        return outputs

    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "workspace must be preallocated when calling split-mode "
                "fused_radix_topk_page_gather during CUDA stream capture"
            )
        workspace = allocate_warp_hist_topk_workspace(batch_size, topk, device=device)
    else:
        if not isinstance(workspace, WarpHistTopkWorkspace):
            raise TypeError(
                f"workspace must be a WarpHistTopkWorkspace, got {type(workspace).__name__}"
            )
        _require_tensor(
            workspace.hist,
            "workspace.hist",
            (batch_size, _COARSE_BINS),
            (torch.int32,),
            device,
        )
        _require_tensor(
            workspace.gt_idx,
            "workspace.gt_idx",
            (batch_size, topk),
            (torch.int32,),
            device,
        )
        _require_tensor(
            workspace.eq_idx,
            "workspace.eq_idx",
            (batch_size, _WS_EQ_CAP),
            (torch.int32,),
            device,
        )
        _require_tensor(
            workspace.eq_key,
            "workspace.eq_key",
            (batch_size, _WS_EQ_CAP),
            (torch.int32,),
            device,
        )
        _require_tensor(
            workspace.counters,
            "workspace.counters",
            (batch_size, 4),
            (torch.int32,),
            device,
        )

    write_list.extend(
        [
            ("workspace.hist", workspace.hist),
            ("workspace.gt_idx", workspace.gt_idx),
            ("workspace.eq_idx", workspace.eq_idx),
            ("workspace.eq_key", workspace.eq_key),
            ("workspace.counters", workspace.counters),
        ]
    )
    _check_no_overlap(tuple(write_list), tuple(readonly_list))

    if compiled is not None:
        p1, p2 = compiled  # type: ignore[misc]
    else:
        prepared_split = compile_warp_hist_topk_dsa(
            ordinal,
            topk,
            score_dtype=score_dtype_name,
            has_page_table=has_page_table,
            has_request_ids=has_request_ids,
            emit_logical=emit_logical,
            emit_scores=emit_scores,
            split_mode=True,
            use_pdl=use_pdl,
        )
        p1, p2 = prepared_split._compiled  # type: ignore[misc]
    p1(
        scores,
        seq_lens,
        workspace.hist,
        batch_size=batch_size,
        num_splits=resolved_splits,
        max_seq_len=max_seq_len,
    )
    p2(
        scores,
        seq_lens,
        pt_arg,
        req_arg,
        workspace.hist,
        workspace.gt_idx,
        workspace.eq_idx,
        workspace.eq_key,
        workspace.counters,
        outputs.q2k_indices,
        out_log_arg,
        out_sc_arg,
        outputs.selected_counts,
        batch_size=batch_size,
        num_splits=resolved_splits,
        max_seq_len=max_seq_len,
        page_size=int(page_size),
        num_requests=num_requests,
        max_pages=max_pages,
    )
    return outputs


# =============================================================================
# Independent CPU / PyTorch Bit-Exact Reference Oracle
# =============================================================================


def score_to_order_key_u32_cpu(val: float) -> tuple[bool, int]:
    """Pure-Python/PyTorch exact mirror of ``_score_to_valid_and_key32``."""
    t = torch.tensor(float(val), dtype=torch.float32)
    bits = int(t.view(torch.int32).item()) & 0xFFFFFFFF
    abs_bits = bits & 0x7FFFFFFF
    if abs_bits > 0x7F800000 or bits == 0xFF800000:
        return False, 0
    canon = 0 if bits == 0x80000000 else bits
    if canon & 0x80000000:
        return True, canon ^ 0xFFFFFFFF
    return True, canon | 0x80000000


def warp_hist_topk_dsa_reference(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int = 2048,
    page_table: torch.Tensor | None = None,
    page_size: int = 64,
    request_ids: torch.Tensor | None = None,
    emit_logical: bool = True,
    emit_scores: bool = False,
) -> WarpHistTopkOutputs:
    """Bit-exact CPU reference oracle for ``fused_radix_topk_page_gather``."""
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2D [B, N], got {tuple(scores.shape)}")
    batch_size, max_seq_len = (int(x) for x in scores.shape)
    if not 1 <= batch_size <= _MAX_INT32:
        raise ValueError(f"batch_size must be in [1, {_MAX_INT32}], got {batch_size}")
    if not 0 <= max_seq_len <= _MAX_SEQ_LEN:
        raise ValueError(
            f"max_seq_len must be in [0, {_MAX_SEQ_LEN}], got {max_seq_len}"
        )
    if int(topk) not in SUPPORTED_TOPK:
        raise ValueError(f"topk must be in {SUPPORTED_TOPK}, got {topk}")
    if not 1 <= int(page_size) <= _MAX_INT32:
        raise ValueError(f"page_size must be in [1, {_MAX_INT32}], got {page_size}")

    sc_cpu = scores.detach().cpu().float()
    lens_cpu = seq_lens.detach().cpu().to(torch.int32)
    pt_cpu = (
        page_table.detach().cpu().to(torch.int32) if page_table is not None else None
    )
    req_cpu = (
        request_ids.detach().cpu().to(torch.int32) if request_ids is not None else None
    )

    outs = allocate_warp_hist_topk_outputs(
        batch_size,
        topk,
        device="cpu",
        emit_logical=emit_logical,
        emit_scores=emit_scores,
    )
    outs.q2k_indices.fill_(-1)
    outs.selected_counts.zero_()
    if outs.logical_indices is not None:
        outs.logical_indices.fill_(-1)
    if outs.scores is not None:
        outs.scores.fill_(float("-inf"))

    num_requests = int(pt_cpu.shape[0]) if pt_cpu is not None else batch_size
    max_pages = int(pt_cpu.shape[1]) if pt_cpu is not None else 0
    ps = int(page_size)

    for row in range(batch_size):
        sl = max(0, min(int(lens_cpu[row].item()), max_seq_len))
        if sl == 0:
            continue
        row_scores = sc_cpu[row, :sl]
        # Mask NaN and -inf; canonicalize -0.0 -> +0.0.
        valid_mask = (~torch.isnan(row_scores)) & (row_scores != float("-inf"))
        valid_positions = torch.nonzero(valid_mask, as_tuple=False).flatten()
        valid_count = int(valid_positions.numel())
        if valid_count == 0:
            continue
        if valid_count <= topk:
            chosen_logical = valid_positions.to(torch.int32)
        else:
            valid_vals = row_scores[valid_positions]
            # Exact deterministic tie-breaking (lower token_idx wins):
            # sort (-score, +token_idx) via stable two-key sort or uint64 key
            # combining order-preserving u32 score (descending) and inverted index.
            bits = valid_vals.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            canon = torch.where(bits == 0x80000000, torch.zeros_like(bits), bits)
            key32 = torch.where(
                (canon & 0x80000000) != 0,
                canon ^ 0xFFFFFFFF,
                canon | 0x80000000,
            )
            # Combine (key32 desc, pos asc) -> sort by (-key32, pos) using torch.sort stability.
            # Since valid_positions is already strictly ascending, stable descending sort on
            # key32 preserves ascending token index on ALL ties!
            order = torch.argsort(key32, descending=True, stable=True)[:topk]
            chosen_logical = valid_positions[order].to(torch.int32)
            chosen_logical, _ = torch.sort(chosen_logical, descending=False)

        req = (
            int(req_cpu[row].item())
            if (pt_cpu is not None and req_cpu is not None)
            else row
        )
        req_ok = 0 <= req < num_requests
        emitted_phys: list[int] = []
        emitted_log: list[int] = []
        emitted_sc: list[float] = []
        for lpos_i in chosen_logical.tolist():
            if pt_cpu is not None:
                pcol = lpos_i // ps
                poff = lpos_i - pcol * ps
                if req_ok and 0 <= pcol < max_pages:
                    pp = int(pt_cpu[req, pcol].item())
                    if pp >= 0 and pp * ps + poff <= 0x7FFFFFFF:
                        emitted_phys.append(pp * ps + poff)
                        emitted_log.append(lpos_i)
                        emitted_sc.append(float(row_scores[lpos_i].item()))
            else:
                emitted_phys.append(lpos_i)
                emitted_log.append(lpos_i)
                emitted_sc.append(float(row_scores[lpos_i].item()))

        cnt = len(emitted_phys)
        outs.selected_counts[row] = cnt
        if cnt > 0:
            outs.q2k_indices[row, :cnt] = torch.tensor(emitted_phys, dtype=torch.int32)
            if outs.logical_indices is not None:
                outs.logical_indices[row, :cnt] = torch.tensor(
                    emitted_log, dtype=torch.int32
                )
            if outs.scores is not None:
                outs.scores[row, :cnt] = torch.tensor(emitted_sc, dtype=torch.float32)

    return outs


__all__ = [
    "PreparedWarpHistTopk",
    "SUPPORTED_SCORE_DTYPES",
    "SUPPORTED_TOPK",
    "ScoreDtypeName",
    "SplitCoarseHistKernel",
    "SplitFilterAndGatherKernel",
    "WarpHistTopkDsaSingleKernel",
    "WarpHistTopkOutputs",
    "WarpHistTopkWorkspace",
    "allocate_warp_hist_topk_outputs",
    "allocate_warp_hist_topk_workspace",
    "choose_num_splits",
    "compile_warp_hist_topk_dsa",
    "fused_radix_topk_page_gather",
    "score_to_order_key_u32_cpu",
    "warp_hist_topk_dsa_reference",
]
