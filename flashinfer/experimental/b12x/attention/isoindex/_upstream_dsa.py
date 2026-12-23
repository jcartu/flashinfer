# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne / repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
#
# Vendored drop-in from https://github.com/repne/isoindex (commit 0d1c233, Apache-2.0).
# Minimal [b12x-integration] patch: relative import from ._upstream_qsa.

"""
IsoIndex-DSA: Parameterized Pure-CuTeDSL Multi-Head Signed/Weighted Bit-Plane Indexer
for DeepSeek-V3.2 DSA (H_I=64, r=1, K=2048, signed weights_proj) and General QSA/DSA.

Leaves all 6 shipped Qwen4 decode kernels in `isoindex_cutedsl.py` 100% untouched & bit-exact.

Key architectural extensions over Qwen4 QSA (H_I=4, r=4, K=512, w_h=1/sqrt(128)):
  1. Parameterized H_IDX in {4, 16, 32, 64}, GROUP_SIZE in {1, 4}, BUDGET_GROUPS in {512, 2048}.
  2. Exact signed head-weight folding (avoiding w^4 double-weighting):
       q_folded[h] = |w_h| * q_tilde[h], b_folded[h] = |w_h| * b_h, sgn_h = sgn(w_h).
  3. Parallelized (H_IDX, B) Prep + Factored Tensor-Core FP8-MMA Stein variance for H_IDX >= 32:
       e2^2 * ||sum_h (sgn_h * Phi(t_h)) * q_folded[h]||_2^2  (O(H_I * D) via mma_m16n8k32_f32_e4m3)
     and exact FP32 signed Gram-Stein for H_IDX <= 16.
  4. Symmetric 1024-bin signed log-linear IEEE-754 histogram (bins 0..511 negative,
     512..1023 non-negative, 32 bins/octave across +- [2^-6, 992.0)) + 128-bit vec4 Filter +
     FP8-MMA Tensor-Core Refine for H_IDX >= 32 + order-preserving IEEE-754 sign-flip radix Top-K.
"""
from __future__ import annotations

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from . import _upstream_qsa as ii
from ._upstream_qsa import (
    ALPHA_2B,
    DERIVED_E2_RATIO,
    HIST_BINS,
    PAGE_SIZE_GROUPS,
    IsoIndexGauge,
    IsoIndexPagedPool,
    _get_sm_count,
    _ptr,
    atomic_add_global_i32,
    ballot_sync_all,
    cvt_f32x2_to_e4m3x2_u32,
    f32_to_hist_bin,
    f32_to_raw_bits,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    hist_bin_to_f32_hi,
    hist_bin_to_f32_lo,
    ld_global_cs_u32,
    ld_global_v4_u32,
    mma_m16n8k32_f32_e4m3,
    pack_f32x2_to_half2,
    popc_u32,
    rcp_approx_ftz,
    red_add_global_i32,
    red_add_shared_i32,
    smem_ptr_to_u32,
    sqrt_approx_ftz,
    u32_as_f32,
    unpack_2bx4_to_fp8x4,
    unpack_half2_to_f32x2,
)
from b12x._lib.intrinsics.atomics import ld_shared_v4_f32
from b12x._lib.utils.device import current_cuda_stream


@dsl_user_op
def ld_global_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_shared_v4_u32(smem_addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )

# Signed symmetric 1024-bin log-linear histogram:
#   bins 0..511 negative, bins 512..1023 non-negative
#   32 bins/octave across +- [2^-6 = 0.015625, 992.0), SHIFT=18 -> 5 mantissa bits (exact in FP16!)
SIGNED_HIST_BASE_BITS = 0x3C800000
SIGNED_HIST_SHIFT = 18


@dsl_user_op
def mma_m16n8k32_f16_e4m3(
    d01: Uint32,
    d23: Uint32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Full-rate SM120 FP8 E4M3 warp MMA m16n8k32 with packed f16x2 accumulators (2x TC rate on SM120)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Uint32(d01).ir_value(loc=loc, ip=ip),
            Uint32(d23).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
        {$0, $1},
        {$2, $3, $4, $5},
        {$6, $7},
        {$0, $1};
        """,
        "=r,=r,r,r,r,r,r,r,0,1",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r01 = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    r23 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    return Uint32(r01), Uint32(r23)


@cute.jit
def fast_bachelier_zerosfu(mu: Float32, sig: Float32, inv_sig: Float32):
    """
    Ultra-lean branchless ZERO-SFU 2-term polynomial Bachelier moments & kink variance
    on t = max(1 - 0.28*|mu|/sig, 0):
      m   = max(mu, 0) + sig * E(u)   (max err 3.4e-3)
      cdf = Phi(mu/sig)               (max err 2.1e-2)
      kb  = sig^2 * kappa(u)          (max err 1.5e-2)
    Only 15 pure FP32 FMA/FMAX ops: zero ex2, zero rcp, zero warp divergence.
    """
    t = fmax_f32(Float32(1.0) - Float32(0.28) * fabs_f32(mu) * inv_sig, Float32(0.0))
    t3 = (t * t) * t
    tail = t3 * (Float32(0.16798) + t * Float32(0.35292))
    cdf = (Float32(1.0) - tail) if (mu >= Float32(0.0)) else tail
    excess = fmax_f32(t3 * (Float32(-0.20275) + t * Float32(0.59951)), Float32(0.0))
    m = fmax_f32(mu, Float32(0.0)) + sig * excess
    kb = sig * sig * (t3 * (Float32(0.12494) - t * Float32(0.01948)))
    return m, cdf, kb


@cute.jit
def f32_to_signed_hist_bin(x: Float32) -> Int32:
    bits = f32_to_raw_bits(x)
    mag = bits & Uint32(0x7FFFFFFF)
    idx = Int32(0)
    if mag >= Uint32(SIGNED_HIST_BASE_BITS):
        idx = ((mag - Uint32(SIGNED_HIST_BASE_BITS)) >> Uint32(SIGNED_HIST_SHIFT)).to(Int32) + Int32(1)
        if idx > Int32(511):
            idx = Int32(511)
    is_neg = (bits >> Uint32(31)) != Uint32(0)
    return (Int32(511) - idx) if is_neg else (Int32(512) + idx)


@cute.jit
def signed_hist_bin_to_f32_lo(b: Int32) -> Float32:
    res = Float32(0.0)
    if b >= Int32(512):
        idx = b - Int32(512)
        if idx > Int32(0):
            bits = Uint32(SIGNED_HIST_BASE_BITS) + ((idx - Int32(1)).to(Uint32) << Uint32(SIGNED_HIST_SHIFT))
            res = u32_as_f32(bits)
    else:
        idx = Int32(511) - b
        if idx >= Int32(511):
            res = Float32(-65504.0)
        else:
            bits = Uint32(SIGNED_HIST_BASE_BITS) + (idx.to(Uint32) << Uint32(SIGNED_HIST_SHIFT))
            res = -u32_as_f32(bits)
    return res


@cute.jit
def signed_hist_bin_to_f32_hi(b: Int32) -> Float32:
    res = Float32(0.0)
    if b >= Int32(512):
        idx = b - Int32(512)
        if idx >= Int32(511):
            res = Float32(65504.0)
        else:
            bits = Uint32(SIGNED_HIST_BASE_BITS) + (idx.to(Uint32) << Uint32(SIGNED_HIST_SHIFT))
            res = u32_as_f32(bits)
    else:
        idx = Int32(511) - b
        if idx > Int32(0):
            bits = Uint32(SIGNED_HIST_BASE_BITS) + ((idx - Int32(1)).to(Uint32) << Uint32(SIGNED_HIST_SHIFT))
            res = -u32_as_f32(bits)
    return res


@cute.jit
def f32_to_ordered_u32(x: Float32) -> Uint32:
    bits = f32_to_raw_bits(x)
    mask = Uint32(0xFFFFFFFF) if ((bits >> Uint32(31)) != Uint32(0)) else Uint32(0x80000000)
    return bits ^ mask


@cute.jit
def _unpack_2p2_byte_to_fp8x4(sh_lut_u8, mb: Uint32, lb: Uint32) -> Uint32:
    i0 = ((((mb >> Uint32(0)) & Uint32(3)) << Uint32(2)) | ((lb >> Uint32(0)) & Uint32(3))).to(Int32)
    i1 = ((((mb >> Uint32(2)) & Uint32(3)) << Uint32(2)) | ((lb >> Uint32(2)) & Uint32(3))).to(Int32)
    i2 = ((((mb >> Uint32(4)) & Uint32(3)) << Uint32(2)) | ((lb >> Uint32(4)) & Uint32(3))).to(Int32)
    i3 = ((((mb >> Uint32(6)) & Uint32(3)) << Uint32(2)) | ((lb >> Uint32(6)) & Uint32(3))).to(Int32)
    return (
        Uint32(sh_lut_u8[i0])
        | (Uint32(sh_lut_u8[i1]) << Uint32(8))
        | (Uint32(sh_lut_u8[i2]) << Uint32(16))
        | (Uint32(sh_lut_u8[i3]) << Uint32(24))
    )


# =============================================================================
# Kernel 1a: DSAPrepKernel - Parallel grid=(H_IDX, B, 1) (1 CTA per head -> ~4 us!)
# =============================================================================
class DSAPrepKernel:
    def __init__(self, H_IDX: int):
        assert H_IDX in (4, 16, 32, 64)
        self.H_IDX = H_IDX

    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, stream: cuda.CUstream):
        self.kernel(ptrs).launch(grid=(self.H_IDX, B, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple):
        (
            index_query, head_weights, mu_k_nope, gq_rope, GQ_nope, rad128,
            q_folded, q_fp8, q_meta, hist_L, hist_U, counters,
        ) = ptrs

        H = self.H_IDX
        h, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)

        alloc = cutlass.memory.SmemAllocator()
        sh_qtmp = alloc.allocate_tensor(Float32, cute.make_layout((128,)), byte_alignment=16)
        sh_qtmp_addr = smem_ptr_to_u32(sh_qtmp.iterator)
        sh_wred = alloc.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        sh_amax = alloc.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

        # CTA h==0 zeroes histograms and counters for batch b
        if h == Int32(0):
            hb = b.to(Int64) * Int64(HIST_BINS)
            for k in cutlass.range_constexpr(8):
                idx_h = hb + (tid + Int32(k * 128)).to(Int64)
                hist_L[idx_h] = Int32(0)
                hist_U[idx_h] = Int32(0)
            if tid < Int32(2):
                counters[b.to(Int64) * Int64(2) + tid.to(Int64)] = Int32(0)

        q_off = (b.to(Int64) * Int64(H) + h.to(Int64)) * Int64(128)
        q_val = Float32(index_query[q_off + tid.to(Int64)])
        sh_qtmp[tid] = q_val

        # Bias = <q_nope, mu_k_nope> (uses register q_val -> overlaps sh_qtmp write before single sync_threads!)
        b_part = (q_val * Float32(mu_k_nope[(tid - Int32(64)).to(Int64)])) if tid >= Int32(64) else Float32(0.0)
        for sh in cutlass.range_constexpr(5):
            b_part = b_part + cute.arch.shuffle_sync_bfly(b_part, offset=16 >> sh)
        if lane == Int32(0):
            sh_wred[warp] = b_part
        cute.arch.sync_threads()
        bias_raw = Float32(sh_wred[2]) + Float32(sh_wred[3])

        # Block gauge: RoPE diag + NoPE 64x64 matvec (128-bit coalesced vec4 LDG.NC + LDS.128, exact k=0..63 order!)
        g_val = Float32(0.0)
        if tid < Int32(64):
            g_val = q_val * Float32(gq_rope[tid.to(Int64)])
        else:
            j = tid - Int32(64)
            acc_m = Float32(0.0)
            gq_row_addr = GQ_nope.toint() + j.to(Int64) * Int64(256)
            for k4 in cutlass.range_constexpr(16):
                q0, q1, q2, q3 = ld_shared_v4_f32(sh_qtmp_addr + Int32((64 + k4 * 4) * 4))
                g0, g1, g2, g3 = ld_global_nc_v4_f32(gq_row_addr + Int64(k4 * 16))
                acc_m = acc_m + q0 * g0
                acc_m = acc_m + q1 * g1
                acc_m = acc_m + q2 * g2
                acc_m = acc_m + q3 * g3
            g_val = acc_m

        # Rademacher + FWHT-128 (sync before reusing sh_qtmp so warp 2 cannot race warp 3!)
        cute.arch.sync_threads()
        x = g_val * Float32(rad128[tid.to(Int64)])
        for sh in cutlass.range_constexpr(5):
            s = Int32(1 << sh)
            partner = cute.arch.shuffle_sync_bfly(x, offset=1 << sh)
            x = (x + partner) if ((lane & s) == Int32(0)) else (partner - x)
        sh_qtmp[tid] = x
        cute.arch.sync_threads()
        p5 = Float32(sh_qtmp[tid ^ Int32(32)])
        x5 = (x + p5) if ((tid & Int32(32)) == Int32(0)) else (p5 - x)
        cute.arch.sync_threads()
        sh_qtmp[tid] = x5
        cute.arch.sync_threads()
        p6 = Float32(sh_qtmp[tid ^ Int32(64)])
        qt_raw = ((x5 + p6) if ((tid & Int32(64)) == Int32(0)) else (p6 - x5)) * Float32(0.08838834764831845)

        # Exact signed weight folding: |w_h| folded into q_folded & b_folded!
        w_h = Float32(head_weights[b.to(Int64) * Int64(H) + h.to(Int64)])
        aw = fabs_f32(w_h)
        sgn_w = Float32(1.0) if (w_h > Float32(0.0)) else (Float32(-1.0) if (w_h < Float32(0.0)) else Float32(0.0))
        qf = aw * qt_raw
        q_folded[q_off + tid.to(Int64)] = qf

        sq = qf * qf
        am = fabs_f32(qf)
        for sh in cutlass.range_constexpr(5):
            sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=16 >> sh)
            am = fmax_f32(am, cute.arch.shuffle_sync_bfly(am, offset=16 >> sh))
        if lane == Int32(0):
            sh_wred[warp] = sq
            sh_amax[warp] = am
        cute.arch.sync_threads()
        norm2 = Float32(sh_wred[0]) + Float32(sh_wred[1]) + Float32(sh_wred[2]) + Float32(sh_wred[3])
        amax_h = fmax_f32(
            fmax_f32(Float32(sh_amax[0]), Float32(sh_amax[1])),
            fmax_f32(Float32(sh_amax[2]), Float32(sh_amax[3])),
        )
        q_sc = fmax_f32(amax_h * Float32(1.0 / 64.0), Float32(1e-8))
        inv_qsc = rcp_approx_ftz(q_sc)

        e_byte = cvt_f32x2_to_e4m3x2_u32(Float32(0.0), qf * inv_qsc) & Uint32(0xFF)
        q_fp8[q_off + tid.to(Int64)] = e_byte.to(Uint8)

        META_STRIDE = 4 * H + 4 + (H * H if H <= 16 else 0)
        m_base = b.to(Int64) * Int64(META_STRIDE)
        if tid == Int32(0):
            q_meta[m_base + h.to(Int64)] = aw * bias_raw
            q_meta[m_base + Int64(H) + h.to(Int64)] = q_sc
            q_meta[m_base + Int64(2 * H) + h.to(Int64)] = sqrt_approx_ftz(norm2) if (norm2 > Float32(0.0)) else Float32(0.0)
            q_meta[m_base + Int64(3 * H) + h.to(Int64)] = sgn_w


# =============================================================================
# Kernel 1b: DSAPrepFinalizeKernel - Computes q_fp8_T (H>=32) or G_signed (H<=16) (~2 us!)
# =============================================================================
class DSAPrepFinalizeKernel:
    def __init__(self, H_IDX: int):
        assert H_IDX in (4, 16, 32, 64)
        self.H_IDX = H_IDX

    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, stream: cuda.CUstream):
        gx = (self.H_IDX // 4) if self.H_IDX >= 32 else 1
        self.kernel(ptrs).launch(grid=(gx, B, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple):
        q_folded, q_fp8_T, q_meta = ptrs
        H = self.H_IDX
        META_STRIDE = 4 * H + 4 + (H * H if H <= 16 else 0)
        tile_h, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        m_base = b.to(Int64) * Int64(META_STRIDE)

        alloc = cutlass.memory.SmemAllocator()
        sh_wred = alloc.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)

        if cutlass.const_expr(H >= 32):
            # Reduce max q_scale across all H heads (already scaled by 1/448)
            qsc_v = Float32(q_meta[m_base + Int64(H) + tid.to(Int64)]) if tid < Int32(H) else Float32(1e-8)
            for sh in cutlass.range_constexpr(5):
                qsc_v = fmax_f32(qsc_v, cute.arch.shuffle_sync_bfly(qsc_v, offset=16 >> sh))
            if lane == Int32(0):
                sh_wred[warp] = qsc_v
            cute.arch.sync_threads()
            q_gsc = fmax_f32(fmax_f32(Float32(sh_wred[0]), Float32(sh_wred[1])), Float32(1e-8))
            if (tile_h == Int32(0)) & (tid == Int32(0)):
                q_meta[m_base + Int64(4 * H)] = q_gsc
            # Scale q_fp8_T into [-8, +8] so FP16-accum Stein dot products <= 64*64*8 = 32768 < 65504 (zero overflow!)
            inv_gsc_8 = rcp_approx_ftz(q_gsc) * Float32(0.125)
            qt_base = b.to(Int64) * Int64(128 * H)
            h0 = tile_h * Int32(4)
            if tid < Int32(32):
                for dh in cutlass.range_constexpr(4):
                    h = h0 + Int32(dh)
                    q_off = (b.to(Int64) * Int64(H) + h.to(Int64)) * Int64(128)
                    qf = Float32(q_folded[q_off + tid.to(Int64)])
                    eb = cvt_f32x2_to_e4m3x2_u32(Float32(0.0), qf * inv_gsc_8) & Uint32(0xFF)
                    q_fp8_T[qt_base + tid.to(Int64) * Int64(H) + h.to(Int64)] = eb.to(Uint8)
        else:
            if tid == Int32(0):
                q_meta[m_base + Int64(4 * H)] = Float32(1.0)
            g_base = m_base + Int64(4 * H + 4)
            for hi in cutlass.range(H):
                qi = Float32(q_folded[(b.to(Int64) * Int64(H) + hi.to(Int64)) * Int64(128) + tid.to(Int64)])
                for hj in cutlass.range(H):
                    if hj >= hi:
                        qj = Float32(q_folded[(b.to(Int64) * Int64(H) + hj.to(Int64)) * Int64(128) + tid.to(Int64)])
                        prod = qi * qj
                        for sh in cutlass.range_constexpr(5):
                            prod = prod + cute.arch.shuffle_sync_bfly(prod, offset=16 >> sh)
                        if lane == Int32(0):
                            sh_wred[warp] = prod
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            # sh_phi_f32 in DSAPass1Kernel already carries s_h = sgn(w_h), so G[i,j] must be unsigned <q_folded_i, q_folded_j>.
                            gval = Float32(sh_wred[0]) + Float32(sh_wred[1]) + Float32(sh_wred[2]) + Float32(sh_wred[3])
                            q_meta[g_base + hi.to(Int64) * Int64(H) + hj.to(Int64)] = gval
                            q_meta[g_base + hj.to(Int64) * Int64(H) + hi.to(Int64)] = gval
                        cute.arch.sync_threads()


# =============================================================================
# Kernel 2: DSAPass1Kernel (Multi-Head FP8-MMA + Zero-ex2 ALU Bachelier + Factored TC Stein)
# =============================================================================
class DSAPass1Kernel:
    def __init__(self, H_IDX: int, GROUP_SIZE: int, signed_weights: bool):
        assert H_IDX in (4, 16, 32, 64)
        assert GROUP_SIZE in (1, 4)
        self.H_IDX = H_IDX
        self.GROUP_SIZE = GROUP_SIZE
        self.signed_weights = signed_weights

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        max_groups: Int64,
        table_stride: Int64,
        ctas_per_b: Int32,
        z_param: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, max_groups, table_stride, ctas_per_b, z_param).launch(
            grid=(ctas_per_b, B, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        max_groups: Int64,
        table_stride: Int64,
        ctas_per_b: Int32,
        z_param: Float32,
    ):
        (
            q_fp8_u32, q_fp8_T_u32, q_meta, msb_u32, scale_s2,
            comp_block_table, request_ids, query_positions, sequence_lengths,
            lu_scratch, hist_L, hist_U,
        ) = ptrs

        H = self.H_IDX
        GS = self.GROUP_SIZE
        SIGNED = self.signed_weights
        N_TILES = H // 8 if H >= 8 else 1
        META_STRIDE = 4 * H + 4 + (H * H if H <= 16 else 0)

        cta_id, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        quad = lane // Int32(4)
        qlane = lane % Int32(4)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = q_cnt if q_cnt < s_len else s_len
        G_b = (eff_toks // Int64(GS)).to(Int32)

        Q_STRIDE = 36  # +4 padding -> (quad*36 + qlane) % 32 covers all 32 banks with ZERO bank conflicts!
        H_U32 = H // 4
        PHI_STRIDE = H_U32 + 4  # +4 padding -> (quad*20 + qlane) % 32 covers all 32 banks with ZERO conflicts!

        # FJLT Factored Stein sketch dimension R=32 (4x fewer Stein MMAs & 4x less sh_qfT SMEM!).
        # Valid with ZERO extra projection because q_folded is already randomized-Hadamard (H128 * D_rad) rotated!
        STEIN_R = 32
        STEIN_DN_TILES = STEIN_R // 8

        alloc = cutlass.memory.SmemAllocator()
        sh_qfp8 = alloc.allocate_tensor(Uint32, cute.make_layout((H * Q_STRIDE,)), byte_alignment=16)
        sh_qfp8_addr = smem_ptr_to_u32(sh_qfp8.iterator)
        sh_meta = alloc.allocate_tensor(Float32, cute.make_layout((META_STRIDE,)), byte_alignment=16)
        # Packed float4 [bh, qsc, qn, iqn] per head -> 1 LDS.128 instead of 4 scalar LDS.32!
        sh_mv4 = alloc.allocate_tensor(Float32, cute.make_layout((H * 4,)), byte_alignment=16)
        sh_mv4_addr = smem_ptr_to_u32(sh_mv4.iterator)
        sh_hL = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
        sh_hU = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
        sh_hL_addr = smem_ptr_to_u32(sh_hL.iterator)
        sh_hU_addr = smem_ptr_to_u32(sh_hU.iterator)
        if cutlass.const_expr(H >= 32):
            QFT_STRIDE = 16 if H == 64 else PHI_STRIDE
            sh_qfT = alloc.allocate_tensor(Uint32, cute.make_layout((STEIN_R * QFT_STRIDE,)), byte_alignment=16)
            sh_qfT_addr = smem_ptr_to_u32(sh_qfT.iterator)
            sh_phi_u32 = alloc.allocate_tensor(Uint32, cute.make_layout((8 * 16 * PHI_STRIDE,)), byte_alignment=16)
        else:
            sh_phi_f32 = alloc.allocate_tensor(Float32, cute.make_layout((8 * 16 * H,)), byte_alignment=16)

        # Permute q_fp8 into qlane-contiguous v4 order [h, qlane, kw=0..7] with stride 36 -> ZERO-CONFLICT LDS.128!
        qfp8_base = b.to(Int64) * Int64(H * 32)
        idx_l = tid
        while idx_l < Int32(H * 32):
            h_l = idx_l // Int32(32)
            w_l = idx_l & Int32(31)
            ql_l = w_l & Int32(3)
            kw_l = w_l >> Int32(2)
            sh_qfp8[h_l * Int32(Q_STRIDE) + ql_l * Int32(8) + kw_l] = Uint32(q_fp8_u32[qfp8_base + idx_l.to(Int64)])
            idx_l = idx_l + Int32(256)

        m_base = b.to(Int64) * Int64(META_STRIDE)
        idx_m = tid
        while idx_m < Int32(META_STRIDE):
            sh_meta[idx_m] = Float32(q_meta[m_base + idx_m.to(Int64)])
            idx_m = idx_m + Int32(256)
        if tid < Int32(H):
            qn_tmp = Float32(q_meta[m_base + Int64(2 * H) + tid.to(Int64)])
            sh_mv4[tid * Int32(4) + Int32(0)] = Float32(q_meta[m_base + tid.to(Int64)])
            sh_mv4[tid * Int32(4) + Int32(1)] = Float32(q_meta[m_base + Int64(H) + tid.to(Int64)])
            sh_mv4[tid * Int32(4) + Int32(2)] = qn_tmp
            sh_mv4[tid * Int32(4) + Int32(3)] = rcp_approx_ftz(fmax_f32(qn_tmp, Float32(1e-12)))

        if cutlass.const_expr(H >= 32):
            qft_base = b.to(Int64) * Int64(128 * H_U32)
            idx_t = tid
            if cutlass.const_expr(H == 64):
                # Permute into qlane-contiguous v4 order [d_row, qlane, kw=0..3] with stride 16 -> ZERO-CONFLICT LDS.128!
                while idx_t < Int32(STEIN_R * 16):
                    d_l = idx_t >> Int32(4)
                    c_l = idx_t & Int32(15)
                    ql_l = c_l & Int32(3)
                    kw_l = c_l >> Int32(2)
                    sh_qfT[d_l * Int32(16) + ql_l * Int32(4) + kw_l] = Uint32(q_fp8_T_u32[qft_base + idx_t.to(Int64)])
                    idx_t = idx_t + Int32(256)
            else:
                while idx_t < Int32(STEIN_R * H_U32):
                    sh_qfT[(idx_t // Int32(H_U32)) * Int32(PHI_STRIDE) + (idx_t % Int32(H_U32))] = Uint32(q_fp8_T_u32[qft_base + idx_t.to(Int64)])
                    idx_t = idx_t + Int32(256)

        for k in cutlass.range_constexpr(4):
            sh_hL[tid + Int32(k * 256)] = Int32(0)
            sh_hU[tid + Int32(k * 256)] = Int32(0)
        cute.arch.sync_threads()

        bt_row = req_id * table_stride
        lu_row = b.to(Int64) * max_groups
        msb_base_addr = msb_u32.toint()
        q_gsc = Float32(sh_meta[Int32(4 * H)])
        # Unbiased FJLT rescaling: (q_gsc * 8.0) * sqrt(128 / STEIN_R) / 64.0
        stein_scale_const = Float32(DERIVED_E2_RATIO) * q_gsc * Float32(8.0 * ((128.0 / STEIN_R) ** 0.5) / 64.0)

        g_tile = (cta_id * Int32(8) + warp) * Int32(16)
        tile_stride = ctas_per_b * Int32(128)

        while g_tile < G_b:
            g0 = g_tile + quad
            g1 = g_tile + Int32(8) + quad
            v0 = g0 < G_b
            v1 = g1 < G_b

            p0 = Int32(comp_block_table[bt_row + (g0 // Int32(PAGE_SIZE_GROUPS)).to(Int64)]) if v0 else Int32(-1)
            p1 = Int32(comp_block_table[bt_row + (g1 // Int32(PAGE_SIZE_GROUPS)).to(Int64)]) if v1 else Int32(-1)
            o0 = g0 % Int32(PAGE_SIZE_GROUPS)
            o1 = g1 % Int32(PAGE_SIZE_GROUPS)

            s2_0 = Float32(scale_s2[p0.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o0.to(Int64)]) if (v0 & (p0 >= Int32(0))) else Float32(0.0)
            s2_1 = Float32(scale_s2[p1.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o1.to(Int64)]) if (v1 & (p1 >= Int32(0))) else Float32(0.0)
            e2_0 = Float32(DERIVED_E2_RATIO) * s2_0
            e2_1 = Float32(DERIVED_E2_RATIO) * s2_1
            inv_e2_0 = rcp_approx_ftz(fmax_f32(e2_0, Float32(1e-12)))
            inv_e2_1 = rcp_approx_ftz(fmax_f32(e2_1, Float32(1e-12)))
            sc_k0 = s2_0 * Float32(1.0 / ALPHA_2B)
            sc_k1 = s2_1 * Float32(1.0 / ALPHA_2B)

            row0_off = (p0.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o0.to(Int64)) * Int64(8)
            row1_off = (p1.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o1.to(Int64)) * Int64(8)

            w0_lo = ld_global_cs_u32(msb_base_addr + (row0_off + qlane.to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            w0_hi = ld_global_cs_u32(msb_base_addr + (row0_off + (qlane + Int32(4)).to(Int64)) * Int64(4)) if (v0 & (p0 >= Int32(0))) else Uint32(0)
            w1_lo = ld_global_cs_u32(msb_base_addr + (row1_off + qlane.to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)
            w1_hi = ld_global_cs_u32(msb_base_addr + (row1_off + (qlane + Int32(4)).to(Int64)) * Int64(4)) if (v1 & (p1 >= Int32(0))) else Uint32(0)

            a0_k0 = unpack_2bx4_to_fp8x4(w0_lo & Uint32(0xFF))
            a1_k0 = unpack_2bx4_to_fp8x4(w1_lo & Uint32(0xFF))
            a2_k0 = unpack_2bx4_to_fp8x4(w0_hi & Uint32(0xFF))
            a3_k0 = unpack_2bx4_to_fp8x4(w1_hi & Uint32(0xFF))

            a0_k1 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(8)) & Uint32(0xFF))
            a1_k1 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(8)) & Uint32(0xFF))
            a2_k1 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(8)) & Uint32(0xFF))
            a3_k1 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(8)) & Uint32(0xFF))

            a0_k2 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(16)) & Uint32(0xFF))
            a1_k2 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(16)) & Uint32(0xFF))
            a2_k2 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(16)) & Uint32(0xFF))
            a3_k2 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(16)) & Uint32(0xFF))

            a0_k3 = unpack_2bx4_to_fp8x4((w0_lo >> Uint32(24)) & Uint32(0xFF))
            a1_k3 = unpack_2bx4_to_fp8x4((w1_lo >> Uint32(24)) & Uint32(0xFF))
            a2_k3 = unpack_2bx4_to_fp8x4((w0_hi >> Uint32(24)) & Uint32(0xFF))
            a3_k3 = unpack_2bx4_to_fp8x4((w1_hi >> Uint32(24)) & Uint32(0xFF))

            I_r0, I_r1 = Float32(0.0), Float32(0.0)
            beta_r0, beta_r1 = Float32(0.0), Float32(0.0)

            if cutlass.const_expr(H >= 32):
                # Software-pipelined MMA <-> Bachelier loop: overlaps hn's 4 dependent MMAs with (hn-1)'s FP32 Bachelier ALU!
                q_v4_0 = sh_qfp8_addr + (quad * Int32(Q_STRIDE) + qlane * Int32(8)) * Int32(4)
                b0_k0, b1_k0, b0_k1, b1_k1 = ld_shared_v4_u32(q_v4_0)
                p_d01, p_d23 = mma_m16n8k32_f16_e4m3(Uint32(0), Uint32(0), a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0)
                b0_k2, b1_k2, b0_k3, b1_k3 = ld_shared_v4_u32(q_v4_0 + Int32(16))
                p_d01, p_d23 = mma_m16n8k32_f16_e4m3(p_d01, p_d23, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1)
                p_d01, p_d23 = mma_m16n8k32_f16_e4m3(p_d01, p_d23, a0_k2, a1_k2, a2_k2, a3_k2, b0_k2, b1_k2)
                p_d01, p_d23 = mma_m16n8k32_f16_e4m3(p_d01, p_d23, a0_k3, a1_k3, a2_k3, a3_k3, b0_k3, b1_k3)

                for hn in cutlass.range(1, N_TILES):
                    phn = hn - Int32(1)
                    h_b = hn * Int32(8) + quad
                    q_v4_addr = sh_qfp8_addr + (h_b * Int32(Q_STRIDE) + qlane * Int32(8)) * Int32(4)
                    b0_k0, b1_k0, b0_k1, b1_k1 = ld_shared_v4_u32(q_v4_addr)
                    d01, d23 = mma_m16n8k32_f16_e4m3(Uint32(0), Uint32(0), a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0)

                    d0, d1 = unpack_half2_to_f32x2(p_d01)
                    d2, d3 = unpack_half2_to_f32x2(p_d23)
                    hc0 = phn * Int32(8) + qlane * Int32(2)
                    hc1 = hc0 + Int32(1)
                    bh0, qsc0, qn0, iqn0 = ld_shared_v4_f32(sh_mv4_addr + hc0 * Int32(16))
                    sg0 = Float32(sh_meta[Int32(3 * H) + hc0])

                    m00, cdf00, kb00 = fast_bachelier_zerosfu(d0 * sc_k0 * qsc0 + bh0, qn0 * e2_0, iqn0 * inv_e2_0)
                    I_r0 = I_r0 + sg0 * m00
                    beta_r0 = beta_r0 + kb00
                    sp00 = sg0 * cdf00

                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1)
                    b0_k2, b1_k2, b0_k3, b1_k3 = ld_shared_v4_u32(q_v4_addr + Int32(16))

                    m10, cdf10, kb10 = fast_bachelier_zerosfu(d2 * sc_k1 * qsc0 + bh0, qn0 * e2_1, iqn0 * inv_e2_1)
                    I_r1 = I_r1 + sg0 * m10
                    beta_r1 = beta_r1 + kb10
                    sp10 = sg0 * cdf10

                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k2, a1_k2, a2_k2, a3_k2, b0_k2, b1_k2)

                    bh1, qsc1, qn1, iqn1 = ld_shared_v4_f32(sh_mv4_addr + hc1 * Int32(16))
                    sg1 = Float32(sh_meta[Int32(3 * H) + hc1])
                    m01, cdf01, kb01 = fast_bachelier_zerosfu(d1 * sc_k0 * qsc1 + bh1, qn1 * e2_0, iqn1 * inv_e2_0)
                    I_r0 = I_r0 + sg1 * m01
                    beta_r0 = beta_r0 + kb01
                    sp01 = sg1 * cdf01

                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k3, a1_k3, a2_k3, a3_k3, b0_k3, b1_k3)

                    m11, cdf11, kb11 = fast_bachelier_zerosfu(d3 * sc_k1 * qsc1 + bh1, qn1 * e2_1, iqn1 * inv_e2_1)
                    I_r1 = I_r1 + sg1 * m11
                    beta_r1 = beta_r1 + kb11
                    sp11 = sg1 * cdf11

                    p0_16 = cvt_f32x2_to_e4m3x2_u32(sp01 * Float32(64.0), sp00 * Float32(64.0)) & Uint32(0xFFFF)
                    p1_16 = cvt_f32x2_to_e4m3x2_u32(sp11 * Float32(64.0), sp10 * Float32(64.0)) & Uint32(0xFFFF)
                    p0_hi = cute.arch.shuffle_sync_bfly(p0_16.to(Int32), offset=1).to(Uint32)
                    p1_hi = cute.arch.shuffle_sync_bfly(p1_16.to(Int32), offset=1).to(Uint32)
                    if (qlane & Int32(1)) == Int32(0):
                        w_word = phn * Int32(2) + (qlane >> Int32(1))
                        sh_phi_u32[(warp * Int32(16) + quad) * Int32(PHI_STRIDE) + w_word] = p0_16 | (p0_hi << Uint32(16))
                        sh_phi_u32[(warp * Int32(16) + Int32(8) + quad) * Int32(PHI_STRIDE) + w_word] = p1_16 | (p1_hi << Uint32(16))

                    p_d01, p_d23 = d01, d23

                # Epilogue for last tile phn = N_TILES - 1
                phn_e = Int32(N_TILES - 1)
                d0, d1 = unpack_half2_to_f32x2(p_d01)
                d2, d3 = unpack_half2_to_f32x2(p_d23)
                hc0 = phn_e * Int32(8) + qlane * Int32(2)
                hc1 = hc0 + Int32(1)
                bh0, qsc0, qn0, iqn0 = ld_shared_v4_f32(sh_mv4_addr + hc0 * Int32(16))
                sg0 = Float32(sh_meta[Int32(3 * H) + hc0])
                m00, cdf00, kb00 = fast_bachelier_zerosfu(d0 * sc_k0 * qsc0 + bh0, qn0 * e2_0, iqn0 * inv_e2_0)
                I_r0 = I_r0 + sg0 * m00
                beta_r0 = beta_r0 + kb00
                sp00 = sg0 * cdf00
                m10, cdf10, kb10 = fast_bachelier_zerosfu(d2 * sc_k1 * qsc0 + bh0, qn0 * e2_1, iqn0 * inv_e2_1)
                I_r1 = I_r1 + sg0 * m10
                beta_r1 = beta_r1 + kb10
                sp10 = sg0 * cdf10

                bh1, qsc1, qn1, iqn1 = ld_shared_v4_f32(sh_mv4_addr + hc1 * Int32(16))
                sg1 = Float32(sh_meta[Int32(3 * H) + hc1])
                m01, cdf01, kb01 = fast_bachelier_zerosfu(d1 * sc_k0 * qsc1 + bh1, qn1 * e2_0, iqn1 * inv_e2_0)
                I_r0 = I_r0 + sg1 * m01
                beta_r0 = beta_r0 + kb01
                sp01 = sg1 * cdf01
                m11, cdf11, kb11 = fast_bachelier_zerosfu(d3 * sc_k1 * qsc1 + bh1, qn1 * e2_1, iqn1 * inv_e2_1)
                I_r1 = I_r1 + sg1 * m11
                beta_r1 = beta_r1 + kb11
                sp11 = sg1 * cdf11

                p0_16 = cvt_f32x2_to_e4m3x2_u32(sp01 * Float32(64.0), sp00 * Float32(64.0)) & Uint32(0xFFFF)
                p1_16 = cvt_f32x2_to_e4m3x2_u32(sp11 * Float32(64.0), sp10 * Float32(64.0)) & Uint32(0xFFFF)
                p0_hi = cute.arch.shuffle_sync_bfly(p0_16.to(Int32), offset=1).to(Uint32)
                p1_hi = cute.arch.shuffle_sync_bfly(p1_16.to(Int32), offset=1).to(Uint32)
                if (qlane & Int32(1)) == Int32(0):
                    w_word = phn_e * Int32(2) + (qlane >> Int32(1))
                    sh_phi_u32[(warp * Int32(16) + quad) * Int32(PHI_STRIDE) + w_word] = p0_16 | (p0_hi << Uint32(16))
                    sh_phi_u32[(warp * Int32(16) + Int32(8) + quad) * Int32(PHI_STRIDE) + w_word] = p1_16 | (p1_hi << Uint32(16))
            else:
                for hn in cutlass.range(N_TILES):
                    h_b = hn * Int32(8) + quad
                    q_row_ok = (h_b < Int32(H)) if cutlass.const_expr(H < 8) else True
                    b0_k0, b1_k0, b0_k1, b1_k1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    b0_k2, b1_k2, b0_k3, b1_k3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if q_row_ok:
                        q_v4_addr = sh_qfp8_addr + (h_b * Int32(Q_STRIDE) + qlane * Int32(8)) * Int32(4)
                        b0_k0, b1_k0, b0_k1, b1_k1 = ld_shared_v4_u32(q_v4_addr)
                        b0_k2, b1_k2, b0_k3, b1_k3 = ld_shared_v4_u32(q_v4_addr + Int32(16))

                    d01, d23 = mma_m16n8k32_f16_e4m3(Uint32(0), Uint32(0), a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0)
                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1)
                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k2, a1_k2, a2_k2, a3_k2, b0_k2, b1_k2)
                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k3, a1_k3, a2_k3, a3_k3, b0_k3, b1_k3)
                    d0, d1 = unpack_half2_to_f32x2(d01)
                    d2, d3 = unpack_half2_to_f32x2(d23)

                    hc0 = hn * Int32(8) + qlane * Int32(2)
                    hc1 = hc0 + Int32(1)
                    c0_ok = (hc0 < Int32(H)) if cutlass.const_expr(H < 8) else True
                    c1_ok = (hc1 < Int32(H)) if cutlass.const_expr(H < 8) else True

                    sp00, sp10 = Float32(0.0), Float32(0.0)
                    if c0_ok:
                        bh0, qsc0, qn0, iqn0 = ld_shared_v4_f32(sh_mv4_addr + hc0 * Int32(16))
                        sg0 = Float32(sh_meta[Int32(3 * H) + hc0])
                        m00, cdf00, kb00 = fast_bachelier_zerosfu(d0 * sc_k0 * qsc0 + bh0, qn0 * e2_0, iqn0 * inv_e2_0)
                        I_r0 = I_r0 + sg0 * m00
                        beta_r0 = beta_r0 + kb00
                        sp00 = sg0 * cdf00
                        m10, cdf10, kb10 = fast_bachelier_zerosfu(d2 * sc_k1 * qsc0 + bh0, qn0 * e2_1, iqn0 * inv_e2_1)
                        I_r1 = I_r1 + sg0 * m10
                        beta_r1 = beta_r1 + kb10
                        sp10 = sg0 * cdf10

                    sp01, sp11 = Float32(0.0), Float32(0.0)
                    if c1_ok:
                        bh1, qsc1, qn1, iqn1 = ld_shared_v4_f32(sh_mv4_addr + hc1 * Int32(16))
                        sg1 = Float32(sh_meta[Int32(3 * H) + hc1])
                        m01, cdf01, kb01 = fast_bachelier_zerosfu(d1 * sc_k0 * qsc1 + bh1, qn1 * e2_0, iqn1 * inv_e2_0)
                        I_r0 = I_r0 + sg1 * m01
                        beta_r0 = beta_r0 + kb01
                        sp01 = sg1 * cdf01
                        m11, cdf11, kb11 = fast_bachelier_zerosfu(d3 * sc_k1 * qsc1 + bh1, qn1 * e2_1, iqn1 * inv_e2_1)
                        I_r1 = I_r1 + sg1 * m11
                        beta_r1 = beta_r1 + kb11
                        sp11 = sg1 * cdf11

                    if c0_ok:
                        sh_phi_f32[(warp * Int32(16) + quad) * Int32(H) + hc0] = sp00
                        sh_phi_f32[(warp * Int32(16) + Int32(8) + quad) * Int32(H) + hc0] = sp10
                    if c1_ok:
                        sh_phi_f32[(warp * Int32(16) + quad) * Int32(H) + hc1] = sp01
                        sh_phi_f32[(warp * Int32(16) + Int32(8) + quad) * Int32(H) + hc1] = sp11

            for sh in cutlass.range_constexpr(2):
                off_s = 1 << sh
                I_r0 = I_r0 + cute.arch.shuffle_sync_bfly(I_r0, offset=off_s)
                I_r1 = I_r1 + cute.arch.shuffle_sync_bfly(I_r1, offset=off_s)
                beta_r0 = beta_r0 + cute.arch.shuffle_sync_bfly(beta_r0, offset=off_s)
                beta_r1 = beta_r1 + cute.arch.shuffle_sync_bfly(beta_r1, offset=off_s)

            cute.arch.sync_warp()
            if cutlass.const_expr(H >= 32):
                sn2_r0, sn2_r1 = Float32(0.0), Float32(0.0)
                phi_r0_base = (warp * Int32(16) + quad) * Int32(PHI_STRIDE)
                phi_r1_base = (warp * Int32(16) + Int32(8) + quad) * Int32(PHI_STRIDE)
                # Hoist sh_phi_u32 into 4 (H=32) or 8 (H=64) registers ONCE - cuts 120 redundant SMEM loads/tile!
                pa0_0 = Uint32(sh_phi_u32[phi_r0_base + qlane])
                pa1_0 = Uint32(sh_phi_u32[phi_r1_base + qlane])
                pa2_0 = Uint32(sh_phi_u32[phi_r0_base + Int32(4) + qlane])
                pa3_0 = Uint32(sh_phi_u32[phi_r1_base + Int32(4) + qlane])
                pa0_1, pa1_1, pa2_1, pa3_1 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if cutlass.const_expr(H == 64):
                    pa0_1 = Uint32(sh_phi_u32[phi_r0_base + Int32(8) + qlane])
                    pa1_1 = Uint32(sh_phi_u32[phi_r1_base + Int32(8) + qlane])
                    pa2_1 = Uint32(sh_phi_u32[phi_r0_base + Int32(12) + qlane])
                    pa3_1 = Uint32(sh_phi_u32[phi_r1_base + Int32(12) + qlane])
                if cutlass.const_expr(H == 64):
                    # Paired Stein MMAs with zero-conflict LDS.128 sh_qfT (2x TC ILP, identical FP32 sum order!)
                    for dpair in cutlass.range_constexpr(STEIN_DN_TILES // 2):
                        r0 = Int32(dpair * 16) + quad
                        r1 = r0 + Int32(8)
                        pb0_a, pb1_a, pb0_1a, pb1_1a = ld_shared_v4_u32(sh_qfT_addr + (r0 * Int32(16) + qlane * Int32(4)) * Int32(4))
                        pb0_b, pb1_b, pb0_1b, pb1_1b = ld_shared_v4_u32(sh_qfT_addr + (r1 * Int32(16) + qlane * Int32(4)) * Int32(4))
                        c01_a, c23_a = mma_m16n8k32_f16_e4m3(Uint32(0), Uint32(0), pa0_0, pa1_0, pa2_0, pa3_0, pb0_a, pb1_a)
                        c01_b, c23_b = mma_m16n8k32_f16_e4m3(Uint32(0), Uint32(0), pa0_0, pa1_0, pa2_0, pa3_0, pb0_b, pb1_b)
                        c01_a, c23_a = mma_m16n8k32_f16_e4m3(c01_a, c23_a, pa0_1, pa1_1, pa2_1, pa3_1, pb0_1a, pb1_1a)
                        c01_b, c23_b = mma_m16n8k32_f16_e4m3(c01_b, c23_b, pa0_1, pa1_1, pa2_1, pa3_1, pb0_1b, pb1_1b)
                        c0a, c1a = unpack_half2_to_f32x2(c01_a)
                        c2a, c3a = unpack_half2_to_f32x2(c23_a)
                        sn2_r0 = sn2_r0 + c0a * c0a + c1a * c1a
                        sn2_r1 = sn2_r1 + c2a * c2a + c3a * c3a
                        c0b, c1b = unpack_half2_to_f32x2(c01_b)
                        c2b, c3b = unpack_half2_to_f32x2(c23_b)
                        sn2_r0 = sn2_r0 + c0b * c0b + c1b * c1b
                        sn2_r1 = sn2_r1 + c2b * c2b + c3b * c3b
                else:
                    for dn in cutlass.range_constexpr(STEIN_DN_TILES):
                        d_row_base = (Int32(dn * 8) + quad) * Int32(PHI_STRIDE)
                        pb0 = Uint32(sh_qfT[d_row_base + qlane])
                        pb1 = Uint32(sh_qfT[d_row_base + Int32(4) + qlane])
                        c01, c23 = mma_m16n8k32_f16_e4m3(
                            Uint32(0), Uint32(0),
                            pa0_0, pa1_0, pa2_0, pa3_0, pb0, pb1,
                        )
                        c0, c1 = unpack_half2_to_f32x2(c01)
                        c2, c3 = unpack_half2_to_f32x2(c23)
                        sn2_r0 = sn2_r0 + c0 * c0 + c1 * c1
                        sn2_r1 = sn2_r1 + c2 * c2 + c3 * c3
                for sh in cutlass.range_constexpr(2):
                    off_s = 1 << sh
                    sn2_r0 = sn2_r0 + cute.arch.shuffle_sync_bfly(sn2_r0, offset=off_s)
                    sn2_r1 = sn2_r1 + cute.arch.shuffle_sync_bfly(sn2_r1, offset=off_s)
                sc_st0 = s2_0 * stein_scale_const
                sc_st1 = s2_1 * stein_scale_const
                gram_r0 = sn2_r0 * sc_st0 * sc_st0
                gram_r1 = sn2_r1 * sc_st1 * sc_st1
            else:
                gram_r0, gram_r1 = Float32(0.0), Float32(0.0)
                g_off_m = Int32(4 * H + 4)
                p0_base = (warp * Int32(16) + quad) * Int32(H)
                p1_base = (warp * Int32(16) + Int32(8) + quad) * Int32(H)
                hi = qlane
                while hi < Int32(H):
                    pi0 = Float32(sh_phi_f32[p0_base + hi])
                    pi1 = Float32(sh_phi_f32[p1_base + hi])
                    row_g = g_off_m + hi * Int32(H)
                    acc0, acc1 = Float32(0.0), Float32(0.0)
                    for hj in cutlass.range_constexpr(H):
                        gij = Float32(sh_meta[row_g + Int32(hj)])
                        acc0 = acc0 + gij * Float32(sh_phi_f32[p0_base + Int32(hj)])
                        acc1 = acc1 + gij * Float32(sh_phi_f32[p1_base + Int32(hj)])
                    gram_r0 = gram_r0 + pi0 * acc0
                    gram_r1 = gram_r1 + pi1 * acc1
                    hi = hi + Int32(4)
                for sh in cutlass.range_constexpr(2):
                    off_s = 1 << sh
                    gram_r0 = gram_r0 + cute.arch.shuffle_sync_bfly(gram_r0, offset=off_s)
                    gram_r1 = gram_r1 + cute.arch.shuffle_sync_bfly(gram_r1, offset=off_s)
                gram_r0 = fmax_f32(gram_r0, Float32(0.0)) * e2_0 * e2_0
                gram_r1 = fmax_f32(gram_r1, Float32(0.0)) * e2_1 * e2_1

            if qlane == Int32(0):
                if v0:
                    sig0 = sqrt_approx_ftz(fmax_f32(gram_r0 + beta_r0, Float32(0.0)))
                    if cutlass.const_expr(SIGNED):
                        L0 = fmin_f32(fmax_f32(I_r0 - z_param * sig0, Float32(-65504.0)), Float32(65504.0))
                        U0 = fmin_f32(fmax_f32(I_r0 + z_param * sig0, Float32(-65504.0)), Float32(65504.0))
                        bL0 = f32_to_signed_hist_bin(L0)
                        bU0 = f32_to_signed_hist_bin(U0)
                    else:
                        L0 = fmin_f32(fmax_f32(I_r0 - z_param * sig0, Float32(0.0)), Float32(65504.0))
                        U0 = fmin_f32(fmax_f32(I_r0 + z_param * sig0, Float32(0.0)), Float32(65504.0))
                        bL0 = f32_to_hist_bin(L0)
                        bU0 = f32_to_hist_bin(U0)
                    lu_scratch[lu_row + g0.to(Int64)] = pack_f32x2_to_half2(L0, U0)
                    red_add_shared_i32(sh_hL_addr + bL0 * Int32(4), Int32(1))
                    red_add_shared_i32(sh_hU_addr + bU0 * Int32(4), Int32(1))
            if qlane == Int32(1):
                if v1:
                    sig1 = sqrt_approx_ftz(fmax_f32(gram_r1 + beta_r1, Float32(0.0)))
                    if cutlass.const_expr(SIGNED):
                        L1 = fmin_f32(fmax_f32(I_r1 - z_param * sig1, Float32(-65504.0)), Float32(65504.0))
                        U1 = fmin_f32(fmax_f32(I_r1 + z_param * sig1, Float32(-65504.0)), Float32(65504.0))
                        bL1 = f32_to_signed_hist_bin(L1)
                        bU1 = f32_to_signed_hist_bin(U1)
                    else:
                        L1 = fmin_f32(fmax_f32(I_r1 - z_param * sig1, Float32(0.0)), Float32(65504.0))
                        U1 = fmin_f32(fmax_f32(I_r1 + z_param * sig1, Float32(0.0)), Float32(65504.0))
                        bL1 = f32_to_hist_bin(L1)
                        bU1 = f32_to_hist_bin(U1)
                    lu_scratch[lu_row + g1.to(Int64)] = pack_f32x2_to_half2(L1, U1)
                    red_add_shared_i32(sh_hL_addr + bL1 * Int32(4), Int32(1))
                    red_add_shared_i32(sh_hU_addr + bU1 * Int32(4), Int32(1))

            g_tile = g_tile + tile_stride

        cute.arch.sync_threads()
        hb = b.to(Int64) * Int64(HIST_BINS)
        hL_base_addr = hist_L.toint()
        hU_base_addr = hist_U.toint()
        for k in cutlass.range_constexpr(4):
            bi = tid + Int32(k * 256)
            cL = Int32(sh_hL[bi])
            cU = Int32(sh_hU[bi])
            if cL > Int32(0):
                red_add_global_i32(hL_base_addr + (hb + bi.to(Int64)) * Int64(4), cL)
            if cU > Int32(0):
                red_add_global_i32(hU_base_addr + (hb + bi.to(Int64)) * Int64(4), cU)


# =============================================================================
# Kernel 3: DSAHistThreshKernel (Signed or Unsigned, Budget K in {512, 2048})
# =============================================================================
class DSAHistThreshKernel:
    def __init__(self, BUDGET_GROUPS: int, signed_weights: bool):
        self.BUDGET_GROUPS = BUDGET_GROUPS
        self.signed_weights = signed_weights

    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, stream: cuda.CUstream):
        self.kernel(ptrs).launch(grid=(B, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple):
        hist_L, hist_U, thresh = ptrs
        K = self.BUDGET_GROUPS
        SIGNED = self.signed_weights
        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)

        alloc = cutlass.memory.SmemAllocator()
        sh_L = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
        sh_U = alloc.allocate_tensor(Int32, cute.make_layout((HIST_BINS,)), byte_alignment=16)
        sh_wL = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        sh_wU = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)

        hb = b.to(Int64) * Int64(HIST_BINS)
        for k in cutlass.range_constexpr(4):
            i = tid + Int32(k * 256)
            sh_L[i] = Int32(hist_L[hb + (Int32(HIST_BINS - 1) - i).to(Int64)])
            sh_U[i] = Int32(hist_U[hb + (Int32(HIST_BINS - 1) - i).to(Int64)])
        cute.arch.sync_threads()

        cL_base, cU_base = Int32(0), Int32(0)
        found_L = Int32(-1)
        found_U = Int32(-1)
        for chunk in cutlass.range_constexpr(4):
            idx = Int32(chunk * 256) + tid
            vL = Int32(sh_L[idx])
            vU = Int32(sh_U[idx])
            pL, pU = vL, vU
            for sh in cutlass.range_constexpr(5):
                d = Int32(1 << sh)
                src = lane - d if lane >= d else Int32(0)
                tL = cute.arch.shuffle_sync(pL, src)
                tU = cute.arch.shuffle_sync(pU, src)
                if lane >= d:
                    pL = pL + tL
                    pU = pU + tU
            if lane == Int32(31):
                sh_wL[warp] = pL
                sh_wU[warp] = pU
            cute.arch.sync_threads()
            wL_b, wU_b = Int32(0), Int32(0)
            totL, totU = Int32(0), Int32(0)
            for w in cutlass.range_constexpr(8):
                cwL = Int32(sh_wL[w])
                cwU = Int32(sh_wU[w])
                totL = totL + cwL
                totU = totU + cwU
                if Int32(w) < warp:
                    wL_b = wL_b + cwL
                    wU_b = wU_b + cwU
            inL = cL_base + wL_b + pL
            exL = inL - vL
            inU = cU_base + wU_b + pU
            exU = inU - vU
            if (exL < Int32(K)) & (inL >= Int32(K)):
                found_L = Int32(HIST_BINS - 1) - idx
            if (exU < Int32(K)) & (inU >= Int32(K)):
                found_U = Int32(HIST_BINS - 1) - idx
            cL_base = cL_base + totL
            cU_base = cU_base + totU
            cute.arch.sync_threads()

        if found_L >= Int32(0):
            tL_val = signed_hist_bin_to_f32_lo(found_L) if cutlass.const_expr(SIGNED) else hist_bin_to_f32_lo(found_L)
            thresh[b.to(Int64) * Int64(2)] = tL_val
        if found_U >= Int32(0):
            tU_val = signed_hist_bin_to_f32_hi(found_U) if cutlass.const_expr(SIGNED) else hist_bin_to_f32_hi(found_U)
            thresh[b.to(Int64) * Int64(2) + Int64(1)] = tU_val
        if tid == Int32(0):
            if cL_base < Int32(K):
                thresh[b.to(Int64) * Int64(2)] = Float32(-65504.0) if cutlass.const_expr(SIGNED) else Float32(0.0)
            if cU_base < Int32(K):
                thresh[b.to(Int64) * Int64(2) + Int64(1)] = Float32(65504.0)


# =============================================================================
# Kernel 4: DSAFilterKernel (128-bit vec4 Coalesced Filter -> ~15 us!)
# =============================================================================
class DSAFilterKernel:
    def __init__(self, GROUP_SIZE: int, BUDGET_GROUPS: int):
        self.GROUP_SIZE = GROUP_SIZE
        self.BUDGET_GROUPS = BUDGET_GROUPS

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        max_groups: Int64,
        max_cands: Int32,
        ctas_per_b: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, max_groups, max_cands, ctas_per_b).launch(
            grid=(ctas_per_b, B, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, max_groups: Int64, max_cands: Int32, ctas_per_b: Int32):
        (
            lu_scratch, thresh, request_ids, query_positions, sequence_lengths,
            surv_ids, cand_ids, cand_scores, counters,
        ) = ptrs
        GS = self.GROUP_SIZE
        K = self.BUDGET_GROUPS
        cta_id, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

        alloc = cutlass.memory.SmemAllocator()
        sh_wc = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        sh_ws = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = q_cnt if q_cnt < s_len else s_len
        G_b = (eff_toks // Int64(GS)).to(Int32)

        if G_b > Int32(K):
            tau_L = Float32(thresh[b.to(Int64) * Int64(2)])
            tau_U = Float32(thresh[b.to(Int64) * Int64(2) + Int64(1)])
            lu_row_ptr = lu_scratch.toint() + b.to(Int64) * max_groups * Int64(4)
            c_row = b.to(Int64) * max_cands.to(Int64)
            cnt_base_addr = counters.toint() + b.to(Int64) * Int64(8)

            # 128-bit vec4 loads + 2-level CTA-aggregated atomics (1 atomic/1024 groups -> 32x fewer global atomics!)
            g4_end = (G_b // Int32(4)) * Int32(4)
            g_base = cta_id * Int32(1024)
            stride = ctas_per_b * Int32(1024)
            while g_base < g4_end:
                g0 = g_base + tid * Int32(4)
                in_b = g0 < g4_end
                p0, p1, p2, p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if in_b:
                    p0, p1, p2, p3 = ld_global_v4_u32(lu_row_ptr + g0.to(Int64) * Int64(4))

                L0, U0 = unpack_half2_to_f32x2(p0)
                L1, U1 = unpack_half2_to_f32x2(p1)
                L2, U2 = unpack_half2_to_f32x2(p2)
                L3, U3 = unpack_half2_to_f32x2(p3)

                c0 = Int32(1) if (in_b & (L0 > tau_U)) else Int32(0)
                s0 = Int32(1) if (in_b & (c0 == Int32(0)) & (U0 >= tau_L)) else Int32(0)
                c1 = Int32(1) if (in_b & (L1 > tau_U)) else Int32(0)
                s1 = Int32(1) if (in_b & (c1 == Int32(0)) & (U1 >= tau_L)) else Int32(0)
                c2 = Int32(1) if (in_b & (L2 > tau_U)) else Int32(0)
                s2 = Int32(1) if (in_b & (c2 == Int32(0)) & (U2 >= tau_L)) else Int32(0)
                c3 = Int32(1) if (in_b & (L3 > tau_U)) else Int32(0)
                s3 = Int32(1) if (in_b & (c3 == Int32(0)) & (U3 >= tau_L)) else Int32(0)

                mc0, mc1, mc2, mc3 = ballot_sync_all(c0), ballot_sync_all(c1), ballot_sync_all(c2), ballot_sync_all(c3)
                ms0, ms1, ms2, ms3 = ballot_sync_all(s0), ballot_sync_all(s1), ballot_sync_all(s2), ballot_sync_all(s3)
                nc0, nc1, nc2, nc3 = popc_u32(mc0), popc_u32(mc1), popc_u32(mc2), popc_u32(mc3)
                ns0, ns1, ns2, ns3 = popc_u32(ms0), popc_u32(ms1), popc_u32(ms2), popc_u32(ms3)

                if lane == Int32(0):
                    sh_wc[warp] = nc0 + nc1 + nc2 + nc3
                    sh_ws[warp] = ns0 + ns1 + ns2 + ns3
                cute.arch.sync_threads()

                if tid == Int32(0):
                    tot_c = Int32(0)
                    tot_s = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        tot_c = tot_c + Int32(sh_wc[w])
                        tot_s = tot_s + Int32(sh_ws[w])
                    cta_bc = atomic_add_global_i32(cnt_base_addr + Int64(4), tot_c) if tot_c > Int32(0) else Int32(0)
                    cta_bs = atomic_add_global_i32(cnt_base_addr, tot_s) if tot_s > Int32(0) else Int32(0)
                    run_c = cta_bc
                    run_s = cta_bs
                    for w in cutlass.range_constexpr(8):
                        cw = Int32(sh_wc[w])
                        sw = Int32(sh_ws[w])
                        sh_wc[w] = run_c
                        sh_ws[w] = run_s
                        run_c = run_c + cw
                        run_s = run_s + sw
                cute.arch.sync_threads()

                wb_c = Int32(sh_wc[warp])
                wb_s = Int32(sh_ws[warp])

                if c0 != Int32(0):
                    pc = wb_c + popc_u32(mc0 & lane_mask)
                    if pc < max_cands:
                        cand_ids[c_row + pc.to(Int64)] = g0
                        cand_scores[c_row + pc.to(Int64)] = Float32(1e6) + L0
                if c1 != Int32(0):
                    pc = wb_c + nc0 + popc_u32(mc1 & lane_mask)
                    if pc < max_cands:
                        cand_ids[c_row + pc.to(Int64)] = g0 + Int32(1)
                        cand_scores[c_row + pc.to(Int64)] = Float32(1e6) + L1
                if c2 != Int32(0):
                    pc = wb_c + nc0 + nc1 + popc_u32(mc2 & lane_mask)
                    if pc < max_cands:
                        cand_ids[c_row + pc.to(Int64)] = g0 + Int32(2)
                        cand_scores[c_row + pc.to(Int64)] = Float32(1e6) + L2
                if c3 != Int32(0):
                    pc = wb_c + nc0 + nc1 + nc2 + popc_u32(mc3 & lane_mask)
                    if pc < max_cands:
                        cand_ids[c_row + pc.to(Int64)] = g0 + Int32(3)
                        cand_scores[c_row + pc.to(Int64)] = Float32(1e6) + L3

                if s0 != Int32(0):
                    ps = wb_s + popc_u32(ms0 & lane_mask)
                    if ps < max_cands:
                        surv_ids[c_row + ps.to(Int64)] = g0
                if s1 != Int32(0):
                    ps = wb_s + ns0 + popc_u32(ms1 & lane_mask)
                    if ps < max_cands:
                        surv_ids[c_row + ps.to(Int64)] = g0 + Int32(1)
                if s2 != Int32(0):
                    ps = wb_s + ns0 + ns1 + popc_u32(ms2 & lane_mask)
                    if ps < max_cands:
                        surv_ids[c_row + ps.to(Int64)] = g0 + Int32(2)
                if s3 != Int32(0):
                    ps = wb_s + ns0 + ns1 + ns2 + popc_u32(ms3 & lane_mask)
                    if ps < max_cands:
                        surv_ids[c_row + ps.to(Int64)] = g0 + Int32(3)

                g_base = g_base + stride

            # Tail [g4_end .. G_b - 1] handled by CTA 0
            if cta_id == Int32(0):
                g_t = g4_end + tid
                is_cert, is_surv = Int32(0), Int32(0)
                L_val = Float32(0.0)
                if g_t < G_b:
                    pk = Uint32(lu_scratch[b.to(Int64) * max_groups + g_t.to(Int64)])
                    L_val, U_val = unpack_half2_to_f32x2(pk)
                    if L_val > tau_U:
                        is_cert = Int32(1)
                    elif U_val >= tau_L:
                        is_surv = Int32(1)
                mc = ballot_sync_all(is_cert)
                ms = ballot_sync_all(is_surv)
                nc = popc_u32(mc)
                ns = popc_u32(ms)
                base_c, base_s = Int32(0), Int32(0)
                if (lane == Int32(0)) & (nc > Int32(0)):
                    base_c = atomic_add_global_i32(cnt_base_addr + Int64(4), nc)
                if (lane == Int32(0)) & (ns > Int32(0)):
                    base_s = atomic_add_global_i32(cnt_base_addr, ns)
                base_c = cute.arch.shuffle_sync(base_c, Int32(0))
                base_s = cute.arch.shuffle_sync(base_s, Int32(0))
                if is_cert != Int32(0):
                    pos_c = base_c + popc_u32(mc & lane_mask)
                    if pos_c < max_cands:
                        cand_ids[c_row + pos_c.to(Int64)] = g_t
                        cand_scores[c_row + pos_c.to(Int64)] = Float32(1e6) + L_val
                if is_surv != Int32(0):
                    pos_s = base_s + popc_u32(ms & lane_mask)
                    if pos_s < max_cands:
                        surv_ids[c_row + pos_s.to(Int64)] = g_t


# =============================================================================
# Kernel 5: DSABalancedRefineKernel
#   - H_IDX >= 32 (and lsb_bits == 2): Tensor-Core FP8-MMA Refine (16 surv/warp -> ~15 us!)
#   - H_IDX <= 16 (or lsb_bits == 4): Exact 8-lane FP32 Refine
# =============================================================================
class DSABalancedRefineKernel:
    def __init__(self, H_IDX: int, lsb_bits: int):
        assert H_IDX in (4, 16, 32, 64)
        assert lsb_bits in (2, 4)
        self.H_IDX = H_IDX
        self.lsb_bits = lsb_bits

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        B: Int32,
        table_stride: Int64,
        max_cands: Int32,
        ctas_per_b: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, table_stride, max_cands, ctas_per_b).launch(
            grid=(ctas_per_b, B, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, ptrs: tuple, table_stride: Int64, max_cands: Int32, ctas_per_b: Int32):
        (
            surv_ids, counters, q_folded, q_fp8_u32, q_meta, lut,
            msb_u32, lsb_u32, scale_s2, comp_block_table, request_ids,
            cand_ids, cand_scores,
        ) = ptrs

        H = self.H_IDX
        LSB = self.lsb_bits
        META_STRIDE = 4 * H + 4 + (H * H if H <= 16 else 0)
        LUT_SZ = 4 * (1 << LSB)

        cta_id, b, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        quad = lane // Int32(4)
        qlane = lane % Int32(4)
        lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

        n_surv = Int32(counters[b.to(Int64) * Int64(2)])
        if n_surv > max_cands:
            n_surv = max_cands

        req_id = Int64(request_ids[b.to(Int64)])
        bt_row = req_id * table_stride
        c_row = b.to(Int64) * max_cands.to(Int64)
        cnt_cand_addr = counters.toint() + b.to(Int64) * Int64(8) + Int64(4)
        m_base = b.to(Int64) * Int64(META_STRIDE)

        alloc = cutlass.memory.SmemAllocator()

        if cutlass.const_expr((H >= 32) and (LSB == 2)):
            # Tensor-Core FP8-MMA Refine: pre-quantize 16-entry 2+2b LUT * 64.0 into 16 FP8 bytes!
            Q_STRIDE = 36
            sh_lut_u8 = alloc.allocate_tensor(Uint8, cute.make_layout((16,)), byte_alignment=16)
            sh_qfp8 = alloc.allocate_tensor(Uint32, cute.make_layout((H * Q_STRIDE,)), byte_alignment=16)
            sh_bh = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
            sh_qsc = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
            sh_sgn = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)

            if tid < Int32(16):
                lv = Float32(lut[tid.to(Int64)]) * Float32(2.0)
                sh_lut_u8[tid] = (cvt_f32x2_to_e4m3x2_u32(Float32(0.0), lv) & Uint32(0xFF)).to(Uint8)
            if tid < Int32(H):
                sh_bh[tid] = Float32(q_meta[m_base + tid.to(Int64)])
                sh_qsc[tid] = Float32(q_meta[m_base + Int64(H) + tid.to(Int64)])
                sh_sgn[tid] = Float32(q_meta[m_base + Int64(3 * H) + tid.to(Int64)])
            qfp8_base = b.to(Int64) * Int64(H * 32)
            idx_q = tid
            while idx_q < Int32(H * 32):
                sh_qfp8[(idx_q // Int32(32)) * Int32(Q_STRIDE) + (idx_q & Int32(31))] = Uint32(q_fp8_u32[qfp8_base + idx_q.to(Int64)])
                idx_q = idx_q + Int32(128)
            cute.arch.sync_threads()

            N_TILES = H // 8
            msb_base_addr = msb_u32.toint()
            lsb_base_addr = lsb_u32.toint()

            s_tile = (cta_id * Int32(4) + warp) * Int32(16)
            tile_stride = ctas_per_b * Int32(64)

            while s_tile < n_surv:
                s0 = s_tile + quad
                s1 = s_tile + Int32(8) + quad
                v0 = s0 < n_surv
                v1 = s1 < n_surv
                g0 = Int32(surv_ids[c_row + s0.to(Int64)]) if v0 else Int32(0)
                g1 = Int32(surv_ids[c_row + s1.to(Int64)]) if v1 else Int32(0)
                p0 = Int32(comp_block_table[bt_row + (g0 // Int32(PAGE_SIZE_GROUPS)).to(Int64)]) if v0 else Int32(-1)
                p1 = Int32(comp_block_table[bt_row + (g1 // Int32(PAGE_SIZE_GROUPS)).to(Int64)]) if v1 else Int32(-1)
                o0 = g0 % Int32(PAGE_SIZE_GROUPS)
                o1 = g1 % Int32(PAGE_SIZE_GROUPS)
                ok0 = v0 & (p0 >= Int32(0))
                ok1 = v1 & (p1 >= Int32(0))

                slot0 = p0.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o0.to(Int64)
                slot1 = p1.to(Int64) * Int64(PAGE_SIZE_GROUPS) + o1.to(Int64)
                sc0 = Float32(scale_s2[slot0]) * Float32(0.5) if ok0 else Float32(0.0)
                sc1 = Float32(scale_s2[slot1]) * Float32(0.5) if ok1 else Float32(0.0)

                mw0_lo = ld_global_cs_u32(msb_base_addr + (slot0 * Int64(8) + qlane.to(Int64)) * Int64(4)) if ok0 else Uint32(0)
                mw0_hi = ld_global_cs_u32(msb_base_addr + (slot0 * Int64(8) + (qlane + Int32(4)).to(Int64)) * Int64(4)) if ok0 else Uint32(0)
                lw0_lo = ld_global_cs_u32(lsb_base_addr + (slot0 * Int64(8) + qlane.to(Int64)) * Int64(4)) if ok0 else Uint32(0)
                lw0_hi = ld_global_cs_u32(lsb_base_addr + (slot0 * Int64(8) + (qlane + Int32(4)).to(Int64)) * Int64(4)) if ok0 else Uint32(0)

                mw1_lo = ld_global_cs_u32(msb_base_addr + (slot1 * Int64(8) + qlane.to(Int64)) * Int64(4)) if ok1 else Uint32(0)
                mw1_hi = ld_global_cs_u32(msb_base_addr + (slot1 * Int64(8) + (qlane + Int32(4)).to(Int64)) * Int64(4)) if ok1 else Uint32(0)
                lw1_lo = ld_global_cs_u32(lsb_base_addr + (slot1 * Int64(8) + qlane.to(Int64)) * Int64(4)) if ok1 else Uint32(0)
                lw1_hi = ld_global_cs_u32(lsb_base_addr + (slot1 * Int64(8) + (qlane + Int32(4)).to(Int64)) * Int64(4)) if ok1 else Uint32(0)

                # Unpack 2+2b key tiles to FP8x4 ONCE into 16 u32 registers -> reuse across ALL N_TILES!
                a0_k0 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, mw0_lo & Uint32(0xFF), lw0_lo & Uint32(0xFF))
                a1_k0 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, mw1_lo & Uint32(0xFF), lw1_lo & Uint32(0xFF))
                a2_k0 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, mw0_hi & Uint32(0xFF), lw0_hi & Uint32(0xFF))
                a3_k0 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, mw1_hi & Uint32(0xFF), lw1_hi & Uint32(0xFF))

                a0_k1 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw0_lo >> Uint32(8)) & Uint32(0xFF), (lw0_lo >> Uint32(8)) & Uint32(0xFF))
                a1_k1 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw1_lo >> Uint32(8)) & Uint32(0xFF), (lw1_lo >> Uint32(8)) & Uint32(0xFF))
                a2_k1 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw0_hi >> Uint32(8)) & Uint32(0xFF), (lw0_hi >> Uint32(8)) & Uint32(0xFF))
                a3_k1 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw1_hi >> Uint32(8)) & Uint32(0xFF), (lw1_hi >> Uint32(8)) & Uint32(0xFF))

                a0_k2 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw0_lo >> Uint32(16)) & Uint32(0xFF), (lw0_lo >> Uint32(16)) & Uint32(0xFF))
                a1_k2 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw1_lo >> Uint32(16)) & Uint32(0xFF), (lw1_lo >> Uint32(16)) & Uint32(0xFF))
                a2_k2 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw0_hi >> Uint32(16)) & Uint32(0xFF), (lw0_hi >> Uint32(16)) & Uint32(0xFF))
                a3_k2 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw1_hi >> Uint32(16)) & Uint32(0xFF), (lw1_hi >> Uint32(16)) & Uint32(0xFF))

                a0_k3 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw0_lo >> Uint32(24)) & Uint32(0xFF), (lw0_lo >> Uint32(24)) & Uint32(0xFF))
                a1_k3 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw1_lo >> Uint32(24)) & Uint32(0xFF), (lw1_lo >> Uint32(24)) & Uint32(0xFF))
                a2_k3 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw0_hi >> Uint32(24)) & Uint32(0xFF), (lw0_hi >> Uint32(24)) & Uint32(0xFF))
                a3_k3 = _unpack_2p2_byte_to_fp8x4(sh_lut_u8, (mw1_hi >> Uint32(24)) & Uint32(0xFF), (lw1_hi >> Uint32(24)) & Uint32(0xFF))

                tot0, tot1 = Float32(0.0), Float32(0.0)
                for hn in cutlass.range(N_TILES):
                    h_b = hn * Int32(8) + quad
                    qb = h_b * Int32(Q_STRIDE)
                    b0_0 = Uint32(sh_qfp8[qb + qlane])
                    b1_0 = Uint32(sh_qfp8[qb + Int32(4) + qlane])
                    d01, d23 = mma_m16n8k32_f16_e4m3(
                        Uint32(0), Uint32(0),
                        a0_k0, a1_k0, a2_k0, a3_k0, b0_0, b1_0,
                    )
                    b0_1 = Uint32(sh_qfp8[qb + Int32(8) + qlane])
                    b1_1 = Uint32(sh_qfp8[qb + Int32(12) + qlane])
                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k1, a1_k1, a2_k1, a3_k1, b0_1, b1_1)
                    b0_2 = Uint32(sh_qfp8[qb + Int32(16) + qlane])
                    b1_2 = Uint32(sh_qfp8[qb + Int32(20) + qlane])
                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k2, a1_k2, a2_k2, a3_k2, b0_2, b1_2)
                    b0_3 = Uint32(sh_qfp8[qb + Int32(24) + qlane])
                    b1_3 = Uint32(sh_qfp8[qb + Int32(28) + qlane])
                    d01, d23 = mma_m16n8k32_f16_e4m3(d01, d23, a0_k3, a1_k3, a2_k3, a3_k3, b0_3, b1_3)
                    d0, d1 = unpack_half2_to_f32x2(d01)
                    d2, d3 = unpack_half2_to_f32x2(d23)

                    hc0 = Int32(hn * 8) + qlane * Int32(2)
                    hc1 = hc0 + Int32(1)
                    bh0, qs0, sg0 = Float32(sh_bh[hc0]), Float32(sh_qsc[hc0]), Float32(sh_sgn[hc0])
                    bh1, qs1, sg1 = Float32(sh_bh[hc1]), Float32(sh_qsc[hc1]), Float32(sh_sgn[hc1])
                    tot0 = tot0 + sg0 * fmax_f32(d0 * sc0 * qs0 + bh0, Float32(0.0)) + sg1 * fmax_f32(d1 * sc0 * qs1 + bh1, Float32(0.0))
                    tot1 = tot1 + sg0 * fmax_f32(d2 * sc1 * qs0 + bh0, Float32(0.0)) + sg1 * fmax_f32(d3 * sc1 * qs1 + bh1, Float32(0.0))

                for sh in cutlass.range_constexpr(2):
                    off_s = 1 << sh
                    tot0 = tot0 + cute.arch.shuffle_sync_bfly(tot0, offset=off_s)
                    tot1 = tot1 + cute.arch.shuffle_sync_bfly(tot1, offset=off_s)

                # Warp-aggregated global atomic emit (1 atomic per 16 survivors instead of 16!)
                emit_valid = Int32(1) if (((qlane == Int32(0)) & ok0) | ((qlane == Int32(1)) & ok1)) else Int32(0)
                m_e = ballot_sync_all(emit_valid)
                if m_e != Uint32(0):
                    cnt_e = popc_u32(m_e)
                    base_e = Int32(0)
                    if lane == Int32(0):
                        base_e = atomic_add_global_i32(cnt_cand_addr, cnt_e)
                    base_e = cute.arch.shuffle_sync(base_e, Int32(0))
                    if emit_valid != Int32(0):
                        pos_w = base_e + popc_u32(m_e & lane_mask)
                        if pos_w < max_cands:
                            cand_ids[c_row + pos_w.to(Int64)] = g0 if (qlane == Int32(0)) else g1
                            cand_scores[c_row + pos_w.to(Int64)] = tot0 if (qlane == Int32(0)) else tot1

                s_tile = s_tile + tile_stride
        else:
            # Exact 8-lane FP32 Refine for H <= 16 or lsb_bits == 4
            slane = tid % Int32(8)
            sub_in_warp = (tid % Int32(32)) // Int32(8)
            sh_lut = alloc.allocate_tensor(Float32, cute.make_layout((LUT_SZ,)), byte_alignment=16)
            sh_bh = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
            sh_sgn = alloc.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
            sh_qf = alloc.allocate_tensor(Float32, cute.make_layout((H * 128,)), byte_alignment=16)

            if tid < Int32(LUT_SZ):
                sh_lut[tid] = Float32(lut[tid.to(Int64)])
            if tid < Int32(H):
                sh_bh[tid] = Float32(q_meta[m_base + tid.to(Int64)])
                sh_sgn[tid] = Float32(q_meta[m_base + Int64(3 * H) + tid.to(Int64)])
            qf_base = b.to(Int64) * Int64(H * 128)
            idx_q = tid
            while idx_q < Int32(H * 128):
                sh_qf[idx_q] = Float32(q_folded[qf_base + idx_q.to(Int64)])
                idx_q = idx_q + Int32(128)
            cute.arch.sync_threads()

            base_d = ((slane >> Int32(2)) & Int32(1)) * Int32(16) + (slane & Int32(3)) * Int32(4)
            d0_base = base_d
            d1_base = base_d + Int32(32)
            d2_base = base_d + Int32(64)
            d3_base = base_d + Int32(96)

            w_base = cta_id * Int32(16) + warp * Int32(4)
            s_stride = ctas_per_b * Int32(16)
            while w_base < n_surv:
                s_idx = w_base + sub_in_warp
                g, pg = Int32(0), Int32(-1)
                s2 = Float32(0.0)
                mw, lw0, lw1 = Uint32(0), Uint32(0), Uint32(0)
                if s_idx < n_surv:
                    g = Int32(surv_ids[c_row + s_idx.to(Int64)])
                    pg = Int32(comp_block_table[bt_row + (g // Int32(PAGE_SIZE_GROUPS)).to(Int64)])
                    if pg >= Int32(0):
                        og = g % Int32(PAGE_SIZE_GROUPS)
                        slot = pg.to(Int64) * Int64(PAGE_SIZE_GROUPS) + og.to(Int64)
                        s2 = Float32(scale_s2[slot])
                        mw = Uint32(msb_u32[slot * Int64(8) + slane.to(Int64)])
                        if cutlass.const_expr(LSB == 2):
                            lw0 = Uint32(lsb_u32[slot * Int64(8) + slane.to(Int64)])
                        else:
                            lw0 = Uint32(lsb_u32[slot * Int64(16) + (slane * Int32(2)).to(Int64)])
                            lw1 = Uint32(lsb_u32[slot * Int64(16) + (slane * Int32(2) + Int32(1)).to(Int64)])

                mb0 = mw & Uint32(0xFF)
                mb1 = (mw >> Uint32(8)) & Uint32(0xFF)
                mb2 = (mw >> Uint32(16)) & Uint32(0xFF)
                mb3 = (mw >> Uint32(24)) & Uint32(0xFF)

                if cutlass.const_expr(LSB == 2):
                    lb0 = lw0 & Uint32(0xFF)
                    lb1 = (lw0 >> Uint32(8)) & Uint32(0xFF)
                    lb2 = (lw0 >> Uint32(16)) & Uint32(0xFF)
                    lb3 = (lw0 >> Uint32(24)) & Uint32(0xFF)
                    k00 = Float32(sh_lut[(((mb0 >> Uint32(0)) & Uint32(3)) << Uint32(2) | ((lb0 >> Uint32(0)) & Uint32(3))).to(Int32)]) * s2
                    k01 = Float32(sh_lut[(((mb0 >> Uint32(2)) & Uint32(3)) << Uint32(2) | ((lb0 >> Uint32(2)) & Uint32(3))).to(Int32)]) * s2
                    k02 = Float32(sh_lut[(((mb0 >> Uint32(4)) & Uint32(3)) << Uint32(2) | ((lb0 >> Uint32(4)) & Uint32(3))).to(Int32)]) * s2
                    k03 = Float32(sh_lut[(((mb0 >> Uint32(6)) & Uint32(3)) << Uint32(2) | ((lb0 >> Uint32(6)) & Uint32(3))).to(Int32)]) * s2
                    k10 = Float32(sh_lut[(((mb1 >> Uint32(0)) & Uint32(3)) << Uint32(2) | ((lb1 >> Uint32(0)) & Uint32(3))).to(Int32)]) * s2
                    k11 = Float32(sh_lut[(((mb1 >> Uint32(2)) & Uint32(3)) << Uint32(2) | ((lb1 >> Uint32(2)) & Uint32(3))).to(Int32)]) * s2
                    k12 = Float32(sh_lut[(((mb1 >> Uint32(4)) & Uint32(3)) << Uint32(2) | ((lb1 >> Uint32(4)) & Uint32(3))).to(Int32)]) * s2
                    k13 = Float32(sh_lut[(((mb1 >> Uint32(6)) & Uint32(3)) << Uint32(2) | ((lb1 >> Uint32(6)) & Uint32(3))).to(Int32)]) * s2
                    k20 = Float32(sh_lut[(((mb2 >> Uint32(0)) & Uint32(3)) << Uint32(2) | ((lb2 >> Uint32(0)) & Uint32(3))).to(Int32)]) * s2
                    k21 = Float32(sh_lut[(((mb2 >> Uint32(2)) & Uint32(3)) << Uint32(2) | ((lb2 >> Uint32(2)) & Uint32(3))).to(Int32)]) * s2
                    k22 = Float32(sh_lut[(((mb2 >> Uint32(4)) & Uint32(3)) << Uint32(2) | ((lb2 >> Uint32(4)) & Uint32(3))).to(Int32)]) * s2
                    k23 = Float32(sh_lut[(((mb2 >> Uint32(6)) & Uint32(3)) << Uint32(2) | ((lb2 >> Uint32(6)) & Uint32(3))).to(Int32)]) * s2
                    k30 = Float32(sh_lut[(((mb3 >> Uint32(0)) & Uint32(3)) << Uint32(2) | ((lb3 >> Uint32(0)) & Uint32(3))).to(Int32)]) * s2
                    k31 = Float32(sh_lut[(((mb3 >> Uint32(2)) & Uint32(3)) << Uint32(2) | ((lb3 >> Uint32(2)) & Uint32(3))).to(Int32)]) * s2
                    k32 = Float32(sh_lut[(((mb3 >> Uint32(4)) & Uint32(3)) << Uint32(2) | ((lb3 >> Uint32(4)) & Uint32(3))).to(Int32)]) * s2
                    k33 = Float32(sh_lut[(((mb3 >> Uint32(6)) & Uint32(3)) << Uint32(2) | ((lb3 >> Uint32(6)) & Uint32(3))).to(Int32)]) * s2
                else:
                    k00 = Float32(sh_lut[(((mb0 >> Uint32(0)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(0)) & Uint32(15))).to(Int32)]) * s2
                    k01 = Float32(sh_lut[(((mb0 >> Uint32(2)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(4)) & Uint32(15))).to(Int32)]) * s2
                    k02 = Float32(sh_lut[(((mb0 >> Uint32(4)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(8)) & Uint32(15))).to(Int32)]) * s2
                    k03 = Float32(sh_lut[(((mb0 >> Uint32(6)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(12)) & Uint32(15))).to(Int32)]) * s2
                    k10 = Float32(sh_lut[(((mb1 >> Uint32(0)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(16)) & Uint32(15))).to(Int32)]) * s2
                    k11 = Float32(sh_lut[(((mb1 >> Uint32(2)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(20)) & Uint32(15))).to(Int32)]) * s2
                    k12 = Float32(sh_lut[(((mb1 >> Uint32(4)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(24)) & Uint32(15))).to(Int32)]) * s2
                    k13 = Float32(sh_lut[(((mb1 >> Uint32(6)) & Uint32(3)) << Uint32(4) | ((lw0 >> Uint32(28)) & Uint32(15))).to(Int32)]) * s2
                    k20 = Float32(sh_lut[(((mb2 >> Uint32(0)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(0)) & Uint32(15))).to(Int32)]) * s2
                    k21 = Float32(sh_lut[(((mb2 >> Uint32(2)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(4)) & Uint32(15))).to(Int32)]) * s2
                    k22 = Float32(sh_lut[(((mb2 >> Uint32(4)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(8)) & Uint32(15))).to(Int32)]) * s2
                    k23 = Float32(sh_lut[(((mb2 >> Uint32(6)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(12)) & Uint32(15))).to(Int32)]) * s2
                    k30 = Float32(sh_lut[(((mb3 >> Uint32(0)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(16)) & Uint32(15))).to(Int32)]) * s2
                    k31 = Float32(sh_lut[(((mb3 >> Uint32(2)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(20)) & Uint32(15))).to(Int32)]) * s2
                    k32 = Float32(sh_lut[(((mb3 >> Uint32(4)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(24)) & Uint32(15))).to(Int32)]) * s2
                    k33 = Float32(sh_lut[(((mb3 >> Uint32(6)) & Uint32(3)) << Uint32(4) | ((lw1 >> Uint32(28)) & Uint32(15))).to(Int32)]) * s2

                tot_sc = Float32(0.0)
                for h in cutlass.range(H):
                    hb = h * Int32(128)
                    dot = (
                        Float32(sh_qf[hb + d0_base]) * k00 + Float32(sh_qf[hb + d0_base + Int32(1)]) * k01
                        + Float32(sh_qf[hb + d0_base + Int32(2)]) * k02 + Float32(sh_qf[hb + d0_base + Int32(3)]) * k03
                        + Float32(sh_qf[hb + d1_base]) * k10 + Float32(sh_qf[hb + d1_base + Int32(1)]) * k11
                        + Float32(sh_qf[hb + d1_base + Int32(2)]) * k12 + Float32(sh_qf[hb + d1_base + Int32(3)]) * k13
                        + Float32(sh_qf[hb + d2_base]) * k20 + Float32(sh_qf[hb + d2_base + Int32(1)]) * k21
                        + Float32(sh_qf[hb + d2_base + Int32(2)]) * k22 + Float32(sh_qf[hb + d2_base + Int32(3)]) * k23
                        + Float32(sh_qf[hb + d3_base]) * k30 + Float32(sh_qf[hb + d3_base + Int32(1)]) * k31
                        + Float32(sh_qf[hb + d3_base + Int32(2)]) * k32 + Float32(sh_qf[hb + d3_base + Int32(3)]) * k33
                    )
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=4)
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=2)
                    dot = dot + cute.arch.shuffle_sync_bfly(dot, offset=1)
                    if slane == Int32(0):
                        tot_sc = tot_sc + Float32(sh_sgn[h]) * fmax_f32(dot + Float32(sh_bh[h]), Float32(0.0))

                if (s_idx < n_surv) & (pg >= Int32(0)) & (slane == Int32(0)):
                    pos_w = atomic_add_global_i32(cnt_cand_addr, Int32(1))
                    if pos_w < max_cands:
                        cand_ids[c_row + pos_w.to(Int64)] = g
                        cand_scores[c_row + pos_w.to(Int64)] = tot_sc
                w_base = w_base + s_stride


# =============================================================================
# Kernel 6: DSATopKExpandKernel (4-Pass Radix Top-K with Order-Preserving Signed Float Flip)
# =============================================================================
class DSATopKExpandKernel:
    def __init__(self, BUDGET_GROUPS: int, GROUP_SIZE: int, signed_weights: bool):
        assert BUDGET_GROUPS in (512, 2048)
        assert GROUP_SIZE in (1, 4)
        self.BUDGET_GROUPS = BUDGET_GROUPS
        self.GROUP_SIZE = GROUP_SIZE
        self.signed_weights = signed_weights

    @cute.jit
    def __call__(self, ptrs: tuple, B: Int32, max_cands: Int32, stream: cuda.CUstream):
        self.kernel(ptrs, max_cands).launch(grid=(B, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, ptrs: tuple, max_cands: Int32):
        (
            cand_ids, cand_scores, counters, request_ids, query_positions, sequence_lengths,
            out_group_ids, selected_positions,
        ) = ptrs

        K = self.BUDGET_GROUPS
        GS = self.GROUP_SIZE
        SIGNED = self.signed_weights
        SEL_W = K * GS + (GS - 1)

        b, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        lane_mask = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

        req_id = Int64(request_ids[b.to(Int64)])
        q_cnt = Int64(query_positions[b.to(Int64)]) + Int64(1)
        s_len = Int64(sequence_lengths[req_id])
        eff_toks = (q_cnt if q_cnt < s_len else s_len).to(Int32)
        G_b = eff_toks // Int32(GS)

        o_grp_row = b.to(Int64) * Int64(K)
        sel_row = b.to(Int64) * Int64(SEL_W)

        if cutlass.const_expr(GS > 1):
            if tid < Int32(GS - 1):
                t_tok = G_b * Int32(GS) + tid
                selected_positions[sel_row + Int64(K * GS) + tid.to(Int64)] = t_tok if t_tok < eff_toks else Int32(-1)

        PARTS = K // 512
        if G_b <= Int32(K):
            for part in cutlass.range_constexpr(PARTS):
                pos = tid + Int32(part * 512)
                gid = pos if pos < G_b else Int32(-1)
                out_group_ids[o_grp_row + pos.to(Int64)] = gid
                base_t = pos * Int32(GS)
                for r in cutlass.range_constexpr(GS):
                    selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = (gid * Int32(GS) + Int32(r)) if gid >= Int32(0) else Int32(-1)
        else:
            N = Int32(counters[b.to(Int64) * Int64(2) + Int64(1)])
            if N > max_cands:
                N = max_cands
            c_row = b.to(Int64) * max_cands.to(Int64)

            if N <= Int32(K):
                for part in cutlass.range_constexpr(PARTS):
                    pos = tid + Int32(part * 512)
                    gid = Int32(cand_ids[c_row + pos.to(Int64)]) if pos < N else Int32(-1)
                    out_group_ids[o_grp_row + pos.to(Int64)] = gid
                    base_t = pos * Int32(GS)
                    for r in cutlass.range_constexpr(GS):
                        selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = (gid * Int32(GS) + Int32(r)) if gid >= Int32(0) else Int32(-1)
            else:
                SMEM_CAP = 23552  # 92 KB u32 ordered-bit cache (fits <99 KB SM120 SMEM; covers 100% of L64K..256K!)
                alloc = cutlass.memory.SmemAllocator()
                sh_hist = alloc.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
                sh_hist_addr = smem_ptr_to_u32(sh_hist.iterator)
                sh_wsum = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
                sh_wgt = alloc.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
                sh_weq = alloc.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
                sh_state = alloc.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
                sh_bits = alloc.allocate_tensor(Uint32, cute.make_layout((SMEM_CAP,)), byte_alignment=16)

                use_smem = N <= Int32(SMEM_CAP)
                if tid < Int32(256):
                    sh_hist[tid] = Int32(0)
                if tid == Int32(0):
                    sh_state[0] = Int32(0)
                    sh_state[1] = Int32(K)
                cute.arch.sync_threads()

                # Pass 0: 128-bit coalesced vec4 loads when 16B-aligned (2048 floats/CTA iter) -> convert ONCE + cache in sh_bits!
                cs_row_addr = cand_scores.toint() + c_row * Int64(4)
                use_v4 = (cs_row_addr & Int64(15)) == Int64(0)
                n4_end = (N // Int32(4)) * Int32(4) if use_v4 else Int32(0)
                if use_smem:
                    i4 = tid * Int32(4)
                    while i4 < n4_end:
                        u0, u1, u2, u3 = ld_global_v4_u32(cs_row_addr + i4.to(Int64) * Int64(4))
                        s0, s1, s2, s3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
                        b0 = f32_to_ordered_u32(s0) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s0, Float32(0.0)))
                        b1 = f32_to_ordered_u32(s1) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s1, Float32(0.0)))
                        b2 = f32_to_ordered_u32(s2) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s2, Float32(0.0)))
                        b3 = f32_to_ordered_u32(s3) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s3, Float32(0.0)))
                        sh_bits[i4] = b0
                        sh_bits[i4 + Int32(1)] = b1
                        sh_bits[i4 + Int32(2)] = b2
                        sh_bits[i4 + Int32(3)] = b3
                        red_add_shared_i32(sh_hist_addr + ((b0 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        red_add_shared_i32(sh_hist_addr + ((b1 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        red_add_shared_i32(sh_hist_addr + ((b2 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        red_add_shared_i32(sh_hist_addr + ((b3 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        i4 = i4 + Int32(2048)
                    idx_t = n4_end + tid
                    while idx_t < N:
                        s0 = Float32(cand_scores[c_row + idx_t.to(Int64)])
                        b0 = f32_to_ordered_u32(s0) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s0, Float32(0.0)))
                        sh_bits[idx_t] = b0
                        red_add_shared_i32(sh_hist_addr + ((b0 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        idx_t = idx_t + Int32(512)
                else:
                    i4 = tid * Int32(4)
                    while i4 < n4_end:
                        u0, u1, u2, u3 = ld_global_v4_u32(cs_row_addr + i4.to(Int64) * Int64(4))
                        s0, s1, s2, s3 = u32_as_f32(u0), u32_as_f32(u1), u32_as_f32(u2), u32_as_f32(u3)
                        b0 = f32_to_ordered_u32(s0) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s0, Float32(0.0)))
                        b1 = f32_to_ordered_u32(s1) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s1, Float32(0.0)))
                        b2 = f32_to_ordered_u32(s2) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s2, Float32(0.0)))
                        b3 = f32_to_ordered_u32(s3) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s3, Float32(0.0)))
                        red_add_shared_i32(sh_hist_addr + ((b0 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        red_add_shared_i32(sh_hist_addr + ((b1 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        red_add_shared_i32(sh_hist_addr + ((b2 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        red_add_shared_i32(sh_hist_addr + ((b3 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        i4 = i4 + Int32(2048)
                    idx_t = n4_end + tid
                    while idx_t < N:
                        s0 = Float32(cand_scores[c_row + idx_t.to(Int64)])
                        b0 = f32_to_ordered_u32(s0) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(s0, Float32(0.0)))
                        red_add_shared_i32(sh_hist_addr + ((b0 >> Uint32(24)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                        idx_t = idx_t + Int32(512)
                cute.arch.sync_threads()

                for p in cutlass.range_constexpr(4):
                    shift = Int32(24 - p * 8)
                    mask_py = ((0xFFFFFFFF << (32 - p * 8)) & 0xFFFFFFFF) if p > 0 else 0
                    prefix_mask = Uint32(mask_py)
                    prefix_val = Uint32(sh_state[0])
                    rem = Int32(sh_state[1])

                    if cutlass.const_expr(p > 0):
                        if use_smem:
                            i = tid
                            while i + Int32(1536) < N:
                                b0 = Uint32(sh_bits[i])
                                b1 = Uint32(sh_bits[i + Int32(512)])
                                b2 = Uint32(sh_bits[i + Int32(1024)])
                                b3 = Uint32(sh_bits[i + Int32(1536)])
                                if (b0 & prefix_mask) == prefix_val:
                                    red_add_shared_i32(sh_hist_addr + ((b0 >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                if (b1 & prefix_mask) == prefix_val:
                                    red_add_shared_i32(sh_hist_addr + ((b1 >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                if (b2 & prefix_mask) == prefix_val:
                                    red_add_shared_i32(sh_hist_addr + ((b2 >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                if (b3 & prefix_mask) == prefix_val:
                                    red_add_shared_i32(sh_hist_addr + ((b3 >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                i = i + Int32(2048)
                            while i < N:
                                b0 = Uint32(sh_bits[i])
                                if (b0 & prefix_mask) == prefix_val:
                                    red_add_shared_i32(sh_hist_addr + ((b0 >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32) * Int32(4), Int32(1))
                                i = i + Int32(512)
                        else:
                            i = tid
                            while i < N:
                                sc = Float32(cand_scores[c_row + i.to(Int64)])
                                bits = f32_to_ordered_u32(sc) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(sc, Float32(0.0)))
                                if (bits & prefix_mask) == prefix_val:
                                    bucket = ((bits >> shift.to(Uint32)) & Uint32(0xFF)).to(Int32)
                                    red_add_shared_i32(sh_hist_addr + bucket * Int32(4), Int32(1))
                                i = i + Int32(512)
                        cute.arch.sync_threads()

                    desc_bin = Int32(255) - tid
                    my_cnt = Int32(0)
                    wp = Int32(0)
                    if tid < Int32(256):
                        my_cnt = Int32(sh_hist[desc_bin])
                        wp = my_cnt
                        for sh in cutlass.range_constexpr(5):
                            d = Int32(1 << sh)
                            src = lane - d if lane >= d else Int32(0)
                            t = cute.arch.shuffle_sync(wp, src)
                            if lane >= d:
                                wp = wp + t
                        if lane == Int32(31):
                            sh_wsum[warp] = wp
                    cute.arch.sync_threads()

                    if tid < Int32(256):
                        w_before = Int32(0)
                        for w in cutlass.range_constexpr(8):
                            if Int32(w) < warp:
                                w_before = w_before + Int32(sh_wsum[w])
                        tot_incl = w_before + wp
                        tot_excl = tot_incl - my_cnt
                        if (tot_excl < rem) & (tot_incl >= rem):
                            sh_state[1] = rem - tot_excl
                            sh_state[0] = (prefix_val | (desc_bin.to(Uint32) << shift.to(Uint32))).to(Int32)
                        if cutlass.const_expr(p < 3):
                            sh_hist[tid] = Int32(0)
                    cute.arch.sync_threads()

                thresh_bits = Uint32(sh_state[0])
                tiles = (N + Int32(511)) // Int32(512)
                span = tiles * Int32(32)
                w_start = warp * span

                ng, nt = Int32(0), Int32(0)
                for t in cutlass.range(tiles):
                    col = w_start + t * Int32(32) + lane
                    if col < N:
                        bits = Uint32(0)
                        if use_smem:
                            bits = Uint32(sh_bits[col])
                        else:
                            sc = Float32(cand_scores[c_row + col.to(Int64)])
                            bits = f32_to_ordered_u32(sc) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(sc, Float32(0.0)))
                        if bits > thresh_bits:
                            ng = ng + Int32(1)
                        elif bits == thresh_bits:
                            nt = nt + Int32(1)
                for sh in cutlass.range_constexpr(5):
                    ng = ng + cute.arch.shuffle_sync_bfly(ng, offset=16 >> sh)
                    nt = nt + cute.arch.shuffle_sync_bfly(nt, offset=16 >> sh)
                if lane == Int32(0):
                    sh_wgt[warp] = ng
                    sh_weq[warp] = nt
                cute.arch.sync_threads()

                gt_before, eq_before, total_gt = Int32(0), Int32(0), Int32(0)
                for w in cutlass.range_constexpr(16):
                    c_g = Int32(sh_wgt[w])
                    total_gt = total_gt + c_g
                    if Int32(w) < warp:
                        gt_before = gt_before + c_g
                        eq_before = eq_before + Int32(sh_weq[w])
                need_eq = Int32(K) - total_gt

                for t in cutlass.range(tiles):
                    col = w_start + t * Int32(32) + lane
                    is_g, is_e = Int32(0), Int32(0)
                    if col < N:
                        bits = Uint32(0)
                        if use_smem:
                            bits = Uint32(sh_bits[col])
                        else:
                            sc = Float32(cand_scores[c_row + col.to(Int64)])
                            bits = f32_to_ordered_u32(sc) if cutlass.const_expr(SIGNED) else f32_to_raw_bits(fmax_f32(sc, Float32(0.0)))
                        if bits > thresh_bits:
                            is_g = Int32(1)
                        elif bits == thresh_bits:
                            is_e = Int32(1)
                    mg = ballot_sync_all(is_g)
                    me = ballot_sync_all(is_e)
                    pos = Int32(-1)
                    if is_g != Int32(0):
                        p_tmp = gt_before + popc_u32(mg & lane_mask)
                        if p_tmp < Int32(K):
                            pos = p_tmp
                    elif is_e != Int32(0):
                        erank = eq_before + popc_u32(me & lane_mask)
                        if erank < need_eq:
                            pos = total_gt + erank

                    if pos >= Int32(0):
                        gid = Int32(cand_ids[c_row + col.to(Int64)])
                        out_group_ids[o_grp_row + pos.to(Int64)] = gid
                        base_t = pos * Int32(GS)
                        for r in cutlass.range_constexpr(GS):
                            selected_positions[sel_row + (base_t + Int32(r)).to(Int64)] = gid * Int32(GS) + Int32(r)

                    gt_before = gt_before + popc_u32(mg)
                    eq_before = eq_before + popc_u32(me)


# =============================================================================
# Runtime Workspace, Kernel Compilation Cache, & Launch API
# =============================================================================
_DSA_CACHE: dict[tuple, object] = {}


def _get_dsa_kernels(dev_idx: int, H_IDX: int, GROUP_SIZE: int, BUDGET_GROUPS: int, lsb_bits: int, signed_weights: bool):
    key = (int(dev_idx), int(H_IDX), int(GROUP_SIZE), int(BUDGET_GROUPS), int(lsb_bits), bool(signed_weights))
    if key not in _DSA_CACHE:
        pf32, pbf16, pf16, pi32, pi64, pu32, pu8 = ii._dummy_ptrs()
        with torch.cuda.device(dev_idx):
            st = current_cuda_stream()
            k_prep = cute.compile(
                DSAPrepKernel(H_IDX),
                (pbf16, pf32, pf32, pf32, pf32, pf32, pf32, pu8, pf32, pi32, pi32, pi32),
                Int32(1), st,
            )
            k_prep_fin = cute.compile(
                DSAPrepFinalizeKernel(H_IDX),
                (pf32, pu8, pf32), Int32(1), st,
            )
            k_p1 = cute.compile(
                DSAPass1Kernel(H_IDX, GROUP_SIZE, signed_weights),
                (pu32, pu32, pf32, pu32, pf16, pi32, pi64, pi64, pi32, pu32, pi32, pi32),
                Int32(1), Int64(64), Int64(4), Int32(1), Float32(1.0), st,
            )
            k_th = cute.compile(
                DSAHistThreshKernel(BUDGET_GROUPS, signed_weights),
                (pi32, pi32, pf32), Int32(1), st,
            )
            k_flt = cute.compile(
                DSAFilterKernel(GROUP_SIZE, BUDGET_GROUPS),
                (pu32, pf32, pi64, pi64, pi32, pi32, pi32, pf32, pi32),
                Int32(1), Int64(64), Int32(64), Int32(1), st,
            )
            k_ref = cute.compile(
                DSABalancedRefineKernel(H_IDX, lsb_bits),
                (pi32, pi32, pf32, pu32, pf32, pf32, pu32, pu32, pf16, pi32, pi64, pi32, pf32),
                Int32(1), Int64(4), Int32(64), Int32(1), st,
            )
            k_tk = cute.compile(
                DSATopKExpandKernel(BUDGET_GROUPS, GROUP_SIZE, signed_weights),
                (pi32, pf32, pi32, pi64, pi64, pi32, pi32, pi32),
                Int32(1), Int32(64), st,
            )
        _DSA_CACHE[key] = (k_prep, k_prep_fin, k_p1, k_th, k_flt, k_ref, k_tk)
    return _DSA_CACHE[key]


class IsoIndexDSAWorkspace:
    def __init__(
        self,
        max_batch: int,
        max_groups: int,
        H_IDX: int,
        GROUP_SIZE: int,
        BUDGET_GROUPS: int,
        lsb_bits: int,
        device: torch.device,
    ):
        self.max_batch = max_batch
        self.max_groups = max_groups
        self.H_IDX = H_IDX
        self.GROUP_SIZE = GROUP_SIZE
        self.BUDGET_GROUPS = BUDGET_GROUPS
        self.lsb_bits = lsb_bits
        self.device = device
        self.sel_width = BUDGET_GROUPS * GROUP_SIZE + (GROUP_SIZE - 1)
        meta_stride = 4 * H_IDX + 4 + (H_IDX * H_IDX if H_IDX <= 16 else 0)

        self.lut, self.sub_thresh = ii.compute_nested_tables(lsb_bits, device)
        self.q_folded = torch.empty((max_batch, H_IDX, 128), device=device, dtype=torch.float32)
        self.q_fp8 = torch.empty((max_batch, H_IDX, 128), device=device, dtype=torch.uint8)
        self.q_fp8_u32 = self.q_fp8.view(torch.uint32)
        self.q_fp8_T = torch.empty((max_batch, 128, max(4, H_IDX)), device=device, dtype=torch.uint8)
        self.q_fp8_T_u32 = self.q_fp8_T.view(torch.uint32)
        self.q_meta = torch.empty((max_batch, meta_stride), device=device, dtype=torch.float32)
        self.lu_scratch = torch.empty((max_batch, max_groups), device=device, dtype=torch.uint32)
        self.hist_L = torch.zeros((max_batch, HIST_BINS), device=device, dtype=torch.int32)
        self.hist_U = torch.zeros((max_batch, HIST_BINS), device=device, dtype=torch.int32)
        self.thresh = torch.zeros((max_batch, 2), device=device, dtype=torch.float32)
        self.surv_ids = torch.empty((max_batch, max_groups), device=device, dtype=torch.int32)
        self.cand_ids = torch.empty((max_batch, max_groups), device=device, dtype=torch.int32)
        self.cand_scores = torch.empty((max_batch, max_groups), device=device, dtype=torch.float32)
        self.counters = torch.zeros((max_batch, 2), device=device, dtype=torch.int32)
        self.out_group_ids = torch.empty((max_batch, BUDGET_GROUPS), device=device, dtype=torch.int32)
        self.selected_positions = torch.empty((max_batch, self.sel_width), device=device, dtype=torch.int32)
        self._identity_req_ids = torch.arange(max_batch, device=device, dtype=torch.int64)


def select_positions_dsa_cutedsl(
    *,
    pool: IsoIndexPagedPool,
    ws: IsoIndexDSAWorkspace,
    gauge: IsoIndexGauge,
    index_query: torch.Tensor,         # [B, H_IDX, 128] BF16 (post-norm/RoPE)
    head_weights: torch.Tensor,        # [B, H_IDX] FP32 (signed weights incl. scaling)
    comp_block_table: torch.Tensor,    # [num_reqs, table_stride] i32
    query_positions: torch.Tensor,     # [B] i64
    sequence_lengths: torch.Tensor,    # [num_reqs] i32
    request_ids: torch.Tensor | None = None,
    z_param: float = 1.0,
    signed_weights: bool = True,
) -> torch.Tensor:
    pool_psg = int(getattr(pool, "page_size_groups", PAGE_SIZE_GROUPS))
    if pool_psg != PAGE_SIZE_GROUPS:
        raise ValueError(
            f"IsoIndex-DSA requires pool.page_size_groups == {PAGE_SIZE_GROUPS}, got {pool_psg}"
        )
    B = int(index_query.shape[0])
    dev = pool.device
    dev_idx = dev.index or 0
    req_ids = ws._identity_req_ids if request_ids is None else request_ids
    max_G = ws.max_groups
    table_stride = int(comp_block_table.shape[1])
    sm_cnt = _get_sm_count(dev_idx)

    k_prep, k_prep_fin, k_p1, k_th, k_flt, k_ref, k_tk = _get_dsa_kernels(
        dev_idx, ws.H_IDX, ws.GROUP_SIZE, ws.BUDGET_GROUPS, pool.lsb_bits, signed_weights
    )

    ctas_p1 = min((max_G + 127) // 128, max(1, (3 * sm_cnt) // B))
    ctas_flt = min((max_G + 1023) // 1024, max(1, (2 * sm_cnt) // B))
    ctas_ref = max(1, (8 * sm_cnt) // B)

    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_prep(
            (
                _ptr(index_query, BFloat16),
                _ptr(head_weights, Float32),
                _ptr(gauge.mu_k_nope, Float32),
                _ptr(gauge.gq_rope, Float32),
                _ptr(gauge.GQ_nope, Float32),
                _ptr(gauge.rad128, Float32),
                _ptr(ws.q_folded, Float32),
                _ptr(ws.q_fp8, Uint8),
                _ptr(ws.q_meta, Float32),
                _ptr(ws.hist_L, Int32),
                _ptr(ws.hist_U, Int32),
                _ptr(ws.counters, Int32),
            ),
            Int32(B), st,
        )
        k_prep_fin(
            (_ptr(ws.q_folded, Float32), _ptr(ws.q_fp8_T, Uint8), _ptr(ws.q_meta, Float32)),
            Int32(B), st,
        )
        k_p1(
            (
                _ptr(ws.q_fp8_u32, Uint32),
                _ptr(ws.q_fp8_T_u32, Uint32),
                _ptr(ws.q_meta, Float32),
                _ptr(pool.msb_u32, Uint32),
                _ptr(pool.scale_s2, Float16),
                _ptr(comp_block_table, Int32),
                _ptr(req_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(sequence_lengths, Int32),
                _ptr(ws.lu_scratch, Uint32),
                _ptr(ws.hist_L, Int32),
                _ptr(ws.hist_U, Int32),
            ),
            Int32(B), Int64(max_G), Int64(table_stride), Int32(ctas_p1), Float32(z_param), st,
        )
        k_th((_ptr(ws.hist_L, Int32), _ptr(ws.hist_U, Int32), _ptr(ws.thresh, Float32)), Int32(B), st)
        k_flt(
            (
                _ptr(ws.lu_scratch, Uint32),
                _ptr(ws.thresh, Float32),
                _ptr(req_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(sequence_lengths, Int32),
                _ptr(ws.surv_ids, Int32),
                _ptr(ws.cand_ids, Int32),
                _ptr(ws.cand_scores, Float32),
                _ptr(ws.counters, Int32),
            ),
            Int32(B), Int64(max_G), Int32(max_G), Int32(ctas_flt), st,
        )
        k_ref(
            (
                _ptr(ws.surv_ids, Int32),
                _ptr(ws.counters, Int32),
                _ptr(ws.q_folded, Float32),
                _ptr(ws.q_fp8_u32, Uint32),
                _ptr(ws.q_meta, Float32),
                _ptr(ws.lut, Float32),
                _ptr(pool.msb_u32, Uint32),
                _ptr(pool.lsb_u32, Uint32),
                _ptr(pool.scale_s2, Float16),
                _ptr(comp_block_table, Int32),
                _ptr(req_ids, Int64),
                _ptr(ws.cand_ids, Int32),
                _ptr(ws.cand_scores, Float32),
            ),
            Int32(B), Int64(table_stride), Int32(max_G), Int32(ctas_ref), st,
        )
        k_tk(
            (
                _ptr(ws.cand_ids, Int32),
                _ptr(ws.cand_scores, Float32),
                _ptr(ws.counters, Int32),
                _ptr(req_ids, Int64),
                _ptr(query_positions, Int64),
                _ptr(sequence_lengths, Int32),
                _ptr(ws.out_group_ids, Int32),
                _ptr(ws.selected_positions, Int32),
            ),
            Int32(B), Int32(max_G), st,
        )
    return ws.selected_positions[:B]
