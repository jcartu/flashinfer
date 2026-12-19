"""Modular CuTe DSL device helpers for Phase B pre-FFN attention-output tail stages.

Implements the complete pre-FFN pipeline in pure native CuTe DSL (0 raw .cu files):
  1. `run_woa_tile`   : Fused invRoPE (precomputed split FP32 cos/sin) + grouped FP16-MMA wo_a
                        (uneven 7 k-parts at M<=8, even 8 k-parts at M>8) + finish_woa MXFP8 quant.
  2. `run_wob_tile`   : Adaptive-ks MXFP8 QMMA wo_b (ks=24 for TP=3 M<=48, ks=16 otherwise)
                        + finish_wob BF16 pack & chunk-completion trigger.
  3. `run_xa_chunk`   : Zero-fence -0.0 Push-v2 Attention PCIe AllReduce (1-shot M<=16, 2-shot M>=17,
                        world_size in {1, 3, 4}, canonical rank order).
  4. `run_owna_slice` : Chunk-pipelined Post-Attn mHC (`resid1`, `xc`) + SMEM-staged `fn [24, 20480]`
                        projection (`mixp` + `sq_r1` + `sq_xc`).
  5. `run_mix_tile`   : Per-token FFN mHC (`ffn_pre`, `ffn_post`, Sinkhorn-20 `ffn_comb`) with early
                        `rs[tok]` release so J_XNORM overlaps concurrently with Sinkhorn-20.
  6. `run_xnorm_task` : Single-pass fused Pre-FFN RMSNorm + BF16 y_norm + dual-layout MXFP8 quant.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_i32,
    ld_shared_u32,
    ld_shared_v4_f32,
    st_global_i32,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_f32,
)
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_f32,
    ld_shared_v4_u32,
    st_global_f32,
    st_global_u8,
    st_global_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32

from ._intrinsics import (
    atom_add_acq_rel_gpu_i32,
    bf_round_f32,
    cp_async16_hint_u32,
    cp_async16_u32,
    cp_async_commit,
    cp_async_wait_all,
    cp_async_wait_group_1,
    cvt_bf16x2_to_f16x2_vec,
    cvt_e4m3x4_to_f16x2x2,
    evict_first_policy_pure,
    ex2_approx_f32,
    f16_mma_m16n8k16_f32,
    f32_tf32_lo,
    f32_to_tf32,
    fast_rcp_f32,
    fast_sqrt_nonneg_f32,
    ld_global_ca_u32,
    ld_global_ca_v4_u32,
    ld_global_ca_v8_u32,
    ld_global_cg_bf16_to_f32,
    ld_global_cg_f32,
    ld_global_cg_f32_ro,
    ld_global_cg_i32,
    ld_global_cg_u32,
    ld_global_cg_v4_f32,
    ld_global_cg_v4_u32,
    ld_global_cs_u32_ro,
    ld_global_ef_v8_u32_ro,
    ld_global_nc_bf16_to_f32,
    ld_global_nc_f32_ro,
    ld_global_nc_u8_zext_u32_ro,
    ld_global_nc_u32_ro,
    ld_shared_v2_u32,
    ldmatrix_x4_u32,
    mma_mxf8_mxf8_m16n8k32_imm,
    pack8_nonzero,
    pack_bf16x2_rn,
    pow2_ceil_ue8m0_and_inv,
    quad_max_f32,
    quad_sum_f32,
    red_global_add_f32,
    red_global_add_v4_f32,
    rsqrt_approx_f32,
    spin_wait_ge_u32,
    st_global_cg_bf16_from_f32,
    st_global_cg_f32,
    st_global_cg_i32,
    st_global_cg_v4_f32,
    st_global_cg_v4_u32,
    st_global_v4_u32,
    st_relaxed_sys_v4_u32,
    st_release_gpu_u32,
    tf32_mma_m16n8k8_f32,
    u32_bits_to_f32,
    unpack_bf16x2_fast,
    warp_reduce_max_f32,
    warp_reduce_sum_f32,
)
from ._layout import (
    LAYER_HC,
    LAYER_HDIM,
    LAYER_HIDDEN,
    LAYER_HIDDEN_K128,
    LAYER_HIDDEN_K32,
    LAYER_MAX_WOB_KPARTS,
    LAYER_MIX,
    LAYER_MIX_STRIDE,
    LAYER_OAK,
    LAYER_OAK_K128,
    LAYER_ROPE_DIM,
    LAYER_ROPE_HALF,
    LAYER_SINKHORN_ITERS,
    LAYER_THREADS,
    LAYER_WOA_EVEN_PARTS,
    LAYER_WOA_UNEVEN_PARTS,
)
from ._push_v2 import (
    PUSH_V2_CHUNK_COLS,
    PUSH_V2_CHUNK_VECS,
    PUSH_V2_CHUNKS,
    PUSH_V2_TWO_SHOT_W0_MIN_M,
    finalize_steer_coeffs,
    load_peer_bases,
    pub_chunk_byte_off,
    push_v2_poll_and_reduce_v4,
    push_v2_poll_s1_v4,
    push_v2_send_peers_v4,
    push_v2_stage0_base_bytes,
    push_v2_stage1_base_bytes,
    select_peer_base,
)


@cute.jit
def _is_tok_valid_mask(smem_tok_valid: Int32, tok: Int32) -> Int32:
    word_idx = tok >> Int32(5)
    bit_idx = (tok & Int32(31)).to(Uint32)
    w = ld_shared_i32(smem_tok_valid + (word_idx << Int32(2))).to(Uint32)
    return Int32(1) if (w & (Uint32(1) << bit_idx)) != Uint32(0) else Int32(0)


@cute.jit
def _apply_inv_rope_v4(
    u0: Uint32,
    u1: Uint32,
    u2: Uint32,
    u3: Uint32,
    cos_sin_base: Int64,
    tok: Int32,
    head_d: Int32,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Apply inverse RoPE to 8 BF16 elements (4 pairs) when head_d >= 448."""
    o0, o1, o2, o3 = u0, u1, u2, u3
    if head_d >= Int32(LAYER_HDIM - LAYER_ROPE_DIM):
        p0 = (head_d - Int32(LAYER_HDIM - LAYER_ROPE_DIM)) >> Int32(1)
        row_cs = cos_sin_base + Int64(tok * Int32(LAYER_ROPE_DIM) + p0) * Int64(4)
        c0, c1, c2, c3 = ld_global_cg_v4_f32(row_cs)
        s0, s1, s2, s3 = ld_global_cg_v4_f32(row_cs + Int64(LAYER_ROPE_HALF * 4))

        xe, xo = unpack_bf16x2_fast(u0)
        o0 = pack_bf16x2_rn(xe * c0 + xo * s0, xo * c0 - xe * s0)
        xe, xo = unpack_bf16x2_fast(u1)
        o1 = pack_bf16x2_rn(xe * c1 + xo * s1, xo * c1 - xe * s1)
        xe, xo = unpack_bf16x2_fast(u2)
        o2 = pack_bf16x2_rn(xe * c2 + xo * s2, xo * c2 - xe * s2)
        xe, xo = unpack_bf16x2_fast(u3)
        o3 = pack_bf16x2_rn(xe * c3 + xo * s3, xo * c3 - xe * s3)
    return o0, o1, o2, o3


@cute.jit
def _transpose_mma_16x8_tail(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    lane: Int32,
) -> tuple[Float32, Float32, Float32, Float32]:
    """Transpose 16x8 MMA fragment into 4 contiguous rows per lane."""
    i_quad = (lane >> Int32(2)) & Int32(3)
    p = (i_quad & Int32(1)) != Int32(0)
    q2 = (i_quad & Int32(2)) != Int32(0)
    r0 = cute.arch.shuffle_sync_bfly(a0 if p else a1, offset=4)
    r1 = cute.arch.shuffle_sync_bfly(a2 if p else a3, offset=4)
    b0 = r0 if p else a0
    b1 = a1 if p else r0
    b2 = r1 if p else a2
    b3 = a3 if p else r1
    w0 = cute.arch.shuffle_sync_bfly(b0 if q2 else b2, offset=8)
    w1 = cute.arch.shuffle_sync_bfly(b1 if q2 else b3, offset=8)
    v0 = w0 if q2 else b0
    v1 = w1 if q2 else b1
    v2 = b2 if q2 else w0
    v3 = b3 if q2 else w1
    return v0, v1, v2, v3


@cute.jit
def _scatter_mma_v4_f32(
    dst_base: Int64,
    ld_elems: Int32,
    row_base: Int32,
    tg_first: Int32,
    tg_cnt: Int32,
    tt_off: Int32,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    lane: Int32,
) -> None:
    """Transpose 16x8 MMA fragment into 4 contiguous rows per lane and emit 128-bit red.global.add.v4.f32."""
    v0, v1, v2, v3 = _transpose_mma_16x8_tail(a0, a1, a2, a3, lane)
    tok_local = (
        tt_off + ((lane & Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
    )
    if tok_local < tg_cnt:
        row_q = ((lane >> Int32(4)) << Int32(2)) + (
            ((lane >> Int32(3)) & Int32(1)) << Int32(3)
        )
        dst = dst_base + Int64(
            (tg_first + tok_local) * ld_elems + row_base + row_q
        ) * Int64(4)
        red_global_add_v4_f32(dst, v0, v1, v2, v3)


@cute.jit
def run_woa_tile(
    rb: Int32,
    kp: Int32,
    tg: Int32,
    m_live: Int32,
    o_stride: Int32,
    wob_rbs_per_kp: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    g: Int32,
    q: Int32,
    smem_base: Int32,
    smem_flag: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    o_attn_base: Int64,
    cos_sin_base: Int64,
    wo_a_vals_base: Int64,
    wo_a_sfa_base: Int64,
    *,
    oa_dim: cutlass.Constexpr,
    tg_size: cutlass.Constexpr,
    max_tgs: cutlass.Constexpr,
    woa_uneven: cutlass.Constexpr,
    ws_off_zacc: cutlass.Constexpr,
    ws_off_z_fp8_ptx: cutlass.Constexpr,
    ws_off_z_sf_u32: cutlass.Constexpr,
    ws_off_woa_arrive: cutlass.Constexpr,
    ws_off_woa_group_ready: cutlass.Constexpr,
) -> None:
    """Execute one (rb=64 rows, kp, tg) invRoPE + double-buffered cp.async/ldmatrix FP16-MMA wo_a (+ finish_woa)."""
    tg_first = tg * Int32(tg_size)
    tg_cnt = cutlass.min(Int32(tg_size), m_live - tg_first)
    woa_k_parts = LAYER_WOA_UNEVEN_PARTS if woa_uneven else LAYER_WOA_EVEN_PARTS

    if cutlass.const_expr(woa_uneven):
        k_stages = Int32(5) if kp < Int32(4) else Int32(4)
        kb_begin = (
            kp * Int32(5) if kp < Int32(4) else Int32(20) + (kp - Int32(4)) * Int32(4)
        )
    else:
        k_stages = Int32(4)
        kb_begin = kp * Int32(4)

    # Grouped wo_a: each 1024-row output group (16 blocks of 64) reads 8 heads * 512 = 4096 cols.
    o_group = rb >> Int32(4)
    o_group_col = o_group * Int32(LAYER_OAK)

    # 8 warps = sub_half (0..1) x n16 (0..3) covering 64 output rows:
    # - tg_size in (8, 16): sub_half splits s=(0,1) vs (2,3) over single 4 KiB K128 o_attn stage
    # - tg_size == 32 (OTOK=32 on r96): sub_half splits tokens 0..15 vs 16..31 (0 zacc atomic collision
    #   and 2x less wo_a HBM weight traffic!), staging 32x64 FP16 (4 KiB) per K64 half!
    sub_half = warp >> Int32(2)
    n16 = warp & Int32(3)
    if cutlass.const_expr(tg_size == 32):
        tok_base = sub_half << Int32(4)
        has_t0 = Int32(1) if tok_base < tg_cnt else Int32(0)
        has_t1 = Int32(1) if (tok_base + Int32(8)) < tg_cnt else Int32(0)
        local_tok0 = (tok_base + g) if (tok_base + g) < tg_cnt else (tg_cnt - Int32(1))
        local_tok1 = (
            (tok_base + Int32(8) + g)
            if (tok_base + Int32(8) + g) < tg_cnt
            else (tg_cnt - Int32(1))
        )
    else:
        tok_base = Int32(0)
        has_t0 = Int32(1) if tg_cnt > Int32(0) else Int32(0)
        has_t1 = (
            Int32(1)
            if (cutlass.const_expr(tg_size == 16) and tg_cnt > Int32(8))
            else Int32(0)
        )
        local_tok0 = g if g < tg_cnt else (tg_cnt - Int32(1))
        local_tok1 = (Int32(8) + g) if (Int32(8) + g) < tg_cnt else (tg_cnt - Int32(1))

    row_base = rb * Int32(64) + n16 * Int32(16)
    row_a = row_base + g
    m_tile = row_base >> Int32(7)
    r4 = (row_base >> Int32(5)) & Int32(3)
    r32_a = row_a & Int32(31)
    r32_b = r32_a + Int32(8)

    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    b0_acc = Float32(0.0)
    b1_acc = Float32(0.0)
    b2_acc = Float32(0.0)
    b3_acc = Float32(0.0)

    if tg_cnt > Int32(0):
        # Compact 20 KiB SMEM layout (keeps total CTA SMEM < 24 KiB -> 2 CTAs/SM + full 80 KiB L1!):
        #   smem_base + 0..4095       : 4 KiB o_attn FP16 staging ([<=16, 128] or [<=32, 64])
        #   smem_base + 4096..20479   : 2x8 KiB double-buffered XOR-swizzled wo_a E4M3 weights [64, 128]
        r_loc0 = tid >> Int32(3)  # 0..31
        c16_cp = tid & Int32(7)  # 0..7
        dst_cp0 = (r_loc0 << Int32(7)) + ((c16_cp ^ (r_loc0 & Int32(7))) << Int32(4))
        src_cp0 = (
            wo_a_vals_base
            + Int64(rb * Int32(64) + r_loc0) * Int64(LAYER_OAK)
            + Int64(c16_cp << Int32(4))
        )
        src_cp1 = src_cp0 + Int64(32 * LAYER_OAK)
        pol = evict_first_policy_pure()

        # Prologue: issue stage 0 asynchronously!
        w_smem_base = smem_base + Int32(4096)
        k_byte0 = Int64(kb_begin) * Int64(128)
        if cutlass.const_expr(max_tgs > 1):
            cp_async16_u32(w_smem_base + dst_cp0, src_cp0 + k_byte0)
            cp_async16_u32(w_smem_base + Int32(4096) + dst_cp0, src_cp1 + k_byte0)
        else:
            cp_async16_hint_u32(w_smem_base + dst_cp0, src_cp0 + k_byte0, pol)
            cp_async16_hint_u32(
                w_smem_base + Int32(4096) + dst_cp0, src_cp1 + k_byte0, pol
            )
        cp_async_commit()

        sfa_a_base = wo_a_sfa_base + Int64(
            ((m_tile * Int32(LAYER_OAK_K128)) * Int32(32) + r32_a) * Int32(4) + r4
        ) * Int64(4)
        sfa_b_base = wo_a_sfa_base + Int64(
            ((m_tile * Int32(LAYER_OAK_K128)) * Int32(32) + r32_b) * Int32(4) + r4
        ) * Int64(4)
        row_m = (n16 << Int32(4)) + (lane & Int32(15))
        r8 = lane & Int32(7)
        lane_hi16 = lane >> Int32(4)

        if cutlass.const_expr(tg_size == 32):
            bt_tok_base0 = smem_base + (local_tok0 << Int32(7)) + (q << Int32(3))
            bt_tok_base1 = smem_base + (local_tok1 << Int32(7)) + (q << Int32(3))
            o_local_t = tid >> Int32(3)  # 0..31
            o_v_col = tid & Int32(7)  # 0..7
        else:
            bt_tok_base0 = smem_base + (local_tok0 << Int32(8)) + (q << Int32(3))
            bt_tok_base1 = smem_base + (local_tok1 << Int32(8)) + (q << Int32(3))
            o_local_t = tid >> Int32(4)  # 0..15
            o_v_col = tid & Int32(15)  # 0..15

        o_tok = tg_first + o_local_t
        o_tok_valid = (
            _is_tok_valid_mask(smem_tok_valid, o_tok)
            if o_local_t < tg_cnt
            else Int32(0)
        )
        o_tok_row_off = o_tok.to(Int64) * o_stride.to(Int64) + o_group_col.to(Int64)

        for kb_off in cutlass.range(k_stages, unroll=1):
            kb = kb_begin + kb_off
            # Issue next weight stage into opposite 8 KiB buffer!
            if kb_off + Int32(1) < k_stages:
                next_buf = w_smem_base + (((kb_off + Int32(1)) & Int32(1)) << Int32(13))
                k_byte_n = Int64(kb + Int32(1)) * Int64(128)
                if cutlass.const_expr(max_tgs > 1):
                    cp_async16_u32(next_buf + dst_cp0, src_cp0 + k_byte_n)
                    cp_async16_u32(next_buf + Int32(4096) + dst_cp0, src_cp1 + k_byte_n)
                else:
                    cp_async16_hint_u32(next_buf + dst_cp0, src_cp0 + k_byte_n, pol)
                    cp_async16_hint_u32(
                        next_buf + Int32(4096) + dst_cp0, src_cp1 + k_byte_n, pol
                    )
                cp_async_commit()

            # Stage first (or only) o_attn slice + invRoPE -> FP16 into 4 KiB SMEM (overlapped with cp.async!)
            if o_local_t < tg_cnt:
                u0 = Uint32(0)
                u1 = Uint32(0)
                u2 = Uint32(0)
                u3 = Uint32(0)
                if o_tok_valid != Int32(0):
                    k_global = (kb << Int32(7)) + (o_v_col << Int32(3))
                    o_off = (o_tok_row_off + k_global.to(Int64)) << Int64(1)
                    u0, u1, u2, u3 = ld_global_cg_v4_u32(o_attn_base + o_off)
                    u0, u1, u2, u3 = _apply_inv_rope_v4(
                        u0,
                        u1,
                        u2,
                        u3,
                        cos_sin_base,
                        o_tok,
                        k_global & Int32(LAYER_HDIM - 1),
                    )
                st_shared_v4_u32(
                    smem_base + (tid << Int32(4)),
                    cvt_bf16x2_to_f16x2_vec(u0),
                    cvt_bf16x2_to_f16x2_vec(u1),
                    cvt_bf16x2_to_f16x2_vec(u2),
                    cvt_bf16x2_to_f16x2_vec(u3),
                )

            if cutlass.const_expr(max_tgs > 1):
                sfa_a = ld_global_nc_u32_ro(sfa_a_base + Int64(kb) * Int64(128 * 4))
                sfa_b = ld_global_nc_u32_ro(sfa_b_base + Int64(kb) * Int64(128 * 4))
            else:
                sfa_a = ld_global_cs_u32_ro(sfa_a_base + Int64(kb) * Int64(128 * 4))
                sfa_b = ld_global_cs_u32_ro(sfa_b_base + Int64(kb) * Int64(128 * 4))

            if kb_off + Int32(1) < k_stages:
                cp_async_wait_group_1()
            else:
                cp_async_wait_all()
            cute.arch.sync_threads()

            cur_buf = w_smem_base + ((kb_off & Int32(1)) << Int32(13))

            if cutlass.const_expr(tg_size == 32):
                for kh in cutlass.range_constexpr(2):
                    if kh == 1:
                        if o_local_t < tg_cnt:
                            u0 = Uint32(0)
                            u1 = Uint32(0)
                            u2 = Uint32(0)
                            u3 = Uint32(0)
                            if o_tok_valid != Int32(0):
                                k_global = (
                                    (kb << Int32(7)) + Int32(64) + (o_v_col << Int32(3))
                                )
                                o_off = (o_tok_row_off + k_global.to(Int64)) << Int64(1)
                                u0, u1, u2, u3 = ld_global_cg_v4_u32(
                                    o_attn_base + o_off
                                )
                                u0, u1, u2, u3 = _apply_inv_rope_v4(
                                    u0,
                                    u1,
                                    u2,
                                    u3,
                                    cos_sin_base,
                                    o_tok,
                                    k_global & Int32(LAYER_HDIM - 1),
                                )
                            st_shared_v4_u32(
                                smem_base + (tid << Int32(4)),
                                cvt_bf16x2_to_f16x2_vec(u0),
                                cvt_bf16x2_to_f16x2_vec(u1),
                                cvt_bf16x2_to_f16x2_vec(u2),
                                cvt_bf16x2_to_f16x2_vec(u3),
                            )
                        cute.arch.sync_threads()

                    if has_t0 != Int32(0):
                        for s_off in cutlass.range_constexpr(2):
                            s_idx = Int32(kh * 2 + s_off)
                            c16_m = (s_idx << Int32(1)) | lane_hi16
                            v0, v1, v2, v3 = ldmatrix_x4_u32(
                                cur_buf
                                + (row_m << Int32(7))
                                + ((c16_m ^ r8) << Int32(4))
                            )
                            bt_s0 = bt_tok_base0 + Int32(s_off * 64)
                            wa0, wa2 = cvt_e4m3x4_to_f16x2x2(v0)
                            wa1, wa3 = cvt_e4m3x4_to_f16x2x2(v1)
                            x0, x1 = ld_shared_v2_u32(bt_s0)
                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                x0,
                                x1,
                            )
                            e0 = Float32(0.0)
                            e1 = Float32(0.0)
                            e2 = Float32(0.0)
                            e3 = Float32(0.0)
                            if has_t1 != Int32(0):
                                bt_s1 = bt_tok_base1 + Int32(s_off * 64)
                                y0, y1 = ld_shared_v2_u32(bt_s1)
                                e0, e1, e2, e3 = f16_mma_m16n8k16_f32(
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    wa0,
                                    wa1,
                                    wa2,
                                    wa3,
                                    y0,
                                    y1,
                                )

                            wa0, wa2 = cvt_e4m3x4_to_f16x2x2(v2)
                            wa1, wa3 = cvt_e4m3x4_to_f16x2x2(v3)
                            x0, x1 = ld_shared_v2_u32(bt_s0 + Int32(32))
                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                d0, d1, d2, d3, wa0, wa1, wa2, wa3, x0, x1
                            )
                            if has_t1 != Int32(0):
                                bt_s1 = bt_tok_base1 + Int32(s_off * 64)
                                y0, y1 = ld_shared_v2_u32(bt_s1 + Int32(32))
                                e0, e1, e2, e3 = f16_mma_m16n8k16_f32(
                                    e0, e1, e2, e3, wa0, wa1, wa2, wa3, y0, y1
                                )

                            sh_bits = Uint32((kh * 2 + s_off) * 8)
                            sw_a = u32_bits_to_f32(
                                ((sfa_a >> sh_bits) & Uint32(0xFF)) << Uint32(23)
                            )
                            sw_b = u32_bits_to_f32(
                                ((sfa_b >> sh_bits) & Uint32(0xFF)) << Uint32(23)
                            )
                            a0 = a0 + d0 * sw_a
                            a1 = a1 + d1 * sw_a
                            a2 = a2 + d2 * sw_b
                            a3 = a3 + d3 * sw_b
                            if has_t1 != Int32(0):
                                b0_acc = b0_acc + e0 * sw_a
                                b1_acc = b1_acc + e1 * sw_a
                                b2_acc = b2_acc + e2 * sw_b
                                b3_acc = b3_acc + e3 * sw_b
                    if cutlass.const_expr(kh == 0):
                        cute.arch.sync_threads()
                    elif kb_off + Int32(1) < k_stages:
                        cute.arch.sync_threads()
            else:
                for s_off in cutlass.range_constexpr(2):
                    s_idx = (sub_half << Int32(1)) + Int32(s_off)
                    c16_m = (s_idx << Int32(1)) | lane_hi16
                    v0, v1, v2, v3 = ldmatrix_x4_u32(
                        cur_buf + (row_m << Int32(7)) + ((c16_m ^ r8) << Int32(4))
                    )
                    bt_s0 = bt_tok_base0 + (s_idx << Int32(6))
                    wa0, wa2 = cvt_e4m3x4_to_f16x2x2(v0)
                    wa1, wa3 = cvt_e4m3x4_to_f16x2x2(v1)
                    x0, x1 = ld_shared_v2_u32(bt_s0)
                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        wa0,
                        wa1,
                        wa2,
                        wa3,
                        x0,
                        x1,
                    )
                    e0 = Float32(0.0)
                    e1 = Float32(0.0)
                    e2 = Float32(0.0)
                    e3 = Float32(0.0)
                    if cutlass.const_expr(tg_size == 16):
                        if has_t1 != Int32(0):
                            bt_s1 = bt_tok_base1 + (s_idx << Int32(6))
                            y0, y1 = ld_shared_v2_u32(bt_s1)
                            e0, e1, e2, e3 = f16_mma_m16n8k16_f32(
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                y0,
                                y1,
                            )

                    wa0, wa2 = cvt_e4m3x4_to_f16x2x2(v2)
                    wa1, wa3 = cvt_e4m3x4_to_f16x2x2(v3)
                    x0, x1 = ld_shared_v2_u32(bt_s0 + Int32(32))
                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, wa0, wa1, wa2, wa3, x0, x1
                    )
                    if cutlass.const_expr(tg_size == 16):
                        if has_t1 != Int32(0):
                            bt_s1 = bt_tok_base1 + (s_idx << Int32(6))
                            y0, y1 = ld_shared_v2_u32(bt_s1 + Int32(32))
                            e0, e1, e2, e3 = f16_mma_m16n8k16_f32(
                                e0, e1, e2, e3, wa0, wa1, wa2, wa3, y0, y1
                            )

                    sh_bits = (s_idx << Int32(3)).to(Uint32)
                    sw_a = u32_bits_to_f32(
                        ((sfa_a >> sh_bits) & Uint32(0xFF)) << Uint32(23)
                    )
                    sw_b = u32_bits_to_f32(
                        ((sfa_b >> sh_bits) & Uint32(0xFF)) << Uint32(23)
                    )
                    a0 = a0 + d0 * sw_a
                    a1 = a1 + d1 * sw_a
                    a2 = a2 + d2 * sw_b
                    a3 = a3 + d3 * sw_b
                    if cutlass.const_expr(tg_size == 16):
                        if has_t1 != Int32(0):
                            b0_acc = b0_acc + e0 * sw_a
                            b1_acc = b1_acc + e1 * sw_a
                            b2_acc = b2_acc + e2 * sw_b
                            b3_acc = b3_acc + e3 * sw_b

                if kb_off + Int32(1) < k_stages:
                    cute.arch.sync_threads()

        zacc_base = ws_base + Int64(ws_off_zacc)
        if has_t0 != Int32(0):
            _scatter_mma_v4_f32(
                zacc_base,
                Int32(oa_dim),
                row_base,
                tg_first,
                tg_cnt,
                tok_base,
                a0,
                a1,
                a2,
                a3,
                lane,
            )
        if cutlass.const_expr(tg_size >= 16):
            if has_t1 != Int32(0):
                _scatter_mma_v4_f32(
                    zacc_base,
                    Int32(oa_dim),
                    row_base,
                    tg_first,
                    tg_cnt,
                    tok_base + Int32(8),
                    b0_acc,
                    b1_acc,
                    b2_acc,
                    b3_acc,
                    lane,
                )

    cute.arch.sync_threads()
    if tid == Int32(0):
        arr_addr = (
            ws_base
            + Int64(ws_off_woa_arrive)
            + Int64(rb * Int32(max_tgs) + tg) * Int64(4)
        )
        prev = atom_add_acq_rel_gpu_i32(arr_addr, Int32(1))
        if prev == Int32(woa_k_parts - 1):
            st_global_cg_i32(arr_addr, Int32(0))
            st_shared_i32(smem_flag, Int32(1))
        else:
            st_shared_i32(smem_flag, Int32(0))
    cute.arch.sync_threads()

    # finish_woa: BF16-round, clear zacc in-place via __stcg, MXFP8-quantize -> z_fp8_ptx + z_sf_u32
    if ld_shared_i32(smem_flag) == Int32(1):
        oa_k128 = oa_dim // 128
        kb_z = rb >> Int32(1)
        half_in_k128 = rb & Int32(1)
        w_tok = warp >> Int32(1)  # 0..3
        w_half = warp & Int32(1)  # 0..1 (32-col MXFP8 block within rb's 64 cols)
        s_in_k128 = half_in_k128 * Int32(2) + w_half  # 0..3
        col = rb * Int32(64) + w_half * Int32(32) + lane

        t_pass = Int32(0)
        while t_pass < tg_cnt:
            lt = t_pass + w_tok
            if lt < tg_cnt:
                tok = tg_first + lt
                z_ptr = (
                    ws_base
                    + Int64(ws_off_zacc)
                    + Int64(tok * Int32(oa_dim) + col) * Int64(4)
                )
                zv = bf_round_f32(ld_global_cg_f32(z_ptr))
                st_global_cg_f32(z_ptr, Float32(0.0))
                amax = warp_reduce_max_f32(fabs_f32(zv))
                sf, inv_s = pow2_ceil_ue8m0_and_inv(amax * Float32(1.0 / 448.0))
                q0 = cvt_f32_to_e4m3(zv * inv_s)
                q1 = cute.arch.shuffle_sync_down(q0, offset=1)
                q2 = cute.arch.shuffle_sync_down(q0, offset=2)
                q3 = cute.arch.shuffle_sync_down(q0, offset=3)
                if (lane & Int32(3)) == Int32(0):
                    p4 = (
                        q0 | (q1 << Uint32(8)) | (q2 << Uint32(16)) | (q3 << Uint32(24))
                    )
                    q_dst = (lane & Int32(15)) >> Int32(2)
                    hi_dst = lane >> Int32(4)
                    ptx_word = (
                        ((tok * Int32(oa_k128) + kb_z) * Int32(4) + q_dst) * Int32(8)
                        + s_in_k128 * Int32(2)
                        + hi_dst
                    )
                    st_global_u32(
                        ws_base + Int64(ws_off_z_fp8_ptx) + Int64(ptx_word) * Int64(4),
                        p4,
                    )
                if lane == Int32(0):
                    st_global_u8(
                        ws_base
                        + Int64(ws_off_z_sf_u32)
                        + Int64((tok * Int32(oa_k128) + kb_z) * Int32(4) + s_in_k128),
                        Uint8(sf),
                    )
            t_pass = t_pass + Int32(4)
        cute.arch.sync_threads()
        if tid == Int32(0):
            wob_kp = rb // wob_rbs_per_kp
            atom_add_acq_rel_gpu_i32(
                ws_base
                + Int64(ws_off_woa_group_ready)
                + Int64(tg * Int32(LAYER_MAX_WOB_KPARTS) + wob_kp) * Int64(4),
                Int32(1),
            )


@cute.jit
def run_wob_tile(
    rb: Int32,
    kp: Int32,
    tg: Int32,
    m_tokens: Int32,
    m_live: Int32,
    live_tgs: Int32,
    wob_k_parts: Int32,
    wob_k128_per_part: Int32,
    wob_rbs_per_kp: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    g: Int32,
    q: Int32,
    rank: Int32,
    smem_base: Int32,
    smem_flag: Int32,
    smem_epoch: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    wo_b_vals_base: Int64,
    wo_b_sfa_base: Int64,
    peer_ptrs_base: Int64,
    *,
    oa_dim: cutlass.Constexpr,
    tg_size: cutlass.Constexpr,
    max_tgs: cutlass.Constexpr,
    world_size: cutlass.Constexpr,
    max_rows: cutlass.Constexpr,
    inbox_max_rows: cutlass.Constexpr,
    pub_slot_bytes: cutlass.Constexpr,
    two_shot_w0_min: cutlass.Constexpr,
    ws_off_z_fp8_ptx: cutlass.Constexpr,
    ws_off_z_sf_u32: cutlass.Constexpr,
    ws_off_y_wob_acc: cutlass.Constexpr,
    ws_off_y_wob_local: cutlass.Constexpr,
    ws_off_y_attn: cutlass.Constexpr,
    ws_off_woa_group_ready: cutlass.Constexpr,
    ws_off_wob_arrive: cutlass.Constexpr,
    ws_off_wob_chunk_done: cutlass.Constexpr,
) -> Int32:
    """Execute one (rb=64 rows, kp, tg) double-buffered cp.async/ldmatrix MXFP8 wo_b job.

    Zero k_half global atomic collision across all regimes:
      - tg_size == 8 (or tg_cnt <= 8): sub_half splits K32 (0,1) vs (2,3) and reduces in SMEM
        before a single coalesced 128-bit red.global.add.v4.f32!
      - tg_size == 16 (tg_cnt > 8): sub_half splits tokens 0..7 vs 8..15 (disjoint red4 targets,
        1 MMA pass/warp across 320 CTAs!).
      - tg_size == 32 (OTOK=32 on r96): sub_half splits tokens (0..7, 16..23) vs (8..15, 24..31),
        reusing every double-buffered wo_b weight byte across 32 tokens with 0 atomic collision!
    """
    if tid == Int32(0):
        spin_wait_ge_u32(
            ws_base
            + Int64(ws_off_woa_group_ready)
            + Int64(tg * Int32(LAYER_MAX_WOB_KPARTS) + kp) * Int64(4),
            wob_rbs_per_kp.to(Uint32),
        )
    cute.arch.sync_threads()

    tg_first = tg * Int32(tg_size)
    tg_cnt = cutlass.min(Int32(tg_size), m_live - tg_first)
    chunk_k = rb >> Int32(1)
    half_in_chunk = rb & Int32(1)
    sub_half = warp >> Int32(2)  # 0 or 1
    local_w = warp & Int32(3)  # 0..3 (16 rows each -> 64 rows)

    oa_k128 = oa_dim // 128
    row0 = rb * Int32(64) + (local_w << Int32(4))
    sf0_row = (
        (half_in_chunk << Int32(6))
        + (local_w << Int32(4))
        + g
        + (lane & Int32(1)) * Int32(8)
    )
    sf0_lane_off = (sf0_row & Int32(31)) * Int32(4) + ((sf0_row >> Int32(5)) & Int32(3))

    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    e0 = Float32(0.0)
    e1 = Float32(0.0)
    e2 = Float32(0.0)
    e3 = Float32(0.0)

    if tg_cnt > Int32(0):
        # Double-buffered 2x8 KiB cp.async weight staging at smem_base + 0..16383,
        # plus 4 KiB SMEM reduction scratch at smem_base + 16384..20479 (fits 20 KiB union!).
        r_loc0 = tid >> Int32(3)  # 0..31
        c16_cp = tid & Int32(7)  # 0..7
        dst_cp0 = (r_loc0 << Int32(7)) + ((c16_cp ^ (r_loc0 & Int32(7))) << Int32(4))
        src_cp0 = (
            wo_b_vals_base
            + Int64(rb * Int32(64) + r_loc0) * Int64(oa_dim)
            + Int64(c16_cp << Int32(4))
        )
        src_cp1 = src_cp0 + Int64(32 * oa_dim)
        pol = evict_first_policy_pure()

        sl_base = kp * wob_k128_per_part
        # Prologue: issue stage 0 into buffer 0 asynchronously!
        k_byte0 = Int64(sl_base) * Int64(128)
        if cutlass.const_expr(max_tgs > 1):
            cp_async16_u32(smem_base + dst_cp0, src_cp0 + k_byte0)
            cp_async16_u32(smem_base + Int32(4096) + dst_cp0, src_cp1 + k_byte0)
        else:
            cp_async16_hint_u32(smem_base + dst_cp0, src_cp0 + k_byte0, pol)
            cp_async16_hint_u32(
                smem_base + Int32(4096) + dst_cp0, src_cp1 + k_byte0, pol
            )
        cp_async_commit()

        sfa_ot_base = wo_b_sfa_base + Int64(chunk_k * Int32(oa_k128 * 128)) * Int64(4)
        row_m = (local_w << Int32(4)) + (lane & Int32(15))
        r8 = lane & Int32(7)
        lane_hi16 = lane >> Int32(4)

        if cutlass.const_expr(tg_size == 8):
            act_tok0 = tg_first + (g if g < tg_cnt else (tg_cnt - Int32(1)))
            act_fp8_base0 = (
                ws_base
                + Int64(ws_off_z_fp8_ptx)
                + Int64(act_tok0 * Int32(oa_k128 * 32) + q * Int32(8)) * Int64(4)
                + Int64(sub_half << Int32(4))
            )
            act_sf_base0 = (
                ws_base
                + Int64(ws_off_z_sf_u32)
                + Int64(act_tok0 * Int32(oa_k128)) * Int64(4)
            )
            for sl_off in cutlass.range(wob_k128_per_part, unroll=1):
                k128_sl = sl_base + sl_off
                if sl_off + Int32(1) < wob_k128_per_part:
                    next_buf = smem_base + (
                        ((sl_off + Int32(1)) & Int32(1)) << Int32(13)
                    )
                    k_byte_n = Int64(k128_sl + Int32(1)) * Int64(128)
                    cp_async16_hint_u32(next_buf + dst_cp0, src_cp0 + k_byte_n, pol)
                    cp_async16_hint_u32(
                        next_buf + Int32(4096) + dst_cp0, src_cp1 + k_byte_n, pol
                    )
                    cp_async_commit()

                b0, b1, b2, b3 = ld_global_ca_v4_u32(
                    act_fp8_base0 + Int64(k128_sl) * Int64(32 * 4)
                )
                sfb0 = ld_global_ca_u32(act_sf_base0 + Int64(k128_sl) * Int64(4))
                sfa_sl = sfa_ot_base + Int64(k128_sl) * Int64(128 * 4)
                sfa0 = ld_global_cs_u32_ro(sfa_sl + Int64(sf0_lane_off) * Int64(4))
                if sl_off + Int32(1) < wob_k128_per_part:
                    cp_async_wait_group_1()
                else:
                    cp_async_wait_all()
                cute.arch.sync_threads()

                cur_buf = smem_base + ((sl_off & Int32(1)) << Int32(13))
                if sub_half == Int32(0):
                    for s in cutlass.range_constexpr(2):
                        c16_m = Int32(s << 1) | lane_hi16
                        w0, w1, w2, w3 = ldmatrix_x4_u32(
                            cur_buf + (row_m << Int32(7)) + ((c16_m ^ r8) << Int32(4))
                        )
                        bx0 = b0 if s == 0 else b2
                        bx1 = b1 if s == 0 else b3
                        a0, a1, a2, a3 = mma_mxf8_mxf8_m16n8k32_imm(
                            a0, a1, a2, a3, w0, w1, w2, w3, bx0, bx1, sfa0, sfb0, s, s
                        )
                else:
                    for s_off in cutlass.range_constexpr(2):
                        s = s_off + 2
                        c16_m = Int32(s << 1) | lane_hi16
                        w0, w1, w2, w3 = ldmatrix_x4_u32(
                            cur_buf + (row_m << Int32(7)) + ((c16_m ^ r8) << Int32(4))
                        )
                        bx0 = b0 if s_off == 0 else b2
                        bx1 = b1 if s_off == 0 else b3
                        a0, a1, a2, a3 = mma_mxf8_mxf8_m16n8k32_imm(
                            a0, a1, a2, a3, w0, w1, w2, w3, bx0, bx1, sfa0, sfb0, s, s
                        )
                cute.arch.sync_threads()

            # SMEM reduction of sub_half=0 + sub_half=1 -> ONE single coalesced red4!
            v0, v1, v2, v3 = _transpose_mma_16x8_tail(a0, a1, a2, a3, lane)
            tok_l = ((lane & Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
            row_q = (
                (local_w << Int32(4))
                + ((lane >> Int32(4)) << Int32(2))
                + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
            )
            red_ptr = (
                smem_base + Int32(16384) + ((tok_l * Int32(64) + row_q) << Int32(2))
            )
            if sub_half != Int32(0) and tok_l < tg_cnt:
                st_shared_v4_f32(red_ptr, v0, v1, v2, v3)
            cute.arch.sync_threads()
            if sub_half == Int32(0) and tok_l < tg_cnt:
                u0, u1, u2, u3 = ld_shared_v4_f32(red_ptr)
                dst_y = (
                    ws_base
                    + Int64(ws_off_y_wob_acc)
                    + Int64(
                        (tg_first + tok_l) * Int32(LAYER_HIDDEN)
                        + rb * Int32(64)
                        + row_q
                    )
                    * Int64(4)
                )
                red_global_add_v4_f32(dst_y, v0 + u0, v1 + u1, v2 + u2, v3 + u3)

        elif cutlass.const_expr(tg_size == 16):
            # Disjoint token split: warps 0..3 -> tokens 0..7, warps 4..7 -> tokens 8..15
            # (zero k_half atomic collision and 1 MMA pass/warp across 320 CTAs!).
            tt0 = sub_half << Int32(3)
            has_t0 = Int32(1) if tt0 < tg_cnt else Int32(0)
            act_tok0 = tg_first + (
                (tt0 + g) if (tt0 + g) < tg_cnt else (tg_cnt - Int32(1))
            )
            act_fp8_base0 = (
                ws_base
                + Int64(ws_off_z_fp8_ptx)
                + Int64(act_tok0 * Int32(oa_k128 * 32) + q * Int32(8)) * Int64(4)
            )
            act_sf_base0 = (
                ws_base
                + Int64(ws_off_z_sf_u32)
                + Int64(act_tok0 * Int32(oa_k128)) * Int64(4)
            )
            for sl_off in cutlass.range(wob_k128_per_part, unroll=1):
                k128_sl = sl_base + sl_off
                if sl_off + Int32(1) < wob_k128_per_part:
                    next_buf = smem_base + (
                        ((sl_off + Int32(1)) & Int32(1)) << Int32(13)
                    )
                    k_byte_n = Int64(k128_sl + Int32(1)) * Int64(128)
                    cp_async16_hint_u32(next_buf + dst_cp0, src_cp0 + k_byte_n, pol)
                    cp_async16_hint_u32(
                        next_buf + Int32(4096) + dst_cp0, src_cp1 + k_byte_n, pol
                    )
                    cp_async_commit()

                b0 = Uint32(0)
                b1 = Uint32(0)
                b2 = Uint32(0)
                b3 = Uint32(0)
                b4 = Uint32(0)
                b5 = Uint32(0)
                b6 = Uint32(0)
                b7 = Uint32(0)
                sfb0 = Uint32(0)
                sfa0 = Uint32(0)
                if has_t0 != Int32(0):
                    b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                        act_fp8_base0 + Int64(k128_sl) * Int64(32 * 4)
                    )
                    sfb0 = ld_global_ca_u32(act_sf_base0 + Int64(k128_sl) * Int64(4))
                    sfa_sl = sfa_ot_base + Int64(k128_sl) * Int64(128 * 4)
                    sfa0 = ld_global_cs_u32_ro(sfa_sl + Int64(sf0_lane_off) * Int64(4))

                if sl_off + Int32(1) < wob_k128_per_part:
                    cp_async_wait_group_1()
                else:
                    cp_async_wait_all()
                cute.arch.sync_threads()

                if has_t0 != Int32(0):
                    cur_buf = smem_base + ((sl_off & Int32(1)) << Int32(13))
                    b_pairs0 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                    for s in cutlass.range_constexpr(4):
                        c16_m = Int32(s << 1) | lane_hi16
                        w0, w1, w2, w3 = ldmatrix_x4_u32(
                            cur_buf + (row_m << Int32(7)) + ((c16_m ^ r8) << Int32(4))
                        )
                        a0, a1, a2, a3 = mma_mxf8_mxf8_m16n8k32_imm(
                            a0,
                            a1,
                            a2,
                            a3,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs0[s][0],
                            b_pairs0[s][1],
                            sfa0,
                            sfb0,
                            s,
                            s,
                        )
                cute.arch.sync_threads()

            if has_t0 != Int32(0):
                _scatter_mma_v4_f32(
                    ws_base + Int64(ws_off_y_wob_acc),
                    Int32(LAYER_HIDDEN),
                    row0,
                    tg_first,
                    tg_cnt,
                    tt0,
                    a0,
                    a1,
                    a2,
                    a3,
                    lane,
                )

        else:
            # OTOK=32 (r96): warps 0..3 -> tokens (0..7, 16..23), warps 4..7 -> (8..15, 24..31).
            # Every double-buffered wo_b weight byte is reused across up to 32 tokens with 0 atomic collision!
            tt0 = sub_half << Int32(3)
            tt1 = Int32(16) + tt0
            has_t0 = Int32(1) if tt0 < tg_cnt else Int32(0)
            has_t1 = Int32(1) if tt1 < tg_cnt else Int32(0)
            act_tok0 = tg_first + (
                (tt0 + g) if (tt0 + g) < tg_cnt else (tg_cnt - Int32(1))
            )
            act_tok1 = tg_first + (
                (tt1 + g) if (tt1 + g) < tg_cnt else (tg_cnt - Int32(1))
            )
            act_fp8_base0 = (
                ws_base
                + Int64(ws_off_z_fp8_ptx)
                + Int64(act_tok0 * Int32(oa_k128 * 32) + q * Int32(8)) * Int64(4)
            )
            act_sf_base0 = (
                ws_base
                + Int64(ws_off_z_sf_u32)
                + Int64(act_tok0 * Int32(oa_k128)) * Int64(4)
            )
            act_fp8_base1 = (
                ws_base
                + Int64(ws_off_z_fp8_ptx)
                + Int64(act_tok1 * Int32(oa_k128 * 32) + q * Int32(8)) * Int64(4)
            )
            act_sf_base1 = (
                ws_base
                + Int64(ws_off_z_sf_u32)
                + Int64(act_tok1 * Int32(oa_k128)) * Int64(4)
            )

            for sl_off in cutlass.range(wob_k128_per_part, unroll=1):
                k128_sl = sl_base + sl_off
                if sl_off + Int32(1) < wob_k128_per_part:
                    next_buf = smem_base + (
                        ((sl_off + Int32(1)) & Int32(1)) << Int32(13)
                    )
                    k_byte_n = Int64(k128_sl + Int32(1)) * Int64(128)
                    cp_async16_u32(next_buf + dst_cp0, src_cp0 + k_byte_n)
                    cp_async16_u32(next_buf + Int32(4096) + dst_cp0, src_cp1 + k_byte_n)
                    cp_async_commit()

                b0 = Uint32(0)
                b1 = Uint32(0)
                b2 = Uint32(0)
                b3 = Uint32(0)
                b4 = Uint32(0)
                b5 = Uint32(0)
                b6 = Uint32(0)
                b7 = Uint32(0)
                sfb0 = Uint32(0)
                sfa0 = Uint32(0)
                if has_t0 != Int32(0):
                    b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                        act_fp8_base0 + Int64(k128_sl) * Int64(32 * 4)
                    )
                    sfb0 = ld_global_ca_u32(act_sf_base0 + Int64(k128_sl) * Int64(4))
                    sfa_sl = sfa_ot_base + Int64(k128_sl) * Int64(128 * 4)
                    sfa0 = ld_global_nc_u32_ro(sfa_sl + Int64(sf0_lane_off) * Int64(4))

                if has_t1 != Int32(0):
                    c0, c1, c2, c3, c4, c5, c6, c7 = ld_global_ca_v8_u32(
                        act_fp8_base1 + Int64(k128_sl) * Int64(32 * 4)
                    )
                    sfb1 = ld_global_ca_u32(act_sf_base1 + Int64(k128_sl) * Int64(4))
                    if sl_off + Int32(1) < wob_k128_per_part:
                        cp_async_wait_group_1()
                    else:
                        cp_async_wait_all()
                    cute.arch.sync_threads()
                    cur_buf = smem_base + ((sl_off & Int32(1)) << Int32(13))
                    b_pairs0 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                    b_pairs1 = ((c0, c1), (c2, c3), (c4, c5), (c6, c7))
                    for s in cutlass.range_constexpr(4):
                        c16_m = Int32(s << 1) | lane_hi16
                        w0, w1, w2, w3 = ldmatrix_x4_u32(
                            cur_buf + (row_m << Int32(7)) + ((c16_m ^ r8) << Int32(4))
                        )
                        a0, a1, a2, a3 = mma_mxf8_mxf8_m16n8k32_imm(
                            a0,
                            a1,
                            a2,
                            a3,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs0[s][0],
                            b_pairs0[s][1],
                            sfa0,
                            sfb0,
                            s,
                            s,
                        )
                        e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                            e0,
                            e1,
                            e2,
                            e3,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs1[s][0],
                            b_pairs1[s][1],
                            sfa0,
                            sfb1,
                            s,
                            s,
                        )
                else:
                    if sl_off + Int32(1) < wob_k128_per_part:
                        cp_async_wait_group_1()
                    else:
                        cp_async_wait_all()
                    cute.arch.sync_threads()
                    if has_t0 != Int32(0):
                        cur_buf = smem_base + ((sl_off & Int32(1)) << Int32(13))
                        b_pairs0 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                        for s in cutlass.range_constexpr(4):
                            c16_m = Int32(s << 1) | lane_hi16
                            w0, w1, w2, w3 = ldmatrix_x4_u32(
                                cur_buf
                                + (row_m << Int32(7))
                                + ((c16_m ^ r8) << Int32(4))
                            )
                            a0, a1, a2, a3 = mma_mxf8_mxf8_m16n8k32_imm(
                                a0,
                                a1,
                                a2,
                                a3,
                                w0,
                                w1,
                                w2,
                                w3,
                                b_pairs0[s][0],
                                b_pairs0[s][1],
                                sfa0,
                                sfb0,
                                s,
                                s,
                            )
                if sl_off + Int32(1) < wob_k128_per_part:
                    cute.arch.sync_threads()

            yacc_base = ws_base + Int64(ws_off_y_wob_acc)
            if has_t0 != Int32(0):
                _scatter_mma_v4_f32(
                    yacc_base,
                    Int32(LAYER_HIDDEN),
                    row0,
                    tg_first,
                    tg_cnt,
                    tt0,
                    a0,
                    a1,
                    a2,
                    a3,
                    lane,
                )
            if has_t1 != Int32(0):
                _scatter_mma_v4_f32(
                    yacc_base,
                    Int32(LAYER_HIDDEN),
                    row0,
                    tg_first,
                    tg_cnt,
                    tt1,
                    e0,
                    e1,
                    e2,
                    e3,
                    lane,
                )

    cute.arch.sync_threads()
    if tid == Int32(0):
        arr_addr = (
            ws_base
            + Int64(ws_off_wob_arrive)
            + Int64(rb * Int32(max_tgs) + tg) * Int64(4)
        )
        prev = atom_add_acq_rel_gpu_i32(arr_addr, Int32(1))
        if prev == wob_k_parts - Int32(1):
            st_global_cg_i32(arr_addr, Int32(0))
            st_shared_i32(smem_flag, Int32(1))
        else:
            st_shared_i32(smem_flag, Int32(0))
    cute.arch.sync_threads()

    run_xa = Int32(0)
    if ld_shared_i32(smem_flag) == Int32(1):
        # finish_wob: 64 cols (8 uint4s/tok -> 1 single pass for ALL tg_cnt <= 32!)
        # Directly pushes packed BF16 over PCIe (Push-v2 Stage-0) while the other half-chunk
        # finishes wo_b, hiding J_XA PCIe latency directly behind wo_b compute!
        vec = tid & Int32(7)
        col0 = rb * Int32(64) + (vec << Int32(3))
        nv_tg = tg_cnt << Int32(3)
        if tid < nv_tg:
            lt = tid >> Int32(3)
            tok = tg_first + lt
            acc_p = (
                ws_base
                + Int64(ws_off_y_wob_acc)
                + Int64(tok * Int32(LAYER_HIDDEN) + col0) * Int64(4)
            )
            f0, f1, f2, f3 = ld_global_cg_v4_f32(acc_p)
            f4, f5, f6, f7 = ld_global_cg_v4_f32(acc_p + Int64(16))
            st_global_cg_v4_f32(
                acc_p, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            )
            st_global_cg_v4_f32(
                acc_p + Int64(16),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            p0 = pack_bf16x2_rn(f0, f1)
            p1 = pack_bf16x2_rn(f2, f3)
            p2 = pack_bf16x2_rn(f4, f5)
            p3 = pack_bf16x2_rn(f6, f7)
            if _is_tok_valid_mask(smem_tok_valid, tok) == Int32(0):
                p0 = Uint32(0)
                p1 = Uint32(0)
                p2 = Uint32(0)
                p3 = Uint32(0)
            loc_off = (tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)) << Int64(1)
            if cutlass.const_expr(world_size == 1):
                st_global_cg_v4_u32(
                    ws_base + Int64(ws_off_y_attn) + loc_off, p0, p1, p2, p3
                )
            else:
                pb0, pb1, pb2, pb3 = load_peer_bases(peer_ptrs_base)
                epoch_bit = ld_shared_i32(smem_epoch) & Int32(1)
                tx_slot_bytes = push_v2_stage0_base_bytes(
                    0, epoch_bit, rank, world_size=world_size, slot_bytes=pub_slot_bytes
                )
                vec16 = ((rb & Int32(1)) << Int32(3)) | vec
                poff = pub_chunk_byte_off(tok, vec16, chunk_k, inbox_max_rows)
                two_shot_w = (
                    Int32(1)
                    if (
                        cutlass.const_expr(
                            world_size > 2 and max_rows >= two_shot_w0_min
                        )
                        and m_tokens >= Int32(two_shot_w0_min)
                    )
                    else Int32(0)
                )
                owner_w = chunk_k % Int32(world_size)
                if two_shot_w != Int32(0):
                    if rank == owner_w:
                        st_global_cg_v4_u32(
                            ws_base + Int64(ws_off_y_wob_local) + loc_off,
                            p0,
                            p1,
                            p2,
                            p3,
                        )
                    else:
                        nz0, nz1, nz2, nz3 = pack8_nonzero(p0, p1, p2, p3)
                        tx_own = select_peer_base(
                            owner_w, pb0, pb1, pb2, pb3, world_size=world_size
                        )
                        st_relaxed_sys_v4_u32(
                            tx_own + tx_slot_bytes + poff, nz0, nz1, nz2, nz3
                        )
                else:
                    nz0, nz1, nz2, nz3 = pack8_nonzero(p0, p1, p2, p3)
                    push_v2_send_peers_v4(
                        nz0,
                        nz1,
                        nz2,
                        nz3,
                        rank,
                        pb0,
                        pb1,
                        pb2,
                        pb3,
                        tx_slot_bytes + poff,
                        world_size=world_size,
                    )
                    st_global_cg_v4_u32(
                        ws_base + Int64(ws_off_y_wob_local) + loc_off, p0, p1, p2, p3
                    )
        cute.arch.sync_threads()
        if tid == Int32(0):
            prev_c = atom_add_acq_rel_gpu_i32(
                ws_base + Int64(ws_off_wob_chunk_done) + Int64(chunk_k) * Int64(4),
                Int32(1),
            )
            st_shared_i32(
                smem_flag,
                Int32(2) if prev_c == (live_tgs << Int32(1)) - Int32(1) else Int32(0),
            )
        cute.arch.sync_threads()
        if ld_shared_i32(smem_flag) == Int32(2):
            run_xa = Int32(1)
    return run_xa


@cute.jit
def run_xa_chunk(
    chunk_k: Int32,
    m_tokens: Int32,
    m_live: Int32,
    tid: Int32,
    rank: Int32,
    smem_base: Int32,
    smem_epoch: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    peer_ptrs_base: Int64,
    *,
    world_size: cutlass.Constexpr,
    max_rows: cutlass.Constexpr,
    inbox_max_rows: cutlass.Constexpr,
    pub_slot_bytes: cutlass.Constexpr,
    smem_union_bytes: cutlass.Constexpr,
    two_shot_w0_min: cutlass.Constexpr,
    ws_off_y_wob_local: cutlass.Constexpr,
    ws_off_y_attn: cutlass.Constexpr,
    ws_off_xa_chunk_done: cutlass.Constexpr,
    steer_enabled: cutlass.Constexpr = False,
    smem_flag: Int32 = Int32(0),
    smem_any_steered: Int32 = Int32(0),
    smem_steer_alpha: Int32 = Int32(0),
    smem_tok_steered: Int32 = Int32(0),
    steer_scale_base: Int64 = Int64(0),
    steer_dir_base: Int64 = Int64(0),
    ws_off_steer_dot_chunks: cutlass.Constexpr = 0,
    ws_off_steer_coeff: cutlass.Constexpr = 0,
    ws_off_attn_steer_done: cutlass.Constexpr = 0,
    ws_off_attn_steer_ready: cutlass.Constexpr = 0,
) -> None:
    """Execute J_XA(chunk_k): Push-v2 Attention AllReduce receive/reduce (Stage-0 already pushed in finish_wob!)."""
    nv_live = m_live * Int32(PUSH_V2_CHUNK_VECS)
    nv_total = m_tokens * Int32(PUSH_V2_CHUNK_VECS)
    vec = tid & Int32(15)
    col0 = chunk_k * Int32(PUSH_V2_CHUNK_COLS) + (vec << Int32(3))
    y_loc_base = ws_base + Int64(ws_off_y_wob_local)
    y_attn_base = ws_base + Int64(ws_off_y_attn)

    if cutlass.const_expr(world_size > 1):
        p0, p1, p2, p3 = load_peer_bases(peer_ptrs_base)
        epoch_bit = ld_shared_i32(smem_epoch) & Int32(1)
        self_base = select_peer_base(rank, p0, p1, p2, p3, world_size=world_size)
        epoch_base_bytes = push_v2_stage0_base_bytes(
            0, epoch_bit, Int32(0), world_size=world_size, slot_bytes=pub_slot_bytes
        )
        s1_slot_bytes = push_v2_stage1_base_bytes(
            0, epoch_bit, world_size=world_size, slot_bytes=pub_slot_bytes
        )
        two_shot = (
            Int32(1)
            if (
                cutlass.const_expr(world_size > 2 and max_rows >= two_shot_w0_min)
                and m_tokens >= Int32(two_shot_w0_min)
            )
            else Int32(0)
        )
        owner = chunk_k % Int32(world_size)

        if two_shot != Int32(0) and rank != owner:
            # Stage-0 already pushed directly to owner inside finish_wob! Poll Stage-1 broadcast only.
            i = tid
            while i < nv_live:
                tok = i >> Int32(4)
                poff = pub_chunk_byte_off(tok, vec, chunk_k, inbox_max_rows)
                s0, s1, s2, s3 = push_v2_poll_s1_v4(self_base + s1_slot_bytes + poff)
                out_off = (
                    tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                ) << Int64(1)
                st_global_cg_v4_u32(y_attn_base + out_off, s0, s1, s2, s3)
                i = i + Int32(LAYER_THREADS)
        elif two_shot != Int32(0):
            i = tid
            while i < nv_live:
                tok = i >> Int32(4)
                out_off = (
                    tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                ) << Int64(1)
                vs0, vs1, vs2, vs3 = ld_global_cg_v4_u32(y_loc_base + out_off)
                poff = pub_chunk_byte_off(tok, vec, chunk_k, inbox_max_rows)
                s0, s1, s2, s3 = push_v2_poll_and_reduce_v4(
                    vs0,
                    vs1,
                    vs2,
                    vs3,
                    rank,
                    self_base,
                    epoch_base_bytes,
                    poff,
                    world_size=world_size,
                    slot_bytes=pub_slot_bytes,
                )
                nz0, nz1, nz2, nz3 = pack8_nonzero(s0, s1, s2, s3)
                push_v2_send_peers_v4(
                    nz0,
                    nz1,
                    nz2,
                    nz3,
                    rank,
                    p0,
                    p1,
                    p2,
                    p3,
                    s1_slot_bytes + poff,
                    world_size=world_size,
                )
                st_global_cg_v4_u32(y_attn_base + out_off, s0, s1, s2, s3)
                i = i + Int32(LAYER_THREADS)
        else:
            # 1-shot: peers already received Stage-0 pushes directly from finish_wob!
            i = tid
            while i < nv_live:
                tok = i >> Int32(4)
                out_off = (
                    tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                ) << Int64(1)
                vs0, vs1, vs2, vs3 = ld_global_cg_v4_u32(y_loc_base + out_off)
                poff = pub_chunk_byte_off(tok, vec, chunk_k, inbox_max_rows)
                s0, s1, s2, s3 = push_v2_poll_and_reduce_v4(
                    vs0,
                    vs1,
                    vs2,
                    vs3,
                    rank,
                    self_base,
                    epoch_base_bytes,
                    poff,
                    world_size=world_size,
                    slot_bytes=pub_slot_bytes,
                )
                st_global_cg_v4_u32(y_attn_base + out_off, s0, s1, s2, s3)
                i = i + Int32(LAYER_THREADS)

    # Zero tail padding rows [m_live .. m_tokens) (both world_size == 1 and world_size > 1)
    i = nv_live + tid
    while i < nv_total:
        tok = i >> Int32(4)
        out_off = (tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)) << Int64(1)
        st_global_cg_v4_u32(
            y_attn_base + out_off, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        )
        i = i + Int32(LAYER_THREADS)

    # Optional inline Point-1 attention steering: deterministic 40x128 chunk dot
    # reduction over y_attn (warp-convergent CTA-uniform loop).
    # For world_size == 1, run_wob_tile CTAs publish their y_attn stores via
    # atom_add_acq_rel_gpu_i32 on wob_chunk_done. The last CTA runs this chunk
    # after sync_threads() makes the acquired writes visible to all its lanes.
    # RAW invariant (world_size > 1): the y_attn write loops above and this
    # steering loop map each tid to the exact same (tok, vec) = (idx >> 4, tid & 15)
    # via 128-bit .cg ops (and the tail-zero loop covers only disjoint tok >= m_live),
    # so every thread reads only the y_attn elements it wrote itself without an
    # intervening sync_threads(). Keep the trailing sync_threads() below intact to
    # order steer_dot_chunks stores before attn_steer_done.
    if cutlass.const_expr(steer_enabled):
        if ld_shared_i32(smem_any_steered) != Int32(0):
            d_ptr = steer_dir_base + (col0.to(Int64) << Int64(2))
            d0, d1, d2, d3 = ld_global_nc_v4_f32(d_ptr)
            d4, d5, d6, d7 = ld_global_nc_v4_f32(d_ptr + Int64(16))
            steer_dot_chunks_base = ws_base + Int64(ws_off_steer_dot_chunks)
            base = Int32(0)
            while base < nv_live:
                idx = base + tid
                active = Int32(1) if idx < nv_live else Int32(0)
                tok = idx >> Int32(4)
                steered = Int32(0)
                dot_v = Float32(0.0)
                if active != Int32(0):
                    steered = _is_tok_valid_mask(smem_tok_steered, tok)
                    if steered != Int32(0):
                        out_off = (
                            tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                        ) << Int64(1)
                        u0, u1, u2, u3 = ld_global_cg_v4_u32(y_attn_base + out_off)
                        x0, x1 = unpack_bf16x2_fast(u0)
                        x2, x3 = unpack_bf16x2_fast(u1)
                        x4, x5 = unpack_bf16x2_fast(u2)
                        x6, x7 = unpack_bf16x2_fast(u3)
                        dot_v = ((x0 * d0 + x1 * d1) + (x2 * d2 + x3 * d3)) + (
                            (x4 * d4 + x5 * d5) + (x6 * d6 + x7 * d7)
                        )
                dot_v = dot_v + cute.arch.shuffle_sync_bfly(dot_v, offset=1)
                dot_v = dot_v + cute.arch.shuffle_sync_bfly(dot_v, offset=2)
                dot_v = dot_v + cute.arch.shuffle_sync_bfly(dot_v, offset=4)
                dot_v = dot_v + cute.arch.shuffle_sync_bfly(dot_v, offset=8)
                if active != Int32(0) and steered != Int32(0) and vec == Int32(0):
                    st_global_cg_f32(
                        steer_dot_chunks_base
                        + (
                            (tok * Int32(PUSH_V2_CHUNKS) + chunk_k).to(Int64)
                            << Int64(2)
                        ),
                        dot_v,
                    )
                base = base + Int32(LAYER_THREADS)

    cute.arch.sync_threads()
    if tid == Int32(0):
        st_release_gpu_u32(
            ws_base + Int64(ws_off_xa_chunk_done) + Int64(chunk_k) * Int64(4),
            Uint32(1),
        )
        if cutlass.const_expr(steer_enabled):
            if ld_shared_i32(smem_any_steered) != Int32(0):
                prev_st = atom_add_acq_rel_gpu_i32(
                    ws_base + Int64(ws_off_attn_steer_done), Int32(1)
                )
                st_shared_i32(
                    smem_flag,
                    Int32(1) if prev_st == Int32(PUSH_V2_CHUNKS - 1) else Int32(0),
                )
    if cutlass.const_expr(steer_enabled):
        if ld_shared_i32(smem_any_steered) != Int32(0):
            cute.arch.sync_threads()
            if ld_shared_i32(smem_flag) == Int32(1):
                finalize_steer_coeffs(
                    m_live,
                    tid,
                    LAYER_THREADS,
                    smem_steer_alpha,
                    smem_tok_steered,
                    ws_base + Int64(ws_off_steer_dot_chunks),
                    steer_scale_base,
                    ws_base + Int64(ws_off_steer_coeff),
                )
                cute.arch.sync_threads()
                if tid == Int32(0):
                    st_release_gpu_u32(
                        ws_base + Int64(ws_off_attn_steer_ready), Uint32(1)
                    )


@cute.jit
def _apply_point1_steer(
    ya: Float32,
    tok: Int32,
    col: Int32,
    any_steered: Int32,
    smem_tok_steered: Int32,
    ws_base: Int64,
    steer_scale_base: Int64,
    steer_dir_base: Int64,
    steer_gain_delta_base: Int64,
    *,
    ws_off_steer_coeff: cutlass.Constexpr,
    steer_enabled: cutlass.Constexpr = False,
) -> Float32:
    """Apply optional inline Point-1 attention steering to one BF16->FP32 y_attn element."""
    out = ya
    if cutlass.const_expr(steer_enabled):
        if any_steered != Int32(0) and _is_tok_valid_mask(
            smem_tok_steered, tok
        ) != Int32(0):
            s_t = ld_global_cg_f32(steer_scale_base + (tok.to(Int64) << Int64(2)))
            coeff_t = ld_global_cg_f32(
                ws_base + Int64(ws_off_steer_coeff) + (tok.to(Int64) << Int64(2))
            )
            d_col = ld_global_nc_f32_ro(steer_dir_base + (col.to(Int64) << Int64(2)))
            g_col = ld_global_nc_f32_ro(
                steer_gain_delta_base + (col.to(Int64) << Int64(2))
            )
            out = bf_round_f32((ya - coeff_t * d_col) * (Float32(1.0) + s_t * g_col))
    return out


@cute.jit
def run_owna_slice(
    s: Int32,
    span_idx: Int32,
    owna_spans: Int32,
    m_tokens: Int32,
    m_live: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    smem_base: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    resid0_base: Int64,
    attn_post_base: Int64,
    attn_comb_base: Int64,
    attn_pre_base: Int64,
    fn_base: Int64,
    resid1_base: Int64,
    *,
    ws_off_y_attn: cutlass.Constexpr,
    ws_off_xc: cutlass.Constexpr,
    ws_off_mixp: cutlass.Constexpr,
    ws_off_rs: cutlass.Constexpr,
    ws_off_xa_chunk_done: cutlass.Constexpr,
    ws_off_owna_done: cutlass.Constexpr,
    ws_off_owna_ready: cutlass.Constexpr,
    steer_enabled: cutlass.Constexpr = False,
    smem_any_steered: Int32 = Int32(0),
    smem_tok_steered: Int32 = Int32(0),
    steer_scale_base: Int64 = Int64(0),
    steer_dir_base: Int64 = Int64(0),
    steer_gain_delta_base: Int64 = Int64(0),
    ws_off_steer_coeff: cutlass.Constexpr = 0,
    ws_off_attn_steer_ready: cutlass.Constexpr = 0,
) -> None:
    """Execute J_OWNA(s in 0..159, span_idx): Post-Attn mHC + 8-way butterfly fn projection."""
    # When any active token is steered, wait for all 40 J_XA chunks + steer_coeff;
    # otherwise keep per-chunk pipelining on xa_chunk_done[s >> 2].
    any_steered = Int32(0)
    if cutlass.const_expr(steer_enabled):
        any_steered = ld_shared_i32(smem_any_steered)
        if tid == Int32(0):
            if any_steered != Int32(0):
                spin_wait_ge_u32(ws_base + Int64(ws_off_attn_steer_ready), Uint32(1))
            else:
                spin_wait_ge_u32(
                    ws_base
                    + Int64(ws_off_xa_chunk_done)
                    + Int64(s >> Int32(2)) * Int64(4),
                    Uint32(1),
                )
        cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            spin_wait_ge_u32(
                ws_base + Int64(ws_off_xa_chunk_done) + Int64(s >> Int32(2)) * Int64(4),
                Uint32(1),
            )
        cute.arch.sync_threads()

    # Cooperatively stage fn[0..23, 0..3, s*32..s*32+31] (12,288 B = 768 float4s) into SMEM!
    col_s0 = s << Int32(5)
    for pass_i in cutlass.range_constexpr(3):
        f4_idx = Int32(pass_i * LAYER_THREADS) + tid
        rj = f4_idx >> Int32(3)  # 0..95
        c4 = f4_idx & Int32(7)  # 0..7
        v0, v1, v2, v3 = ld_global_nc_v4_f32(
            fn_base
            + Int64(rj * Int32(LAYER_HIDDEN) + col_s0 + (c4 << Int32(2))) * Int64(4)
        )
        st_shared_v4_f32(smem_base + (f4_idx << Int32(4)), v0, v1, v2, v3)
    cute.arch.sync_threads()

    col = col_s0 + lane
    h_bytes = Int64(LAYER_HIDDEN * 2)

    tok_first = Int32(0)
    tok_end = m_tokens
    if owna_spans != Int32(1):
        n_tiles = (m_tokens + Int32(7)) >> Int32(3)
        t_per = (n_tiles + Int32(1)) >> Int32(1)
        tok_first = (span_idx * t_per) << Int32(3)
        tok_end = cutlass.min(m_tokens, tok_first + (t_per << Int32(3)))

    if (tok_end - tok_first) >= Int32(4):
        # 8-warp 2-pass compensated TF32 Tensor-Core J_OWNA (fits in 20 KiB smem_base!):
        #   fn_smem:   [0 .. 12288)      (12,288 B)
        #   r1_smem:   [12288 .. 16512)  (8 x 132 floats = 4,224 B, 0 bank conflicts)
        #   part_smem: [16512 .. 20096)  (4 x 8 x 28 floats = 3,584 B, 0 bank conflicts)
        #   sq_smem:   [20096 .. 20160)  (8 x 2 floats = 64 B)
        r1_smem = smem_base + Int32(12288)
        part_smem = smem_base + Int32(16512)
        sq_smem = smem_base + Int32(20096)
        j_m = warp & Int32(3)
        hi_r = warp >> Int32(2)
        g_m = lane >> Int32(2)
        q_m = lane & Int32(3)
        t_pass = tok_first
        while t_pass < tok_end:
            tok = t_pass + warp
            r1_row_sm = r1_smem + ((warp * Int32(132) + lane) << Int32(2))
            if tok < tok_end:
                res_off = (
                    tok.to(Int64) * Int64(LAYER_HC * LAYER_HIDDEN) + col.to(Int64)
                ) << Int64(1)
                tok_off = (
                    tok.to(Int64) * Int64(LAYER_HIDDEN) + col.to(Int64)
                ) << Int64(1)
                if tok < m_live and _is_tok_valid_mask(smem_tok_valid, tok) != Int32(0):
                    ya = ld_global_cg_bf16_to_f32(
                        ws_base + Int64(ws_off_y_attn) + tok_off
                    )
                    ya = _apply_point1_steer(
                        ya,
                        tok,
                        col,
                        any_steered,
                        smem_tok_steered,
                        ws_base,
                        steer_scale_base,
                        steer_dir_base,
                        steer_gain_delta_base,
                        ws_off_steer_coeff=ws_off_steer_coeff,
                        steer_enabled=steer_enabled,
                    )
                    r0_0 = ld_global_cg_bf16_to_f32(resid0_base + res_off)
                    r0_1 = ld_global_cg_bf16_to_f32(resid0_base + res_off + h_bytes)
                    r0_2 = ld_global_cg_bf16_to_f32(
                        resid0_base + res_off + Int64(2) * h_bytes
                    )
                    r0_3 = ld_global_cg_bf16_to_f32(
                        resid0_base + res_off + Int64(3) * h_bytes
                    )
                    p0, p1, p2, p3 = ld_global_cg_v4_f32(
                        attn_post_base + (tok.to(Int64) << Int64(4))
                    )
                    pr0, pr1, pr2, pr3 = ld_global_cg_v4_f32(
                        attn_pre_base + (tok.to(Int64) << Int64(4))
                    )
                    cb = attn_comb_base + (tok.to(Int64) << Int64(6))
                    c00, c01, c02, c03 = ld_global_cg_v4_f32(cb + Int64(0))
                    c10, c11, c12, c13 = ld_global_cg_v4_f32(cb + Int64(16))
                    c20, c21, c22, c23 = ld_global_cg_v4_f32(cb + Int64(32))
                    c30, c31, c32, c33 = ld_global_cg_v4_f32(cb + Int64(48))

                    r1_0 = bf_round_f32(
                        p0 * ya + c00 * r0_0 + c10 * r0_1 + c20 * r0_2 + c30 * r0_3
                    )
                    r1_1 = bf_round_f32(
                        p1 * ya + c01 * r0_0 + c11 * r0_1 + c21 * r0_2 + c31 * r0_3
                    )
                    r1_2 = bf_round_f32(
                        p2 * ya + c02 * r0_0 + c12 * r0_1 + c22 * r0_2 + c32 * r0_3
                    )
                    r1_3 = bf_round_f32(
                        p3 * ya + c03 * r0_0 + c13 * r0_1 + c23 * r0_2 + c33 * r0_3
                    )
                    st_global_cg_bf16_from_f32(resid1_base + res_off, r1_0)
                    st_global_cg_bf16_from_f32(resid1_base + res_off + h_bytes, r1_1)
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(2) * h_bytes, r1_2
                    )
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(3) * h_bytes, r1_3
                    )
                    st_shared_f32(r1_row_sm, r1_0)
                    st_shared_f32(r1_row_sm + Int32(128), r1_1)
                    st_shared_f32(r1_row_sm + Int32(256), r1_2)
                    st_shared_f32(r1_row_sm + Int32(384), r1_3)

                    xc_v = bf_round_f32(
                        pr0 * r1_0 + pr1 * r1_1 + pr2 * r1_2 + pr3 * r1_3
                    )
                    st_global_cg_bf16_from_f32(
                        ws_base + Int64(ws_off_xc) + tok_off, xc_v
                    )

                    s_r1 = warp_reduce_sum_f32(
                        r1_0 * r1_0 + r1_1 * r1_1 + r1_2 * r1_2 + r1_3 * r1_3
                    )
                    s_xc = warp_reduce_sum_f32(xc_v * xc_v)
                    if lane == Int32(0):
                        st_shared_f32(sq_smem + (warp << Int32(3)), s_r1)
                        st_shared_f32(sq_smem + (warp << Int32(3)) + Int32(4), s_xc)
                        red_global_add_f32(
                            ws_base + Int64(ws_off_rs) + Int64(tok) * Int64(4), s_xc
                        )
                else:
                    st_global_cg_bf16_from_f32(resid1_base + res_off, Float32(0.0))
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + h_bytes, Float32(0.0)
                    )
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(2) * h_bytes, Float32(0.0)
                    )
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(3) * h_bytes, Float32(0.0)
                    )
                    st_global_cg_bf16_from_f32(
                        ws_base + Int64(ws_off_xc) + tok_off, Float32(0.0)
                    )
                    st_shared_f32(r1_row_sm, Float32(0.0))
                    st_shared_f32(r1_row_sm + Int32(128), Float32(0.0))
                    st_shared_f32(r1_row_sm + Int32(256), Float32(0.0))
                    st_shared_f32(r1_row_sm + Int32(384), Float32(0.0))
                    if lane == Int32(0):
                        st_shared_f32(sq_smem + (warp << Int32(3)), Float32(0.0))
                        st_shared_f32(
                            sq_smem + (warp << Int32(3)) + Int32(4), Float32(0.0)
                        )
            else:
                st_shared_f32(r1_row_sm, Float32(0.0))
                st_shared_f32(r1_row_sm + Int32(128), Float32(0.0))
                st_shared_f32(r1_row_sm + Int32(256), Float32(0.0))
                st_shared_f32(r1_row_sm + Int32(384), Float32(0.0))
            cute.arch.sync_threads()

            # Phase 2: All-8-warp 2-pass compensated TF32 HMMA.1688 (full FP32 accuracy!)
            # Warps 0..3: streams j=0..3 for fn rows 0..15; warps 4..7: streams j=0..3 for fn rows 16..23.
            hi0 = Float32(0.0)
            hi1 = Float32(0.0)
            hi2 = Float32(0.0)
            hi3 = Float32(0.0)
            lo0 = Float32(0.0)
            lo1 = Float32(0.0)
            lo2 = Float32(0.0)
            lo3 = Float32(0.0)
            b_base_sm = r1_smem + (
                (g_m * Int32(132) + (j_m << Int32(5)) + q_m) << Int32(2)
            )
            fn_row_sm = smem_base + (
                (((g_m << Int32(2)) + j_m) << Int32(5)) + q_m
            ) * Int32(4)
            if hi_r == Int32(0):
                for kk in cutlass.range_constexpr(4):
                    k_b = Int32(kk * 32)
                    b0_u = ld_shared_u32(b_base_sm + k_b)
                    b1_u = ld_shared_u32(b_base_sm + k_b + Int32(16))
                    w0 = ld_shared_f32(fn_row_sm + k_b)
                    w1 = ld_shared_f32(fn_row_sm + k_b + Int32(4096))
                    w2 = ld_shared_f32(fn_row_sm + k_b + Int32(16))
                    w3 = ld_shared_f32(fn_row_sm + k_b + Int32(4112))
                    a0h = f32_to_tf32(w0)
                    a1h = f32_to_tf32(w1)
                    a2h = f32_to_tf32(w2)
                    a3h = f32_to_tf32(w3)
                    hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                        hi0, hi1, hi2, hi3, a0h, a1h, a2h, a3h, b0_u, b1_u
                    )
                    lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                        lo0,
                        lo1,
                        lo2,
                        lo3,
                        f32_tf32_lo(w0, a0h),
                        f32_tf32_lo(w1, a1h),
                        f32_tf32_lo(w2, a2h),
                        f32_tf32_lo(w3, a3h),
                        b0_u,
                        b1_u,
                    )
            else:
                fn_hi_sm = fn_row_sm + Int32(8192)
                for kk in cutlass.range_constexpr(4):
                    k_b = Int32(kk * 32)
                    b0_u = ld_shared_u32(b_base_sm + k_b)
                    b1_u = ld_shared_u32(b_base_sm + k_b + Int32(16))
                    u0 = ld_shared_f32(fn_hi_sm + k_b)
                    u2 = ld_shared_f32(fn_hi_sm + k_b + Int32(16))
                    c0h = f32_to_tf32(u0)
                    c2h = f32_to_tf32(u2)
                    hi0, hi1, hi2, hi3 = tf32_mma_m16n8k8_f32(
                        hi0, hi1, hi2, hi3, c0h, Uint32(0), c2h, Uint32(0), b0_u, b1_u
                    )
                    lo0, lo1, lo2, lo3 = tf32_mma_m16n8k8_f32(
                        lo0,
                        lo1,
                        lo2,
                        lo3,
                        f32_tf32_lo(u0, c0h),
                        Uint32(0),
                        f32_tf32_lo(u2, c2h),
                        Uint32(0),
                        b0_u,
                        b1_u,
                    )

            p_w = part_smem + ((j_m * Int32(224)) << Int32(2))
            i_lo = q_m << Int32(1)
            i_hi = i_lo + Int32(1)
            if hi_r == Int32(0):
                st_shared_f32(p_w + ((i_lo * Int32(28) + g_m) << Int32(2)), hi0 + lo0)
                st_shared_f32(p_w + ((i_hi * Int32(28) + g_m) << Int32(2)), hi1 + lo1)
                st_shared_f32(
                    p_w + ((i_lo * Int32(28) + g_m + Int32(8)) << Int32(2)), hi2 + lo2
                )
                st_shared_f32(
                    p_w + ((i_hi * Int32(28) + g_m + Int32(8)) << Int32(2)), hi3 + lo3
                )
            else:
                st_shared_f32(
                    p_w + ((i_lo * Int32(28) + g_m + Int32(16)) << Int32(2)), hi0 + lo0
                )
                st_shared_f32(
                    p_w + ((i_hi * Int32(28) + g_m + Int32(16)) << Int32(2)), hi1 + lo1
                )
            cute.arch.sync_threads()

            # Phase 3: Cross-stream K-sum in FP32 and coalesced mixp stores (all 8 warps active!)
            if tok < tok_end:
                mix_row = (
                    ws_base
                    + Int64(ws_off_mixp)
                    + Int64(
                        (tok * Int32(LAYER_HIDDEN_K32) + s) * Int32(LAYER_MIX_STRIDE)
                    )
                    * Int64(4)
                )
                if lane < Int32(LAYER_MIX):
                    off_p = (warp * Int32(28) + lane) << Int32(2)
                    tot_m = (
                        ld_shared_f32(part_smem + off_p)
                        + ld_shared_f32(part_smem + Int32(896) + off_p)
                    ) + (
                        ld_shared_f32(part_smem + Int32(1792) + off_p)
                        + ld_shared_f32(part_smem + Int32(2688) + off_p)
                    )
                    st_global_cg_f32(mix_row + Int64(lane) * Int64(4), tot_m)
                elif lane == Int32(LAYER_MIX):
                    st_global_cg_f32(
                        mix_row + Int64(LAYER_MIX * 4),
                        ld_shared_f32(sq_smem + (warp << Int32(3))),
                    )
                elif lane == Int32(LAYER_MIX + 1):
                    st_global_cg_f32(
                        mix_row + Int64((LAYER_MIX + 1) * 4),
                        ld_shared_f32(sq_smem + (warp << Int32(3)) + Int32(4)),
                    )
            t_pass = t_pass + Int32(8)
            if t_pass < tok_end:
                cute.arch.sync_threads()
    else:
        t_pass = tok_first
        while t_pass < tok_end:
            tok = t_pass + warp
            if tok < tok_end:
                res_off = (
                    tok.to(Int64) * Int64(LAYER_HC * LAYER_HIDDEN) + col.to(Int64)
                ) << Int64(1)
                tok_off = (
                    tok.to(Int64) * Int64(LAYER_HIDDEN) + col.to(Int64)
                ) << Int64(1)
                mix_row = (
                    ws_base
                    + Int64(ws_off_mixp)
                    + Int64(
                        (tok * Int32(LAYER_HIDDEN_K32) + s) * Int32(LAYER_MIX_STRIDE)
                    )
                    * Int64(4)
                )
                if tok < m_live and _is_tok_valid_mask(smem_tok_valid, tok) != Int32(0):
                    ya = ld_global_cg_bf16_to_f32(
                        ws_base + Int64(ws_off_y_attn) + tok_off
                    )
                    ya = _apply_point1_steer(
                        ya,
                        tok,
                        col,
                        any_steered,
                        smem_tok_steered,
                        ws_base,
                        steer_scale_base,
                        steer_dir_base,
                        steer_gain_delta_base,
                        ws_off_steer_coeff=ws_off_steer_coeff,
                        steer_enabled=steer_enabled,
                    )
                    r0_0 = ld_global_cg_bf16_to_f32(resid0_base + res_off)
                    r0_1 = ld_global_cg_bf16_to_f32(resid0_base + res_off + h_bytes)
                    r0_2 = ld_global_cg_bf16_to_f32(
                        resid0_base + res_off + Int64(2) * h_bytes
                    )
                    r0_3 = ld_global_cg_bf16_to_f32(
                        resid0_base + res_off + Int64(3) * h_bytes
                    )
                    p0, p1, p2, p3 = ld_global_cg_v4_f32(
                        attn_post_base + (tok.to(Int64) << Int64(4))
                    )
                    pr0, pr1, pr2, pr3 = ld_global_cg_v4_f32(
                        attn_pre_base + (tok.to(Int64) << Int64(4))
                    )
                    cb = attn_comb_base + (tok.to(Int64) << Int64(6))
                    c00, c01, c02, c03 = ld_global_cg_v4_f32(cb + Int64(0))
                    c10, c11, c12, c13 = ld_global_cg_v4_f32(cb + Int64(16))
                    c20, c21, c22, c23 = ld_global_cg_v4_f32(cb + Int64(32))
                    c30, c31, c32, c33 = ld_global_cg_v4_f32(cb + Int64(48))

                    r1_0 = bf_round_f32(
                        p0 * ya + c00 * r0_0 + c10 * r0_1 + c20 * r0_2 + c30 * r0_3
                    )
                    r1_1 = bf_round_f32(
                        p1 * ya + c01 * r0_0 + c11 * r0_1 + c21 * r0_2 + c31 * r0_3
                    )
                    r1_2 = bf_round_f32(
                        p2 * ya + c02 * r0_0 + c12 * r0_1 + c22 * r0_2 + c32 * r0_3
                    )
                    r1_3 = bf_round_f32(
                        p3 * ya + c03 * r0_0 + c13 * r0_1 + c23 * r0_2 + c33 * r0_3
                    )
                    st_global_cg_bf16_from_f32(resid1_base + res_off, r1_0)
                    st_global_cg_bf16_from_f32(resid1_base + res_off + h_bytes, r1_1)
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(2) * h_bytes, r1_2
                    )
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(3) * h_bytes, r1_3
                    )

                    xc_v = bf_round_f32(
                        pr0 * r1_0 + pr1 * r1_1 + pr2 * r1_2 + pr3 * r1_3
                    )
                    st_global_cg_bf16_from_f32(
                        ws_base + Int64(ws_off_xc) + tok_off, xc_v
                    )

                    sq_r1 = r1_0 * r1_0 + r1_1 * r1_1 + r1_2 * r1_2 + r1_3 * r1_3
                    sq_xc = xc_v * xc_v

                    # 8-way butterfly-transpose across 3 groups of 8 channels (M < 4 fast path)
                    hi4 = (lane & Int32(4)) != Int32(0)
                    hi2 = (lane & Int32(2)) != Int32(0)
                    hi1 = (lane & Int32(1)) != Int32(0)
                    for g8 in cutlass.range(3, unroll=1):
                        r0 = Int32(g8) * Int32(8)
                        rb_sm = smem_base + ((r0 * Int32(128) + lane) << Int32(2))
                        v0 = (
                            ld_shared_f32(rb_sm) * r1_0
                            + ld_shared_f32(rb_sm + Int32(128)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(256)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(384)) * r1_3
                        )
                        v1 = (
                            ld_shared_f32(rb_sm + Int32(512)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(640)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(768)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(896)) * r1_3
                        )
                        v2 = (
                            ld_shared_f32(rb_sm + Int32(1024)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(1152)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(1280)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(1408)) * r1_3
                        )
                        v3 = (
                            ld_shared_f32(rb_sm + Int32(1536)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(1664)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(1792)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(1920)) * r1_3
                        )
                        v4 = (
                            ld_shared_f32(rb_sm + Int32(2048)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(2176)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(2304)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(2432)) * r1_3
                        )
                        v5 = (
                            ld_shared_f32(rb_sm + Int32(2560)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(2688)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(2816)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(2944)) * r1_3
                        )
                        v6 = (
                            ld_shared_f32(rb_sm + Int32(3072)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(3200)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(3328)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(3456)) * r1_3
                        )
                        v7 = (
                            ld_shared_f32(rb_sm + Int32(3584)) * r1_0
                            + ld_shared_f32(rb_sm + Int32(3712)) * r1_1
                            + ld_shared_f32(rb_sm + Int32(3840)) * r1_2
                            + ld_shared_f32(rb_sm + Int32(3968)) * r1_3
                        )
                        v0 = (v4 if hi4 else v0) + cute.arch.shuffle_sync_bfly(
                            v0 if hi4 else v4, offset=4
                        )
                        v1 = (v5 if hi4 else v1) + cute.arch.shuffle_sync_bfly(
                            v1 if hi4 else v5, offset=4
                        )
                        v2 = (v6 if hi4 else v2) + cute.arch.shuffle_sync_bfly(
                            v2 if hi4 else v6, offset=4
                        )
                        v3 = (v7 if hi4 else v3) + cute.arch.shuffle_sync_bfly(
                            v3 if hi4 else v7, offset=4
                        )
                        v0 = (v2 if hi2 else v0) + cute.arch.shuffle_sync_bfly(
                            v0 if hi2 else v2, offset=2
                        )
                        v1 = (v3 if hi2 else v1) + cute.arch.shuffle_sync_bfly(
                            v1 if hi2 else v3, offset=2
                        )
                        v0 = (v1 if hi1 else v0) + cute.arch.shuffle_sync_bfly(
                            v0 if hi1 else v1, offset=1
                        )
                        v0 = v0 + cute.arch.shuffle_sync_bfly(v0, offset=8)
                        v0 = v0 + cute.arch.shuffle_sync_bfly(v0, offset=16)
                        if lane < Int32(8):
                            st_global_cg_f32(mix_row + Int64(r0 + lane) * Int64(4), v0)

                    s_r1 = warp_reduce_sum_f32(sq_r1)
                    s_xc = warp_reduce_sum_f32(sq_xc)
                    if lane == Int32(0):
                        st_global_cg_f32(mix_row + Int64(LAYER_MIX * 4), s_r1)
                        st_global_cg_f32(mix_row + Int64((LAYER_MIX + 1) * 4), s_xc)
                        red_global_add_f32(
                            ws_base + Int64(ws_off_rs) + Int64(tok) * Int64(4), s_xc
                        )
                else:
                    st_global_cg_bf16_from_f32(resid1_base + res_off, Float32(0.0))
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + h_bytes, Float32(0.0)
                    )
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(2) * h_bytes, Float32(0.0)
                    )
                    st_global_cg_bf16_from_f32(
                        resid1_base + res_off + Int64(3) * h_bytes, Float32(0.0)
                    )
                    st_global_cg_bf16_from_f32(
                        ws_base + Int64(ws_off_xc) + tok_off, Float32(0.0)
                    )
                    if lane < Int32(LAYER_MIX + 2):
                        st_global_cg_f32(mix_row + Int64(lane) * Int64(4), Float32(0.0))
            t_pass = t_pass + Int32(8)

    cute.arch.sync_threads()
    if tid == Int32(0):
        prev = atom_add_acq_rel_gpu_i32(ws_base + Int64(ws_off_owna_done), Int32(1))
        if prev == Int32(LAYER_HIDDEN_K32) * owna_spans - Int32(1):
            st_release_gpu_u32(ws_base + Int64(ws_off_owna_ready), Uint32(1))


@cute.jit
def run_mix_tile(
    tile_idx: Int32,
    num_mix_tiles: Int32,
    m_tokens: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    ws_base: Int64,
    hc_scale_base: Int64,
    hc_base_base: Int64,
    ffn_pre_base: Int64,
    ffn_post_base: Int64,
    ffn_comb_base: Int64,
    norm_eps: Float32,
    hc_eps: Float32,
    *,
    ws_off_mixp: cutlass.Constexpr,
    ws_off_mix_done: cutlass.Constexpr,
    ws_off_mix_ready: cutlass.Constexpr,
) -> None:
    """Execute J_MIX for 8 tokens (1 warp/token): 8-way ILP mixp reduction + fast hardware Sinkhorn-20."""
    tok = tile_idx * Int32(8) + warp
    if tok < m_tokens:
        mix_tok_base = (
            ws_base
            + Int64(ws_off_mixp)
            + Int64(tok * Int32(LAYER_HIDDEN_K32 * LAYER_MIX_STRIDE) + lane) * Int64(4)
        )
        m0 = Float32(0.0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        m4 = Float32(0.0)
        m5 = Float32(0.0)
        m6 = Float32(0.0)
        m7 = Float32(0.0)
        if lane < Int32(LAYER_MIX + 1):
            sl_stride = Int64(LAYER_MIX_STRIDE * 4)
            for sl_blk in cutlass.range(LAYER_HIDDEN_K32 // 8, unroll=1):
                p_sl = mix_tok_base + Int64(sl_blk) * (Int64(8) * sl_stride)
                m0 = m0 + ld_global_cg_f32_ro(p_sl)
                m1 = m1 + ld_global_cg_f32_ro(p_sl + sl_stride)
                m2 = m2 + ld_global_cg_f32_ro(p_sl + Int64(2) * sl_stride)
                m3 = m3 + ld_global_cg_f32_ro(p_sl + Int64(3) * sl_stride)
                m4 = m4 + ld_global_cg_f32_ro(p_sl + Int64(4) * sl_stride)
                m5 = m5 + ld_global_cg_f32_ro(p_sl + Int64(5) * sl_stride)
                m6 = m6 + ld_global_cg_f32_ro(p_sl + Int64(6) * sl_stride)
                m7 = m7 + ld_global_cg_f32_ro(p_sl + Int64(7) * sl_stride)
        mine = ((m0 + m1) + (m2 + m3)) + ((m4 + m5) + (m6 + m7))

        sq_r1 = cute.arch.shuffle_sync(mine, offset=LAYER_MIX)
        rs_r1 = rsqrt_approx_f32(
            sq_r1 * Float32(1.0 / float(LAYER_HC * LAYER_HIDDEN)) + norm_eps
        )
        mix = mine * rs_r1
        log2e = Float32(1.4426950408889634)

        if lane < Int32(LAYER_HC):
            sc0 = ld_global_nc_f32_ro(hc_scale_base + Int64(0))
            b0 = ld_global_nc_f32_ro(hc_base_base + Int64(lane) * Int64(4))
            pre_v = (
                fast_rcp_f32(
                    Float32(1.0)
                    + ex2_approx_f32((Float32(0.0) - (mix * sc0 + b0)) * log2e)
                )
                + hc_eps
            )
            st_global_cg_f32(
                ffn_pre_base + Int64(tok * Int32(LAYER_HC) + lane) * Int64(4), pre_v
            )
        elif lane < Int32(2 * LAYER_HC):
            sc1 = ld_global_nc_f32_ro(hc_scale_base + Int64(4))
            b1 = ld_global_nc_f32_ro(hc_base_base + Int64(lane) * Int64(4))
            post_v = Float32(2.0) * fast_rcp_f32(
                Float32(1.0) + ex2_approx_f32((Float32(0.0) - (mix * sc1 + b1)) * log2e)
            )
            st_global_cg_f32(
                ffn_post_base
                + Int64(tok * Int32(LAYER_HC) + (lane - Int32(LAYER_HC))) * Int64(4),
                post_v,
            )

        # Fast hardware Sinkhorn-20 (ex2.approx + NR-refined fast_rcp_f32, 0 div.rn!)
        idx = Int32(2 * LAYER_HC) + (lane & Int32(15))
        sc2 = ld_global_nc_f32_ro(hc_scale_base + Int64(8))
        b2 = ld_global_nc_f32_ro(hc_base_base + Int64(idx) * Int64(4))
        cm = cute.arch.shuffle_sync(mix, offset=idx) * sc2 + b2
        cm = ex2_approx_f32((cm - quad_max_f32(cm)) * log2e)
        cm = cm * fast_rcp_f32(quad_sum_f32(cm)) + hc_eps
        for it in cutlass.range(LAYER_SINKHORN_ITERS, unroll=1):
            if Int32(it) > Int32(0):
                cm = cm * fast_rcp_f32(quad_sum_f32(cm) + hc_eps)
            col_s = cm + cute.arch.shuffle_sync_bfly(cm, offset=4)
            col_s = col_s + cute.arch.shuffle_sync_bfly(col_s, offset=8)
            cm = cm * fast_rcp_f32(col_s + hc_eps)
        if lane < Int32(LAYER_HC * LAYER_HC):
            st_global_cg_f32(
                ffn_comb_base
                + Int64(tok * Int32(LAYER_HC * LAYER_HC) + lane) * Int64(4),
                cm,
            )

    cute.arch.sync_threads()
    if tid == Int32(0):
        prev_m = atom_add_acq_rel_gpu_i32(ws_base + Int64(ws_off_mix_done), Int32(1))
        if prev_m == num_mix_tiles - Int32(1):
            st_release_gpu_u32(ws_base + Int64(ws_off_mix_ready), Uint32(1))


@cute.jit
def run_xnorm_and_quant_task(
    p0_idx: Int32,
    total_p0: Int32,
    m_live: Int32,
    ffn_norm_is_bf16: Int32,
    norm_eps: Float32,
    tid: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    ffn_norm_base: Int64,
    *,
    ws_off_xc: cutlass.Constexpr,
    ws_off_rs: cutlass.Constexpr,
    ws_off_y_norm_bf16: cutlass.Constexpr,
    ws_off_y_fp8_b12x: cutlass.Constexpr,
    ws_off_y_fp8_ptx: cutlass.Constexpr,
    ws_off_y_sf_u32: cutlass.Constexpr,
    ws_off_phase0_arrive: cutlass.Constexpr,
    ws_off_phase0_ready: cutlass.Constexpr,
    emit_y_fp8_b12x: cutlass.Constexpr = True,
) -> None:
    """Vectorized 128-bit 2-token/CTA Pre-FFN RMSNorm + BF16 y_norm + dual-layout MXFP8 quant."""
    tok_pair = p0_idx // Int32(5)
    chunk = p0_idx % Int32(5)  # 0..4 (1024 cols = 8 kbs per chunk)
    sub_tok = tid >> Int32(7)  # 0 (warps 0..3) or 1 (warps 4..7), warp-uniform
    loc_t = tid & Int32(127)  # 0..127 -> 128 x 8 BF16 = 1024 cols in 1 pass!
    tok = (tok_pair << Int32(1)) + sub_tok
    if tok < m_live:
        col8 = (chunk << Int32(10)) + (loc_t << Int32(3))
        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)
        if _is_tok_valid_mask(smem_tok_valid, tok) != Int32(0):
            n0 = Float32(0.0)
            n1 = Float32(0.0)
            n2 = Float32(0.0)
            n3 = Float32(0.0)
            n4 = Float32(0.0)
            n5 = Float32(0.0)
            n6 = Float32(0.0)
            n7 = Float32(0.0)
            if ffn_norm_is_bf16 != Int32(0):
                nu0, nu1, nu2, nu3 = ld_global_ca_v4_u32(
                    ffn_norm_base + Int64(col8) * Int64(2)
                )
                n0, n1 = unpack_bf16x2_fast(nu0)
                n2, n3 = unpack_bf16x2_fast(nu1)
                n4, n5 = unpack_bf16x2_fast(nu2)
                n6, n7 = unpack_bf16x2_fast(nu3)
            else:
                n0, n1, n2, n3 = ld_global_nc_v4_f32(
                    ffn_norm_base + Int64(col8) * Int64(4)
                )
                n4, n5, n6, n7 = ld_global_nc_v4_f32(
                    ffn_norm_base + Int64(col8 + Int32(4)) * Int64(4)
                )
            sq_xc_t = ld_global_ca_u32(
                ws_base + Int64(ws_off_rs) + Int64(tok) * Int64(4)
            )
            rs_t = rsqrt_approx_f32(
                u32_bits_to_f32(sq_xc_t) * Float32(1.0 / float(LAYER_HIDDEN)) + norm_eps
            )
            xu0, xu1, xu2, xu3 = ld_global_ca_v4_u32(
                ws_base
                + Int64(ws_off_xc)
                + (Int64(tok) * Int64(LAYER_HIDDEN) + Int64(col8)) * Int64(2)
            )
            xc0, xc1 = unpack_bf16x2_fast(xu0)
            xc2, xc3 = unpack_bf16x2_fast(xu1)
            xc4, xc5 = unpack_bf16x2_fast(xu2)
            xc6, xc7 = unpack_bf16x2_fast(xu3)
            y0 = bf_round_f32(n0 * (xc0 * rs_t))
            y1 = bf_round_f32(n1 * (xc1 * rs_t))
            y2 = bf_round_f32(n2 * (xc2 * rs_t))
            y3 = bf_round_f32(n3 * (xc3 * rs_t))
            y4 = bf_round_f32(n4 * (xc4 * rs_t))
            y5 = bf_round_f32(n5 * (xc5 * rs_t))
            y6 = bf_round_f32(n6 * (xc6 * rs_t))
            y7 = bf_round_f32(n7 * (xc7 * rs_t))

        st_global_v4_u32(
            ws_base
            + Int64(ws_off_y_norm_bf16)
            + (Int64(tok) * Int64(LAYER_HIDDEN) + Int64(col8)) * Int64(2),
            pack_bf16x2_rn(y0, y1),
            pack_bf16x2_rn(y2, y3),
            pack_bf16x2_rn(y4, y5),
            pack_bf16x2_rn(y6, y7),
        )
        am0 = fmax_f32(fabs_f32(y0), fabs_f32(y1))
        am1 = fmax_f32(fabs_f32(y2), fabs_f32(y3))
        am2 = fmax_f32(fabs_f32(y4), fabs_f32(y5))
        am3 = fmax_f32(fabs_f32(y6), fabs_f32(y7))
        amax = quad_max_f32(fmax_f32(fmax_f32(am0, am1), fmax_f32(am2, am3)))
        sf, inv_s = pow2_ceil_ue8m0_and_inv(amax * Float32(1.0 / 448.0))
        p_lo = (
            cvt_f32_to_e4m3(y0 * inv_s)
            | (cvt_f32_to_e4m3(y1 * inv_s) << Uint32(8))
            | (cvt_f32_to_e4m3(y2 * inv_s) << Uint32(16))
            | (cvt_f32_to_e4m3(y3 * inv_s) << Uint32(24))
        )
        p_hi = (
            cvt_f32_to_e4m3(y4 * inv_s)
            | (cvt_f32_to_e4m3(y5 * inv_s) << Uint32(8))
            | (cvt_f32_to_e4m3(y6 * inv_s) << Uint32(16))
            | (cvt_f32_to_e4m3(y7 * inv_s) << Uint32(24))
        )
        blk32 = loc_t >> Int32(2)  # 0..31
        u_in_blk = loc_t & Int32(3)  # 0..3
        kb = (chunk << Int32(3)) + (blk32 >> Int32(2))
        s_in_kb = blk32 & Int32(3)
        m_kb_base = (tok * Int32(LAYER_HIDDEN_K128) + kb) * Int32(4)
        if cutlass.const_expr(emit_y_fp8_b12x):
            b12x_base = (m_kb_base + u_in_blk) * Int32(8) + s_in_kb * Int32(2)
            st_global_u32(
                ws_base + Int64(ws_off_y_fp8_b12x) + Int64(b12x_base) * Int64(4), p_lo
            )
            st_global_u32(
                ws_base
                + Int64(ws_off_y_fp8_b12x)
                + Int64(b12x_base + Int32(1)) * Int64(4),
                p_hi,
            )
        q_dst0 = (u_in_blk & Int32(1)) << Int32(1)
        hi_dst = u_in_blk >> Int32(1)
        ptx_lo = (m_kb_base + q_dst0) * Int32(8) + s_in_kb * Int32(2) + hi_dst
        ptx_hi = (
            (m_kb_base + q_dst0 + Int32(1)) * Int32(8) + s_in_kb * Int32(2) + hi_dst
        )
        st_global_u32(
            ws_base + Int64(ws_off_y_fp8_ptx) + Int64(ptx_lo) * Int64(4), p_lo
        )
        st_global_u32(
            ws_base + Int64(ws_off_y_fp8_ptx) + Int64(ptx_hi) * Int64(4), p_hi
        )
        if u_in_blk == Int32(0):
            st_global_u8(
                ws_base
                + Int64(ws_off_y_sf_u32)
                + Int64((tok * Int32(LAYER_HIDDEN_K128) + kb) * Int32(4) + s_in_kb),
                Uint8(sf),
            )
    cute.arch.sync_threads()
    if tid == Int32(0):
        prev_p0 = atom_add_acq_rel_gpu_i32(
            ws_base + Int64(ws_off_phase0_arrive), Int32(1)
        )
        if prev_p0 == total_p0 - Int32(1):
            st_release_gpu_u32(ws_base + Int64(ws_off_phase0_ready), Uint32(1))


@cute.jit
def run_gate_tile_full_tail(
    rb: Int32,
    kp: Int32,
    tg: Int32,
    m_live: Int32,
    ffn_norm_is_bf16: Int32,
    norm_eps: Float32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    g: Int32,
    q: Int32,
    smem_base: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    ffn_norm_base: Int64,
    w_router_base: Int64,
    *,
    num_experts: cutlass.Constexpr,
    tg_size: cutlass.Constexpr,
    max_tgs: cutlass.Constexpr,
    gate_kp: cutlass.Constexpr,
    ws_off_xc: cutlass.Constexpr,
    ws_off_rs: cutlass.Constexpr,
    ws_off_y_norm_bf16: cutlass.Constexpr,
    ws_off_y_fp8_b12x: cutlass.Constexpr,
    ws_off_y_fp8_ptx: cutlass.Constexpr,
    ws_off_y_sf_u32: cutlass.Constexpr,
    ws_off_phase0_arrive: cutlass.Constexpr,
    ws_off_phase0_ready: cutlass.Constexpr,
    ws_off_router_logits: cutlass.Constexpr,
    ws_off_router_arrive: cutlass.Constexpr,
    emit_y_fp8_b12x: cutlass.Constexpr = True,
) -> None:
    """64-row BF16 Router GEMV with fused inline RMSNorm+MXFP8 (rb==0) on r8/r16 and 1-slot red4.

    - max_tgs == 1 (r8/r16, gate_kp=20, 256 cols/CTA): eliminates J_XNORM completely!
      Computes RMSNorm(xc) -> BF16 SMEM [tg_cnt, 256]; rb==0 also emits y_fp8_b12x/ptx/sf
      and releases phase0_ready BEFORE w_router MMA so Early SH1 overlaps 100%!
    - max_tgs > 1 (r96, gate_kp=10, 512 cols/CTA): reads y_norm_bf16 + L2-cached w_router
      across 4-6 token groups (4x less y_norm traffic, 0 router_partials buffer!).
    """
    tg_first = tg * Int32(tg_size)
    tg_cnt = cutlass.min(Int32(tg_size), m_live - tg_first)
    sub_half = warp >> Int32(2)  # 0 or 1
    local_w = warp & Int32(3)  # 0..3 (16 rows each -> 64 rows)
    row_base = rb * Int32(64) + (local_w << Int32(4))
    row_a = row_base + g
    row_b = row_a + Int32(8)

    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)

    if cutlass.const_expr(max_tgs == 1):
        # Vectorized 128-bit (8 BF16s/thread) L1-cached inline Pre-FFN RMSNorm -> SMEM [tg_cnt, 256]
        # (+ rb==0 MXFP8 quant in 1 single pass on r8, 2 passes on r16!).
        # 8 warps = 8 tokens in parallel; 32 lanes = 32 uint4s = all 256 cols!
        col8 = (kp << Int32(8)) + (lane << Int32(3))
        n0 = Float32(0.0)
        n1 = Float32(0.0)
        n2 = Float32(0.0)
        n3 = Float32(0.0)
        n4 = Float32(0.0)
        n5 = Float32(0.0)
        n6 = Float32(0.0)
        n7 = Float32(0.0)
        if ffn_norm_is_bf16 != Int32(0):
            nu0, nu1, nu2, nu3 = ld_global_ca_v4_u32(
                ffn_norm_base + Int64(col8) * Int64(2)
            )
            n0, n1 = unpack_bf16x2_fast(nu0)
            n2, n3 = unpack_bf16x2_fast(nu1)
            n4, n5 = unpack_bf16x2_fast(nu2)
            n6, n7 = unpack_bf16x2_fast(nu3)
        else:
            n0, n1, n2, n3 = ld_global_nc_v4_f32(ffn_norm_base + Int64(col8) * Int64(4))
            n4, n5, n6, n7 = ld_global_nc_v4_f32(
                ffn_norm_base + Int64(col8 + Int32(4)) * Int64(4)
            )

        blk32 = lane >> Int32(2)  # 0..7
        u_in_blk = lane & Int32(3)  # 0..3
        kb = (kp << Int32(1)) + (blk32 >> Int32(2))
        s_in_kb = blk32 & Int32(3)
        q_dst0 = (u_in_blk & Int32(1)) << Int32(1)
        hi_dst = u_in_blk >> Int32(1)

        n_norm_passes = 1 if tg_size == 8 else 2
        for np_i in cutlass.range_constexpr(n_norm_passes):
            lt = Int32(np_i * 8) + warp
            if lt < tg_cnt:
                tok = tg_first + lt
                y0 = Float32(0.0)
                y1 = Float32(0.0)
                y2 = Float32(0.0)
                y3 = Float32(0.0)
                y4 = Float32(0.0)
                y5 = Float32(0.0)
                y6 = Float32(0.0)
                y7 = Float32(0.0)
                if _is_tok_valid_mask(smem_tok_valid, tok) != Int32(0):
                    sq_xc_t = ld_global_ca_u32(
                        ws_base + Int64(ws_off_rs) + Int64(tok) * Int64(4)
                    )
                    rs_t = rsqrt_approx_f32(
                        u32_bits_to_f32(sq_xc_t) * Float32(1.0 / float(LAYER_HIDDEN))
                        + norm_eps
                    )
                    xu0, xu1, xu2, xu3 = ld_global_ca_v4_u32(
                        ws_base
                        + Int64(ws_off_xc)
                        + (Int64(tok) * Int64(LAYER_HIDDEN) + Int64(col8)) * Int64(2)
                    )
                    xc0, xc1 = unpack_bf16x2_fast(xu0)
                    xc2, xc3 = unpack_bf16x2_fast(xu1)
                    xc4, xc5 = unpack_bf16x2_fast(xu2)
                    xc6, xc7 = unpack_bf16x2_fast(xu3)
                    y0 = bf_round_f32(n0 * (xc0 * rs_t))
                    y1 = bf_round_f32(n1 * (xc1 * rs_t))
                    y2 = bf_round_f32(n2 * (xc2 * rs_t))
                    y3 = bf_round_f32(n3 * (xc3 * rs_t))
                    y4 = bf_round_f32(n4 * (xc4 * rs_t))
                    y5 = bf_round_f32(n5 * (xc5 * rs_t))
                    y6 = bf_round_f32(n6 * (xc6 * rs_t))
                    y7 = bf_round_f32(n7 * (xc7 * rs_t))
                st_shared_v4_u32(
                    smem_base + (lt << Int32(9)) + (lane << Int32(4)),
                    pack_bf16x2_rn(y0, y1),
                    pack_bf16x2_rn(y2, y3),
                    pack_bf16x2_rn(y4, y5),
                    pack_bf16x2_rn(y6, y7),
                )
                if rb == Int32(0):
                    am0 = fmax_f32(fabs_f32(y0), fabs_f32(y1))
                    am1 = fmax_f32(fabs_f32(y2), fabs_f32(y3))
                    am2 = fmax_f32(fabs_f32(y4), fabs_f32(y5))
                    am3 = fmax_f32(fabs_f32(y6), fabs_f32(y7))
                    amax = quad_max_f32(
                        fmax_f32(fmax_f32(am0, am1), fmax_f32(am2, am3))
                    )
                    sf, inv_s = pow2_ceil_ue8m0_and_inv(amax * Float32(1.0 / 448.0))
                    p_lo = (
                        cvt_f32_to_e4m3(y0 * inv_s)
                        | (cvt_f32_to_e4m3(y1 * inv_s) << Uint32(8))
                        | (cvt_f32_to_e4m3(y2 * inv_s) << Uint32(16))
                        | (cvt_f32_to_e4m3(y3 * inv_s) << Uint32(24))
                    )
                    p_hi = (
                        cvt_f32_to_e4m3(y4 * inv_s)
                        | (cvt_f32_to_e4m3(y5 * inv_s) << Uint32(8))
                        | (cvt_f32_to_e4m3(y6 * inv_s) << Uint32(16))
                        | (cvt_f32_to_e4m3(y7 * inv_s) << Uint32(24))
                    )
                    m_kb_base = (tok * Int32(LAYER_HIDDEN_K128) + kb) * Int32(4)
                    if cutlass.const_expr(emit_y_fp8_b12x):
                        b12x_base = (m_kb_base + u_in_blk) * Int32(8) + s_in_kb * Int32(
                            2
                        )
                        st_global_u32(
                            ws_base
                            + Int64(ws_off_y_fp8_b12x)
                            + Int64(b12x_base) * Int64(4),
                            p_lo,
                        )
                        st_global_u32(
                            ws_base
                            + Int64(ws_off_y_fp8_b12x)
                            + Int64(b12x_base + Int32(1)) * Int64(4),
                            p_hi,
                        )
                    ptx_lo = (
                        (m_kb_base + q_dst0) * Int32(8) + s_in_kb * Int32(2) + hi_dst
                    )
                    ptx_hi = (
                        (m_kb_base + q_dst0 + Int32(1)) * Int32(8)
                        + s_in_kb * Int32(2)
                        + hi_dst
                    )
                    st_global_u32(
                        ws_base + Int64(ws_off_y_fp8_ptx) + Int64(ptx_lo) * Int64(4),
                        p_lo,
                    )
                    st_global_u32(
                        ws_base + Int64(ws_off_y_fp8_ptx) + Int64(ptx_hi) * Int64(4),
                        p_hi,
                    )
                    if u_in_blk == Int32(0):
                        st_global_u8(
                            ws_base
                            + Int64(ws_off_y_sf_u32)
                            + Int64(
                                (tok * Int32(LAYER_HIDDEN_K128) + kb) * Int32(4)
                                + s_in_kb
                            ),
                            Uint8(sf),
                        )
        cute.arch.sync_threads()

        # Release phase0_ready immediately BEFORE w_router GEMV so Early SH1 starts ~2.5 us earlier!
        if rb == Int32(0) and tid == Int32(0):
            prev_p0 = atom_add_acq_rel_gpu_i32(
                ws_base + Int64(ws_off_phase0_arrive), Int32(1)
            )
            if prev_p0 == Int32(gate_kp - 1):
                st_release_gpu_u32(ws_base + Int64(ws_off_phase0_ready), Uint32(1))

        if cutlass.const_expr(tg_size == 8):
            local_tok0 = g if g < tg_cnt else (tg_cnt - Int32(1))
            k_half_off = sub_half << Int32(7)  # 0 or 128
            for ch in cutlass.range_constexpr(2):
                k_loc = k_half_off + Int32(ch * 64) + (q << Int32(4))
                k_glob = (kp << Int32(8)) + k_loc
                wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = ld_global_ef_v8_u32_ro(
                    w_router_base
                    + (Int64(row_a) * Int64(LAYER_HIDDEN) + Int64(k_glob)) * Int64(2)
                )
                wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = ld_global_ef_v8_u32_ro(
                    w_router_base
                    + (Int64(row_b) * Int64(LAYER_HIDDEN) + Int64(k_glob)) * Int64(2)
                )
                sx_ptr = smem_base + (local_tok0 << Int32(9)) + (k_loc << Int32(1))
                x0, x1, x2, x3 = ld_shared_v4_u32(sx_ptr)
                x4, x5, x6, x7 = ld_shared_v4_u32(sx_ptr + Int32(16))
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa0, wb0, wa1, wb1, x0, x1
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa2, wb2, wa3, wb3, x2, x3
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa4, wb4, wa5, wb5, x4, x5
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa6, wb6, wa7, wb7, x6, x7
                )
            # SMEM reduction of sub_half=0 + sub_half=1 -> ONE single coalesced red4!
            v0, v1, v2, v3 = _transpose_mma_16x8_tail(acc0, acc1, acc2, acc3, lane)
            tok_l = ((lane & Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
            row_q = (
                (local_w << Int32(4))
                + ((lane >> Int32(4)) << Int32(2))
                + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
            )
            red_ptr = (
                smem_base + Int32(8192) + ((tok_l * Int32(64) + row_q) << Int32(2))
            )
            if sub_half != Int32(0) and tok_l < tg_cnt:
                st_shared_v4_f32(red_ptr, v0, v1, v2, v3)
            cute.arch.sync_threads()
            if sub_half == Int32(0) and tok_l < tg_cnt:
                u0, u1, u2, u3 = ld_shared_v4_f32(red_ptr)
                dst_g = (
                    ws_base
                    + Int64(ws_off_router_logits)
                    + Int64(
                        (tg_first + tok_l) * Int32(num_experts) + rb * Int32(64) + row_q
                    )
                    * Int64(4)
                )
                red_global_add_v4_f32(dst_g, v0 + u0, v1 + u1, v2 + u2, v3 + u3)
        else:
            # r16: sub_half=0 owns tokens 0..7, sub_half=1 owns tokens 8..15 (0 atomic collision!)
            tt0 = sub_half << Int32(3)
            has_t0 = Int32(1) if tt0 < tg_cnt else Int32(0)
            local_tok0 = (tt0 + g) if (tt0 + g) < tg_cnt else (tg_cnt - Int32(1))
            if has_t0 != Int32(0):
                for ch in cutlass.range(4, unroll=1):
                    k_loc = (ch << Int32(6)) + (q << Int32(4))
                    k_glob = (kp << Int32(8)) + k_loc
                    wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = ld_global_ef_v8_u32_ro(
                        w_router_base
                        + (Int64(row_a) * Int64(LAYER_HIDDEN) + Int64(k_glob))
                        * Int64(2)
                    )
                    wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = ld_global_ef_v8_u32_ro(
                        w_router_base
                        + (Int64(row_b) * Int64(LAYER_HIDDEN) + Int64(k_glob))
                        * Int64(2)
                    )
                    sx_ptr = smem_base + (local_tok0 << Int32(9)) + (k_loc << Int32(1))
                    x0, x1, x2, x3 = ld_shared_v4_u32(sx_ptr)
                    x4, x5, x6, x7 = ld_shared_v4_u32(sx_ptr + Int32(16))
                    acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                        acc0, acc1, acc2, acc3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                        acc0, acc1, acc2, acc3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                        acc0, acc1, acc2, acc3, wa4, wb4, wa5, wb5, x4, x5
                    )
                    acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                        acc0, acc1, acc2, acc3, wa6, wb6, wa7, wb7, x6, x7
                    )
                _scatter_mma_v4_f32(
                    ws_base + Int64(ws_off_router_logits),
                    Int32(num_experts),
                    row_base,
                    tg_first,
                    tg_cnt,
                    tt0,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    lane,
                )
    else:
        # r96 (gate_kp=10, 512 cols = 8 chunks of 64 BF16s): L2-cached w_router across token groups!
        tt0 = sub_half << Int32(3)
        has_t0 = Int32(1) if tt0 < tg_cnt else Int32(0)
        tok0 = tg_first + ((tt0 + g) if (tt0 + g) < tg_cnt else (tg_cnt - Int32(1)))
        y_norm_base = ws_base + Int64(ws_off_y_norm_bf16)
        if has_t0 != Int32(0):
            for ch in cutlass.range(8, unroll=1):
                k_glob = (kp << Int32(9)) + (ch << Int32(6)) + (q << Int32(4))
                wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = ld_global_ca_v8_u32(
                    w_router_base
                    + (Int64(row_a) * Int64(LAYER_HIDDEN) + Int64(k_glob)) * Int64(2)
                )
                wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = ld_global_ca_v8_u32(
                    w_router_base
                    + (Int64(row_b) * Int64(LAYER_HIDDEN) + Int64(k_glob)) * Int64(2)
                )
                x0, x1, x2, x3, x4, x5, x6, x7 = ld_global_ca_v8_u32(
                    y_norm_base
                    + (Int64(tok0) * Int64(LAYER_HIDDEN) + Int64(k_glob)) * Int64(2)
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa0, wb0, wa1, wb1, x0, x1
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa2, wb2, wa3, wb3, x2, x3
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa4, wb4, wa5, wb5, x4, x5
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, wa6, wb6, wa7, wb7, x6, x7
                )
            _scatter_mma_v4_f32(
                ws_base + Int64(ws_off_router_logits),
                Int32(num_experts),
                row_base,
                tg_first,
                tg_cnt,
                tt0,
                acc0,
                acc1,
                acc2,
                acc3,
                lane,
            )

    cute.arch.sync_threads()
    if tid == Int32(0):
        gate_tasks_per_tg = (num_experts // 64) * gate_kp
        arr_addr = ws_base + Int64(ws_off_router_arrive) + Int64(tg) * Int64(4)
        prev_g = atom_add_acq_rel_gpu_i32(arr_addr, Int32(1))
        if prev_g == Int32(gate_tasks_per_tg - 1):
            st_global_cg_i32(arr_addr, Int32(0))
            st_release_gpu_u32(
                ws_base
                + Int64(ws_off_router_arrive)
                + Int64(Int32(max_tgs) + tg) * Int64(4),
                Uint32(1),
            )


@cute.jit
def run_route_token_full_tail(
    r_tok: Int32,
    m_live: Int32,
    has_vision_bias: Int32,
    routed_scaling_factor: Float32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    smem_base: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    cb_base: Int64,
    vcb_base: Int64,
    im_base: Int64,
    *,
    num_experts: cutlass.Constexpr,
    top_k: cutlass.Constexpr,
    max_rows: cutlass.Constexpr,
    max_tgs: cutlass.Constexpr,
    span: cutlass.Constexpr,
    log2_span: cutlass.Constexpr,
    inter_half_tiles: cutlass.Constexpr,
    score_func: cutlass.Constexpr,
    ws_off_router_logits: cutlass.Constexpr,
    ws_off_router_arrive: cutlass.Constexpr,
    ws_off_topk_w: cutlass.Constexpr,
    ws_off_ecount: cutlass.Constexpr,
    ws_off_table_routes: cutlass.Constexpr,
    ws_off_num_groups: cutlass.Constexpr,
    ws_off_entry_expert: cutlass.Constexpr,
    ws_off_entry_chunk: cutlass.Constexpr,
    ws_off_route_tgs_done: cutlass.Constexpr,
    ws_off_fc1_split_k: cutlass.Constexpr,
    ws_off_total_fc1_tasks: cutlass.Constexpr,
    ws_off_route_ready: cutlass.Constexpr,
) -> None:
    """1-CTA-per-token 8-warp cooperative Top-K + lock-free coalescing (clears router_logits in-place!)."""
    r_tg = Int32(0) if cutlass.const_expr(max_tgs == 1) else (r_tok >> Int32(4))
    if tid == Int32(0):
        spin_wait_ge_u32(
            ws_base
            + Int64(ws_off_router_arrive)
            + Int64(Int32(max_tgs) + r_tg) * Int64(4),
            Uint32(1),
        )
    cute.arch.sync_threads()

    logits_row_base = (
        ws_base
        + Int64(ws_off_router_logits)
        + Int64(r_tok * Int32(num_experts)) * Int64(4)
    )
    epw = num_experts // 8  # 48 (384E) or 16 (128E)
    e0 = warp * Int32(epw) + lane
    ok0 = Int32(1) if (cutlass.const_expr(epw >= 32) or lane < Int32(epw)) else Int32(0)
    e1 = warp * Int32(epw) + Int32(32) + lane
    ok1 = (
        Int32(1)
        if (cutlass.const_expr(epw > 32) and lane < Int32(epw - 32))
        else Int32(0)
    )

    # Always read + clear router_logits in-place so next layer's red4 starts from clean 0.0!
    x0_r = Float32(0.0)
    x1_r = Float32(0.0)
    if ok0 != Int32(0):
        addr0 = logits_row_base + Int64(e0) * Int64(4)
        x0_r = ld_global_cg_f32(addr0)
        st_global_cg_f32(addr0, Float32(0.0))
    if cutlass.const_expr(epw > 32):
        if ok1 != Int32(0):
            addr1 = logits_row_base + Int64(e1) * Int64(4)
            x1_r = ld_global_cg_f32(addr1)
            st_global_cg_f32(addr1, Float32(0.0))

    if _is_tok_valid_mask(smem_tok_valid, r_tok) != Int32(0):
        cb_row_base = cb_base
        if has_vision_bias != Int32(0):
            if ld_global_nc_u8_zext_u32_ro(im_base + Int64(r_tok)) != Uint32(0):
                cb_row_base = vcb_base

        sel0 = Float32(-3.4028234e38)
        sc0 = Float32(0.0)
        if ok0 != Int32(0):
            b0_r = ld_global_nc_f32_ro(cb_row_base + Int64(e0) * Int64(4))
            if cutlass.const_expr(score_func == "sqrtsoftplus"):
                ex0 = cute.math.exp(Float32(0.0) - fabs_f32(x0_r), fastmath=True)
                l1p0 = (
                    ex0
                    if ex0 < Float32(1e-4)
                    else cute.math.log(Float32(1.0) + ex0, fastmath=True)
                )
                sc0 = fast_sqrt_nonneg_f32(fmax_f32(x0_r, Float32(0.0)) + l1p0)
            else:
                sc0 = fast_rcp_f32(
                    Float32(1.0) + cute.math.exp(Float32(0.0) - x0_r, fastmath=True)
                )
            sl0 = sc0 + b0_r
            if sl0 == sl0:
                sel0 = sl0
            else:
                ok0 = Int32(0)

        sel1 = Float32(-3.4028234e38)
        sc1 = Float32(0.0)
        if cutlass.const_expr(epw > 32):
            if ok1 != Int32(0):
                b1_r = ld_global_nc_f32_ro(cb_row_base + Int64(e1) * Int64(4))
                if cutlass.const_expr(score_func == "sqrtsoftplus"):
                    ex1 = cute.math.exp(Float32(0.0) - fabs_f32(x1_r), fastmath=True)
                    l1p1 = (
                        ex1
                        if ex1 < Float32(1e-4)
                        else cute.math.log(Float32(1.0) + ex1, fastmath=True)
                    )
                    sc1 = fast_sqrt_nonneg_f32(fmax_f32(x1_r, Float32(0.0)) + l1p1)
                else:
                    sc1 = fast_rcp_f32(
                        Float32(1.0) + cute.math.exp(Float32(0.0) - x1_r, fastmath=True)
                    )
                sl1 = sc1 + b1_r
                if sl1 == sl1:
                    sel1 = sl1
                else:
                    ok1 = Int32(0)

        w_slot_sel = Float32(-3.4028234e38)
        w_slot_sc = Float32(0.0)
        w_slot_id = Int32(-1)
        for slot in cutlass.range_constexpr(top_k):
            b_sel = sel0 if ok0 != Int32(0) else Float32(-3.4028234e38)
            b_id = e0 if ok0 != Int32(0) else Int32(-1)
            b_sc = sc0 if ok0 != Int32(0) else Float32(0.0)
            if cutlass.const_expr(epw > 32):
                if ok1 != Int32(0) and (
                    b_id < Int32(0) or sel1 > b_sel or (sel1 == b_sel and e1 > b_id)
                ):
                    b_sel = sel1
                    b_id = e1
                    b_sc = sc1
            for sh_i in cutlass.range_constexpr(5):
                off = 16 >> sh_i
                ps = cute.arch.shuffle_sync_bfly(b_sel, offset=off)
                pi = cute.arch.shuffle_sync_bfly(b_id, offset=off)
                pc = cute.arch.shuffle_sync_bfly(b_sc, offset=off)
                if pi >= Int32(0) and (
                    b_id < Int32(0) or ps > b_sel or (ps == b_sel and pi > b_id)
                ):
                    b_sel = ps
                    b_id = pi
                    b_sc = pc
            if lane == Int32(slot):
                w_slot_sel = b_sel
                w_slot_sc = b_sc
                w_slot_id = b_id
            if ok0 != Int32(0) and e0 == b_id:
                ok0 = Int32(0)
            if cutlass.const_expr(epw > 32):
                if ok1 != Int32(0) and e1 == b_id:
                    ok1 = Int32(0)

        if lane < Int32(top_k):
            c_off = (warp * Int32(top_k) + lane) << Int32(2)
            st_shared_f32(smem_base + c_off, w_slot_sel)
            st_shared_f32(smem_base + Int32(256) + c_off, w_slot_sc)
            st_shared_i32(smem_base + Int32(512) + c_off, w_slot_id)
        cute.arch.sync_threads()

        if warp == Int32(0):
            n_cands = 8 * top_k  # 48 or 24
            m_ok0 = Int32(0)
            m_sel0 = Float32(-3.4028234e38)
            m_sc0 = Float32(0.0)
            m_id0 = Int32(-1)
            if cutlass.const_expr(n_cands >= 32) or lane < Int32(n_cands):
                m_id0 = ld_shared_i32(smem_base + Int32(512) + (lane << Int32(2)))
                if m_id0 >= Int32(0):
                    m_ok0 = Int32(1)
                    m_sel0 = ld_shared_f32(smem_base + (lane << Int32(2)))
                    m_sc0 = ld_shared_f32(smem_base + Int32(256) + (lane << Int32(2)))
            m_ok1 = Int32(0)
            m_sel1 = Float32(-3.4028234e38)
            m_sc1 = Float32(0.0)
            m_id1 = Int32(-1)
            if cutlass.const_expr(n_cands > 32):
                if lane < Int32(n_cands - 32):
                    c1_off = (lane + Int32(32)) << Int32(2)
                    m_id1 = ld_shared_i32(smem_base + Int32(512) + c1_off)
                    if m_id1 >= Int32(0):
                        m_ok1 = Int32(1)
                        m_sel1 = ld_shared_f32(smem_base + c1_off)
                        m_sc1 = ld_shared_f32(smem_base + Int32(256) + c1_off)

            slot_id = Int32(-1)
            slot_sc = Float32(0.0)
            for slot in cutlass.range_constexpr(top_k):
                b_sel = m_sel0 if m_ok0 != Int32(0) else Float32(-3.4028234e38)
                b_id = m_id0 if m_ok0 != Int32(0) else Int32(-1)
                b_sc = m_sc0 if m_ok0 != Int32(0) else Float32(0.0)
                if cutlass.const_expr(n_cands > 32):
                    if m_ok1 != Int32(0) and (
                        b_id < Int32(0)
                        or m_sel1 > b_sel
                        or (m_sel1 == b_sel and m_id1 > b_id)
                    ):
                        b_sel = m_sel1
                        b_id = m_id1
                        b_sc = m_sc1
                for sh_i in cutlass.range_constexpr(5):
                    off = 16 >> sh_i
                    ps = cute.arch.shuffle_sync_bfly(b_sel, offset=off)
                    pi = cute.arch.shuffle_sync_bfly(b_id, offset=off)
                    pc = cute.arch.shuffle_sync_bfly(b_sc, offset=off)
                    if pi >= Int32(0) and (
                        b_id < Int32(0) or ps > b_sel or (ps == b_sel and pi > b_id)
                    ):
                        b_sel = ps
                        b_id = pi
                        b_sc = pc
                if lane == Int32(slot):
                    slot_id = b_id
                    slot_sc = b_sc
                if m_ok0 != Int32(0) and m_id0 == b_id:
                    m_ok0 = Int32(0)
                if cutlass.const_expr(n_cands > 32):
                    if m_ok1 != Int32(0) and m_id1 == b_id:
                        m_ok1 = Int32(0)

            sum_sc = Float32(0.0)
            for s in cutlass.range_constexpr(top_k):
                sum_sc = sum_sc + cute.arch.shuffle_sync(slot_sc, offset=s)
            inv_sum = routed_scaling_factor * fast_rcp_f32(sum_sc + Float32(1e-20))
            if lane < Int32(top_k) and slot_id >= Int32(0):
                p_idx = r_tok * Int32(top_k) + lane
                st_global_f32(
                    ws_base + Int64(ws_off_topk_w) + Int64(p_idx) * Int64(4),
                    slot_sc * inv_sum,
                )
                pos_e = atom_add_acq_rel_gpu_i32(
                    ws_base + Int64(ws_off_ecount) + Int64(slot_id) * Int64(4),
                    Int32(1),
                )
                st_global_i32(
                    ws_base
                    + Int64(ws_off_table_routes)
                    + Int64(slot_id * Int32(max_rows) + pos_e) * Int64(4),
                    p_idx,
                )
                if (pos_e & Int32(span - 1)) == Int32(0):
                    ent = atom_add_acq_rel_gpu_i32(
                        ws_base + Int64(ws_off_num_groups), Int32(1)
                    )
                    st_global_i32(
                        ws_base + Int64(ws_off_entry_expert) + Int64(ent) * Int64(4),
                        slot_id,
                    )
                    st_global_i32(
                        ws_base + Int64(ws_off_entry_chunk) + Int64(ent) * Int64(4),
                        pos_e >> Int32(log2_span),
                    )
    cute.arch.sync_threads()
    if tid == Int32(0):
        prev_rt = atom_add_acq_rel_gpu_i32(
            ws_base + Int64(ws_off_route_tgs_done), Int32(1)
        )
        if prev_rt == m_live - Int32(1):
            ng_val = ld_global_cg_i32(ws_base + Int64(ws_off_num_groups))
            sk_val = Int32(1)
            if cutlass.const_expr(num_experts != 384) and ng_val <= Int32(7):
                sk_val = Int32(10)
            elif ng_val <= Int32(12):
                sk_val = Int32(5)
            elif ng_val <= Int32(15):
                sk_val = Int32(2)
            elif ng_val <= Int32(21):
                sk_val = Int32(4)
            elif ng_val <= Int32(31):
                sk_val = Int32(1)
            elif ng_val <= Int32(47):
                sk_val = Int32(2)
            st_global_i32(ws_base + Int64(ws_off_fc1_split_k), sk_val)
            st_global_i32(
                ws_base + Int64(ws_off_total_fc1_tasks),
                ng_val * Int32(inter_half_tiles) * sk_val,
            )
            st_release_gpu_u32(ws_base + Int64(ws_off_route_ready), Uint32(1))
