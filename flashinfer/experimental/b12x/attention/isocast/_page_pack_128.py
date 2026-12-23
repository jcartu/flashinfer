# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (repne_00603_12051)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CuTeDSL zero-host-sync Helios commit and IsoCast v3 page-local packer.

Unlike upstream 512-token PCA bisection, this path keeps four contiguous 32-token
cells per 128-token page, derives the key-only gauge from Page-0, and computes
``v_ref`` per page rather than cumulatively across super-blocks.

Packs each completed 128-token Helios page (4 cells of 32 tokens) exactly once on page
completion (``(pos + 1) % 128 == 0``) into the target physical page ``page_table[req, pos // 128]``
without mutating any previously completed page, preserving Helios immutable completed-page
ownership and enabling 100% CUDAGraph-capturable prefill, decode, and speculative commit.

Algorithm, dual Cauchy-Schwarz gauge, H_64 Walsh-Hadamard transform, and 6-plane 4-bit
quantization layout are derived from upstream IsoCast v3 by Antonio Fiumano
(``repne_00603_12051``, https://github.com/repne/isocast, commit b04d727, Apache-2.0).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint16, Uint32

from ._upstream_cutedsl import (
    ALPHA_2B,
    INV_ALPHA_2,
    PagedIsoCastPool,
    _compile_ptr,
    _ptr,
    bf16_bits_to_f32,
    current_cuda_stream,
    cvt_f32_to_bf16_bits,
    div_rn_f32,
    f16_bits_to_f32,
    f32_to_f16_bits,
    fmax_f32,
    fmin_f32,
    ld_global_f32,
    ld_global_u32,
    load_vec_bf16_to_rmem,
    pack_f32x2_to_half2,
    ptx_trap,
    quantize_k_2p2_scalar,
    quantize_v_4b_scalar,
    sqrt_rn_f32,
    st_global_f32,
    st_global_u16,
    st_global_u32,
    st_global_v2_u32,
    warp_max_f32,
    warp_sum_f32,
    warp_transform_fwd_to_smem,
)

_PAGE128_CACHE: dict = {}


def clear_page128_caches() -> None:
    """Clear compiled 128-token page commit/pack CuTeDSL kernels."""
    _PAGE128_CACHE.clear()


class ComputePage0Gauge128V3Kernel:
    """Compute Page-0 (tokens 0..127) Cauchy-Schwarz dual gauge on GPU with zero host sync.

    Grid: ``(T_max, H_kv, 1)``, Block: ``(128, 1, 1)`` (4 warps).
    Only CTAs whose token is accepted and at ``pos == 127`` execute; all others exit immediately.
    """

    def __init__(self, D: int):
        assert D in (64, 128, 256)
        self.D = int(D)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        T_max: Int32,
        H_kv: Int32,
        ring_cap: Int32,
        num_rows: Int32,
        num_reqs: Int32,
        ring_row_stride_elems: Int64,
        gauge_row_stride_elems: Int64,
        stride_m: Int32,
        d_rot: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs, T_max, H_kv, ring_cap, num_rows, num_reqs,
            ring_row_stride_elems, gauge_row_stride_elems, stride_m, d_rot,
        ).launch(grid=(T_max, H_kv, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        T_max: Int32,
        H_kv: Int32,
        ring_cap: Int32,
        num_rows: Int32,
        num_reqs: Int32,
        ring_row_stride_elems: Int64,
        gauge_row_stride_elems: Int64,
        stride_m: Int32,
        d_rot: Int32,
    ):
        (
            k_new,          # [T_max, H_kv, D] bf16
            k_raw_ring,     # [num_rows, H_kv, ring_cap, D] bf16
            positions,      # [T_max] i32
            req_ids,        # [T_max] i32
            accept_mask,    # [T_max] i32 (0/1)
            state_rows,     # [B] i32
            starts,         # [B] i32
            query_start_loc,  # [B + 1] i32
            signs,          # [D] f32
            lam_d_state,    # [num_rows, H_kv, D] f32
            signs_q_state,  # [num_rows, H_kv, D] f32
            signs_k_state,  # [num_rows, H_kv, D] f32
        ) = ptrs

        D = self.D
        E = D // 32

        alloc = cutlass.memory.SmemAllocator()
        sm_vec = alloc.allocate_tensor(Float32, cute.make_layout((4 * D,)), byte_alignment=16)
        sm_sk2 = alloc.allocate_tensor(Float32, cute.make_layout((D,)), byte_alignment=16)
        sm_raw = alloc.allocate_tensor(Float32, cute.make_layout((D,)), byte_alignment=16)

        t_idx = Int32(cute.arch.block_idx()[0])
        h = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        d_base = lane * Int32(E)

        acc = ld_global_u32(accept_mask.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)
        pos = ld_global_u32(positions.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)
        req = ld_global_u32(req_ids.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)

        if (acc != Int32(0)) & (req >= Int32(0)) & (pos == Int32(127)):
            if req >= num_reqs:
                ptx_trap()
            row = ld_global_u32(state_rows.toint() + req.to(Int64) * Int64(4)).to(Int32)
            if (row < Int32(0)) | (row >= num_rows):
                ptx_trap()
            req_start = ld_global_u32(starts.toint() + req.to(Int64) * Int64(4)).to(Int32)
            q0 = ld_global_u32(query_start_loc.toint() + req.to(Int64) * Int64(4)).to(Int32)

            xk = cute.make_rmem_tensor((E,), Float32)
            ks = cute.make_rmem_tensor((E,), Float32)
            mu_k = cute.make_rmem_tensor((E,), Float32)
            kv2 = cute.make_rmem_tensor((E,), Float32)

            ring_base_elems = row.to(Int64) * ring_row_stride_elems + h.to(Int64) * ring_cap.to(Int64) * Int64(D)
            inv_128 = Float32(1.0 / 128.0)

            # Pass 1: mean(k[0..127])
            for e in cutlass.range_constexpr(E):
                ks[e] = Float32(0.0)
            for step in cutlass.range_constexpr(32):
                src_pos = warp_id + Int32(step * 4)
                k_addr = Int64(0)
                if src_pos >= req_start:
                    src_t = q0 + (src_pos - req_start)
                    if (src_t < Int32(0)) | (src_t >= T_max):
                        ptx_trap()
                    k_addr = k_new.toint() + (src_t.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(D * 2)
                else:
                    slot = src_pos % ring_cap
                    k_addr = k_raw_ring.toint() + (ring_base_elems + slot.to(Int64) * Int64(D)) * Int64(2)
                load_vec_bf16_to_rmem(k_addr, lane, xk, E)
                for e in cutlass.range_constexpr(E):
                    ks[e] = ks[e] + xk[e]
            for e in cutlass.range_constexpr(E):
                sm_vec[warp_id * Int32(D) + d_base + Int32(e)] = ks[e]
            cute.arch.sync_threads()
            for e in cutlass.range_constexpr(E):
                s = Float32(0.0)
                for w in cutlass.range_constexpr(4):
                    s = s + Float32(sm_vec[Int32(w * D) + d_base + Int32(e)])
                mu_k[e] = s * inv_128
            cute.arch.sync_threads()

            # Pass 2: centered variance E[(k - mu_k)^2]
            for e in cutlass.range_constexpr(E):
                kv2[e] = Float32(0.0)
            for step in cutlass.range_constexpr(32):
                src_pos = warp_id + Int32(step * 4)
                k_addr = Int64(0)
                if src_pos >= req_start:
                    src_t = q0 + (src_pos - req_start)
                    if (src_t < Int32(0)) | (src_t >= T_max):
                        ptx_trap()
                    k_addr = k_new.toint() + (src_t.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(D * 2)
                else:
                    slot = src_pos % ring_cap
                    k_addr = k_raw_ring.toint() + (ring_base_elems + slot.to(Int64) * Int64(D)) * Int64(2)
                load_vec_bf16_to_rmem(k_addr, lane, xk, E)
                for e in cutlass.range_constexpr(E):
                    diff = xk[e] - mu_k[e]
                    kv2[e] = kv2[e] + diff * diff
            for e in cutlass.range_constexpr(E):
                sm_vec[warp_id * Int32(D) + d_base + Int32(e)] = kv2[e]
            cute.arch.sync_threads()

            d_i = tid
            while d_i < Int32(D):
                s = Float32(0.0)
                for w in cutlass.range_constexpr(4):
                    s = s + Float32(sm_vec[Int32(w * D) + d_i])
                sm_sk2[d_i] = s * inv_128
                d_i = d_i + Int32(128)
            cute.arch.sync_threads()

            hr = d_rot >> Int32(1)
            log_sum = Float32(0.0)
            d_i = tid
            while d_i < Int32(D):
                sk2_d = Float32(sm_sk2[d_i])
                if d_i < d_rot:
                    r = d_i
                    if d_i >= hr:
                        r = d_i - hr
                    sk2_d = Float32(0.5) * (Float32(sm_sk2[r]) + Float32(sm_sk2[r + hr]))
                rl = sqrt_rn_f32(sqrt_rn_f32(fmax_f32(sk2_d, Float32(1e-12))))
                sm_raw[d_i] = rl
                log_sum = log_sum + cute.math.log(fmax_f32(rl, Float32(1e-6)), fastmath=False)
                d_i = d_i + Int32(128)
            log_sum = warp_sum_f32(log_sum)
            if lane == Int32(0):
                sm_vec[warp_id] = log_sum
            cute.arch.sync_threads()
            tot_log = (
                Float32(sm_vec[Int32(0)])
                + Float32(sm_vec[Int32(1)])
                + Float32(sm_vec[Int32(2)])
                + Float32(sm_vec[Int32(3)])
            )
            inv_gm = cute.math.exp(-tot_log * Float32(1.0 / float(D)), fastmath=False)

            row_h_off = row.to(Int64) * gauge_row_stride_elems + h.to(Int64) * Int64(D)
            d_i = tid
            while d_i < Int32(D):
                lam = fmin_f32(fmax_f32(Float32(sm_raw[d_i]) * inv_gm, Float32(0.25)), Float32(4.0))
                st_global_f32(lam_d_state.toint() + (row_h_off + d_i.to(Int64)) * Int64(4), lam)
                j_out = d_i
                if stride_m > Int32(1):
                    j_out = (d_i % stride_m) * Int32(64) + (d_i // stride_m)
                sg = ld_global_f32(signs.toint() + j_out.to(Int64) * Int64(4))
                st_global_f32(signs_q_state.toint() + (row_h_off + j_out.to(Int64)) * Int64(4), sg * lam)
                st_global_f32(signs_k_state.toint() + (row_h_off + j_out.to(Int64)) * Int64(4), div_rn_f32(sg, lam))
                d_i = d_i + Int32(128)


class PackPage128V3Kernel:
    """Pack every newly completed 128-token Helios page (4 cells x 32 tokens) once in place.

    Grid: ``(T_max, H_kv, 1)``, Block: ``(128, 1, 1)`` (4 warps).
    Writes strictly to ``page_table[req, pos // 128]`` when ``(pos + 1) % 128 == 0`` and
    never mutates any earlier completed page. Produces bit-exact 6-plane IsoCast v3 pages
    compatible with ``Pass1V3Kernel(page_cells=4)`` and ``Pass2V3Kernel(page_cells=4)``.
    """

    def __init__(self, D: int):
        assert D in (64, 128, 256)
        self.D = int(D)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        T_max: Int32,
        H_kv: Int32,
        ring_cap: Int32,
        num_rows: Int32,
        num_reqs: Int32,
        ring_row_stride_elems: Int64,
        gauge_row_stride_elems: Int64,
        max_pages: Int32,
        num_pages: Int32,
        stride_m: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs, T_max, H_kv, ring_cap, num_rows, num_reqs,
            ring_row_stride_elems, gauge_row_stride_elems,
            max_pages, num_pages, stride_m,
        ).launch(grid=(T_max, H_kv, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        T_max: Int32,
        H_kv: Int32,
        ring_cap: Int32,
        num_rows: Int32,
        num_reqs: Int32,
        ring_row_stride_elems: Int64,
        gauge_row_stride_elems: Int64,
        max_pages: Int32,
        num_pages: Int32,
        stride_m: Int32,
    ):
        (
            k_new,            # [T_max, H_kv, D] bf16
            v_new,            # [T_max, H_kv, D] bf16
            k_raw_ring,       # [num_rows, H_kv, ring_cap, D] bf16
            v_raw_ring,       # [num_rows, H_kv, ring_cap, D] bf16
            positions,        # [T_max] i32
            req_ids,          # [T_max] i32
            accept_mask,      # [T_max] i32 (0/1)
            state_rows,       # [B] i32
            starts,           # [B] i32
            query_start_loc,  # [B + 1] i32
            signs,            # [D] f32
            signs_k_state,    # [num_rows, H_kv, D] f32
            page_table,       # [B, max_pages] i32
            plane_p1,         # [num_pages, H_kv, 4, P1_STRIDE] u8
            cell_stats,       # [num_pages, H_kv, 4, 4] f16
            plane_mo,         # [num_pages, H_kv, 4, D] bf16
            plane_v,          # [num_pages, H_kv, 4, D//16, 2, 32] i32
            s_V_out,          # [num_pages, H_kv, 4, 32] f16
            plane_k_lsb,      # [num_pages, H_kv, 4, 2, D//32, 32] i32
        ) = ptrs

        D = self.D
        K_TILES = D // 32
        D_TILES = D // 16
        P1_STRIDE = 2 * D + 8 * D + 64 + 64

        alloc = cutlass.memory.SmemAllocator()
        s_buf = alloc.allocate_tensor(Float32, cute.make_layout((32 * D,)), byte_alignment=16)
        s_c01 = alloc.allocate_tensor(Uint8, cute.make_layout((32 * D,)), byte_alignment=16)
        s_kerr2 = alloc.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
        s_vn2 = alloc.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
        s_dvn2 = alloc.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
        s_raw4 = alloc.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=16)

        t_idx = Int32(cute.arch.block_idx()[0])
        h = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        tg = lane & Int32(3)

        acc = ld_global_u32(accept_mask.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)
        pos = ld_global_u32(positions.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)
        req = ld_global_u32(req_ids.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)

        if (acc != Int32(0)) & (req >= Int32(0)) & (pos >= Int32(127)) & (((pos + Int32(1)) & Int32(127)) == Int32(0)):
            if req >= num_reqs:
                ptx_trap()
            row = ld_global_u32(state_rows.toint() + req.to(Int64) * Int64(4)).to(Int32)
            if (row < Int32(0)) | (row >= num_rows):
                ptx_trap()
            logical_page = pos >> Int32(7)
            if (logical_page < Int32(0)) | (logical_page >= max_pages):
                ptx_trap()
            pp = ld_global_u32(
                page_table.toint() + (req.to(Int64) * max_pages.to(Int64) + logical_page.to(Int64)) * Int64(4)
            ).to(Int32)
            if (pp < Int32(0)) | (pp >= num_pages):
                ptx_trap()

            req_start = ld_global_u32(starts.toint() + req.to(Int64) * Int64(4)).to(Int32)
            q0 = ld_global_u32(query_start_loc.toint() + req.to(Int64) * Int64(4)).to(Int32)

            signs_addr = signs.toint()
            sk_addr = signs_k_state.toint() + (row.to(Int64) * gauge_row_stride_elems + h.to(Int64) * Int64(D)) * Int64(4)
            ring_base_elems = row.to(Int64) * ring_row_stride_elems + h.to(Int64) * ring_cap.to(Int64) * Int64(D)
            page_start_pos = pos - Int32(127)
            phys_page_base = (pp.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(4)

            for cell_id in cutlass.range_constexpr(4):
                out_cf = phys_page_base + Int64(cell_id)
                cell_start_pos = page_start_pos + Int32(cell_id * 32)

                p1_base = plane_p1.toint() + out_cf * Int64(P1_STRIDE)
                k_bar_addr = p1_base
                k_msb_addr = p1_base + Int64(2 * D)
                s_K_addr = p1_base + Int64(10 * D)
                k_err_addr = p1_base + Int64(10 * D + 64)

                # PASS A: K gather + gauge/stride/H_64 + 2+2b quantize
                for step in cutlass.range_constexpr(8):
                    i = warp_id + Int32(step * 4)
                    src_pos = cell_start_pos + i
                    k_addr = Int64(0)
                    if src_pos >= req_start:
                        src_t = q0 + (src_pos - req_start)
                        if (src_t < Int32(0)) | (src_t >= T_max):
                            ptx_trap()
                        k_addr = k_new.toint() + (src_t.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(D * 2)
                    else:
                        slot = src_pos % ring_cap
                        k_addr = k_raw_ring.toint() + (ring_base_elems + slot.to(Int64) * Int64(D)) * Int64(2)
                    _ = warp_transform_fwd_to_smem(
                        k_addr,
                        signs_addr, sk_addr, Int32(1), stride_m, Float32(1.0),
                        s_buf, i * Int32(D), lane, D,
                    )
                cute.arch.sync_threads()

                d = tid
                while d < Int32(D):
                    ksum = Float32(0.0)
                    for i in cutlass.range_constexpr(32):
                        ksum = ksum + Float32(s_buf[Int32(i * D) + d])
                    cb_bits = cvt_f32_to_bf16_bits(ksum * Float32(1.0 / 32.0))
                    st_global_u16(k_bar_addr + d.to(Int64) * Int64(2), cb_bits)
                    cbf = bf16_bits_to_f32(cb_bits)
                    for i in cutlass.range_constexpr(32):
                        s_buf[Int32(i * D) + d] = Float32(s_buf[Int32(i * D) + d]) - cbf
                    d = d + Int32(128)
                cute.arch.sync_threads()

                for step in cutlass.range_constexpr(8):
                    i = warp_id + Int32(step * 4)
                    row_off = i * Int32(D)
                    sq_sum = Float32(0.0)
                    for ds in cutlass.range_constexpr(D // 32):
                        v = Float32(s_buf[row_off + Int32(ds * 32) + lane])
                        sq_sum = sq_sum + v * v
                    sq_sum = warp_sum_f32(sq_sum)
                    r_i = fmax_f32(sqrt_rn_f32(sq_sum * Float32(1.0 / float(D))), Float32(1e-7))
                    sk_bits = f32_to_f16_bits(r_i * Float32(INV_ALPHA_2))
                    if lane == Int32(0):
                        st_global_u16(s_K_addr + i.to(Int64) * Int64(2), sk_bits)
                    sk_f = f16_bits_to_f32(sk_bits)
                    inv_reff = div_rn_f32(Float32(1.0), fmax_f32(sk_f * Float32(ALPHA_2B), Float32(1e-7)))

                    err_sq = Float32(0.0)
                    for ds in cutlass.range_constexpr(D // 32):
                        d_i = Int32(ds * 32) + lane
                        dv = Float32(s_buf[row_off + d_i])
                        c0, c1, e2 = quantize_k_2p2_scalar(dv, inv_reff, sk_f)
                        s_c01[row_off + d_i] = ((c0 << Int32(2)) | c1).to(Uint8)
                        err_sq = err_sq + e2
                    err_sq = warp_sum_f32(err_sq)
                    if lane == Int32(0):
                        kerr_bits = f32_to_f16_bits(sqrt_rn_f32(err_sq * Float32(1.0 / float(D))))
                        st_global_u16(k_err_addr + i.to(Int64) * Int64(2), kerr_bits)
                        ke_f = f16_bits_to_f32(kerr_bits)
                        s_kerr2[i] = ke_f * ke_f
                cute.arch.sync_threads()

                k_lsb_base = plane_k_lsb.toint() + out_cf * Int64(2 * K_TILES * 32 * 4)
                t_k = warp_id
                while t_k < Int32(2 * K_TILES):
                    mt = t_k // Int32(K_TILES)
                    kt = t_k - mt * Int32(K_TILES)
                    r0 = mt * Int32(16) + gid
                    r1 = r0 + Int32(8)
                    k0 = kt * Int32(32) + Int32(4) * tg
                    k1 = k0 + Int32(16)
                    wm = Uint32(0)
                    wl = Uint32(0)
                    for j in cutlass.range_constexpr(4):
                        p00 = Uint32(s_c01[r0 * Int32(D) + k0 + Int32(j)])
                        p10 = Uint32(s_c01[r1 * Int32(D) + k0 + Int32(j)])
                        p01 = Uint32(s_c01[r0 * Int32(D) + k1 + Int32(j)])
                        p11 = Uint32(s_c01[r1 * Int32(D) + k1 + Int32(j)])
                        wm = wm | ((p00 >> Uint32(2)) << Uint32(4 * j))
                        wm = wm | ((p10 >> Uint32(2)) << Uint32(4 * j + 2))
                        wm = wm | ((p01 >> Uint32(2)) << Uint32(16 + 4 * j))
                        wm = wm | ((p11 >> Uint32(2)) << Uint32(16 + 4 * j + 2))
                        wl = wl | ((p00 & Uint32(3)) << Uint32(4 * j))
                        wl = wl | ((p10 & Uint32(3)) << Uint32(4 * j + 2))
                        wl = wl | ((p01 & Uint32(3)) << Uint32(16 + 4 * j))
                        wl = wl | ((p11 & Uint32(3)) << Uint32(16 + 4 * j + 2))
                    tile_off_b = (t_k * Int32(32) + lane).to(Int64) * Int64(4)
                    st_global_u32(k_msb_addr + tile_off_b, wm)
                    st_global_u32(k_lsb_base + tile_off_b, wl)
                    t_k = t_k + Int32(4)
                cute.arch.sync_threads()

                # PASS B: V gather + stride/H_64 + 4b quantize
                for step in cutlass.range_constexpr(8):
                    i = warp_id + Int32(step * 4)
                    src_pos = cell_start_pos + i
                    v_addr = Int64(0)
                    if src_pos >= req_start:
                        src_t = q0 + (src_pos - req_start)
                        if (src_t < Int32(0)) | (src_t >= T_max):
                            ptx_trap()
                        v_addr = v_new.toint() + (src_t.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(D * 2)
                    else:
                        slot = src_pos % ring_cap
                        v_addr = v_raw_ring.toint() + (ring_base_elems + slot.to(Int64) * Int64(D)) * Int64(2)
                    vn2 = warp_transform_fwd_to_smem(
                        v_addr,
                        signs_addr, signs_addr, Int32(0), stride_m, Float32(1.0),
                        s_buf, i * Int32(D), lane, D,
                    )
                    if lane == Int32(0):
                        s_vn2[i] = vn2
                cute.arch.sync_threads()

                v_bar_addr = plane_mo.toint() + out_cf * Int64(D * 2)
                d = tid
                while d < Int32(D):
                    vsum = Float32(0.0)
                    for i in cutlass.range_constexpr(32):
                        vsum = vsum + Float32(s_buf[Int32(i * D) + d])
                    vb_bits = cvt_f32_to_bf16_bits(vsum * Float32(1.0 / 32.0))
                    st_global_u16(v_bar_addr + d.to(Int64) * Int64(2), vb_bits)
                    vbf = bf16_bits_to_f32(vb_bits)
                    for i in cutlass.range_constexpr(32):
                        s_buf[Int32(i * D) + d] = Float32(s_buf[Int32(i * D) + d]) - vbf
                    d = d + Int32(128)
                cute.arch.sync_threads()

                for step in cutlass.range_constexpr(8):
                    i = warp_id + Int32(step * 4)
                    row_off = i * Int32(D)
                    dv_n2 = Float32(0.0)
                    for ds in cutlass.range_constexpr(D // 32):
                        dv = Float32(s_buf[row_off + Int32(ds * 32) + lane])
                        dv_n2 = dv_n2 + dv * dv
                    dv_n2 = warp_sum_f32(dv_n2)
                    inv_rv = div_rn_f32(Float32(1.0), fmax_f32(sqrt_rn_f32(dv_n2 * Float32(1.0 / float(D))), Float32(1e-7)))

                    dot_dv_mu = Float32(0.0)
                    mu2 = Float32(0.0)
                    for ds in cutlass.range_constexpr(D // 32):
                        d_i = Int32(ds * 32) + lane
                        dv = Float32(s_buf[row_off + d_i])
                        code4, mu = quantize_v_4b_scalar(dv, inv_rv)
                        s_c01[row_off + d_i] = code4.to(Uint8)
                        dot_dv_mu = dot_dv_mu + dv * mu
                        mu2 = mu2 + mu * mu
                    dot_dv_mu = warp_sum_f32(dot_dv_mu)
                    mu2 = warp_sum_f32(mu2)
                    if lane == Int32(0):
                        sv_f = fmax_f32(Float32(0.0), div_rn_f32(dot_dv_mu, fmax_f32(mu2, Float32(1e-7))))
                        st_global_u16(s_V_out.toint() + (out_cf * Int64(32) + i.to(Int64)) * Int64(2), f32_to_f16_bits(sv_f))
                        s_dvn2[i] = dv_n2
                cute.arch.sync_threads()

                if warp_id == Int32(0):
                    vn2_i = Float32(s_vn2[lane])
                    v_max_norm = warp_max_f32(sqrt_rn_f32(vn2_i))
                    v_n2_sum = warp_sum_f32(vn2_i)
                    dv_n2_sum = warp_sum_f32(Float32(s_dvn2[lane]))
                    ke2_sum = warp_sum_f32(Float32(s_kerr2[lane]))
                    if lane == Int32(0):
                        s_raw4[Int32(cell_id * 4 + 0)] = v_max_norm
                        s_raw4[Int32(cell_id * 4 + 1)] = sqrt_rn_f32(dv_n2_sum * Float32(1.0 / 32.0))
                        s_raw4[Int32(cell_id * 4 + 2)] = sqrt_rn_f32(ke2_sum * Float32(1.0 / 32.0))
                        s_raw4[Int32(cell_id * 4 + 3)] = v_n2_sum * Float32(1.0 / 32.0)

                pv_base = plane_v.toint() + out_cf * Int64(D_TILES * 2 * 32 * 4)
                t_v = warp_id
                while t_v < Int32(D_TILES * 2):
                    dt = t_v >> Int32(1)
                    tt = t_v & Int32(1)
                    d0 = dt * Int32(16) + gid
                    d1 = d0 + Int32(8)
                    i0 = tt * Int32(16) + Int32(4) * tg
                    lo16 = (
                        Uint32(s_c01[(i0 + Int32(0)) * Int32(D) + d0])
                        | (Uint32(s_c01[(i0 + Int32(1)) * Int32(D) + d0]) << Uint32(4))
                        | (Uint32(s_c01[(i0 + Int32(2)) * Int32(D) + d0]) << Uint32(8))
                        | (Uint32(s_c01[(i0 + Int32(3)) * Int32(D) + d0]) << Uint32(12))
                    )
                    hi16 = (
                        Uint32(s_c01[(i0 + Int32(0)) * Int32(D) + d1])
                        | (Uint32(s_c01[(i0 + Int32(1)) * Int32(D) + d1]) << Uint32(4))
                        | (Uint32(s_c01[(i0 + Int32(2)) * Int32(D) + d1]) << Uint32(8))
                        | (Uint32(s_c01[(i0 + Int32(3)) * Int32(D) + d1]) << Uint32(12))
                    )
                    st_global_u32(pv_base + (t_v * Int32(32) + lane).to(Int64) * Int64(4), lo16 | (hi16 << Uint32(16)))
                    t_v = t_v + Int32(4)
                cute.arch.sync_threads()

            # Write page-local normalized cell_stats for all 4 cells (pure & deterministic per page)
            if tid < Int32(4):
                v_mean = (
                    Float32(s_raw4[Int32(3)])
                    + Float32(s_raw4[Int32(7)])
                    + Float32(s_raw4[Int32(11)])
                    + Float32(s_raw4[Int32(15)])
                ) * Float32(0.25)
                inv_vr = div_rn_f32(Float32(1.0), fmax_f32(sqrt_rn_f32(v_mean), Float32(1e-6)))
                r0 = Float32(s_raw4[tid * Int32(4) + Int32(0)])
                r1 = Float32(s_raw4[tid * Int32(4) + Int32(1)])
                r2 = Float32(s_raw4[tid * Int32(4) + Int32(2)])
                h01 = pack_f32x2_to_half2(r0 * inv_vr, r1 * inv_vr)
                h23 = pack_f32x2_to_half2(r2, Float32(0.0))
                st_global_v2_u32(cell_stats.toint() + (phys_page_base + tid.to(Int64)) * Int64(8), h01, h23)


class AppendRawRing128V3Kernel:
    """Append accepted K/V tokens into the per-row circular exact ring without data races.

    When a single request appends more than ``ring_cap`` tokens in one prefill chunk, only
    the newest ``ring_cap`` tokens are written so concurrent CTAs never race on the same slot.
    Grid: ``(T_max, H_kv, 1)``, Block: ``(128, 1, 1)``.
    """

    def __init__(self, D: int):
        assert D in (64, 128, 256)
        self.D = int(D)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        T_max: Int32,
        H_kv: Int32,
        ring_cap: Int32,
        num_rows: Int32,
        num_reqs: Int32,
        ring_row_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs, H_kv, ring_cap, num_rows, num_reqs, ring_row_stride_elems
        ).launch(grid=(T_max, H_kv, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        ring_cap: Int32,
        num_rows: Int32,
        num_reqs: Int32,
        ring_row_stride_elems: Int64,
    ):
        (
            k_new,          # [T_max, H_kv, D] bf16
            v_new,          # [T_max, H_kv, D] bf16
            k_raw_ring,     # [num_rows, H_kv, ring_cap, D] bf16 (row stride = ring_row_stride_elems)
            v_raw_ring,     # [num_rows, H_kv, ring_cap, D] bf16 (row stride = ring_row_stride_elems)
            positions,      # [T_max] i32
            req_ids,        # [T_max] i32
            accept_mask,    # [T_max] i32 (0/1)
            state_rows,     # [B] i32
            end_positions,  # [B] i32 (exclusive end pos of accepted tokens per request)
        ) = ptrs

        D = self.D
        t_idx = Int32(cute.arch.block_idx()[0])
        h = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])

        acc = ld_global_u32(accept_mask.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)
        pos = ld_global_u32(positions.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)
        req = ld_global_u32(req_ids.toint() + t_idx.to(Int64) * Int64(4)).to(Int32)

        if (acc != Int32(0)) & (req >= Int32(0)) & (pos >= Int32(0)):
            if req >= num_reqs:
                ptx_trap()
            end_p = ld_global_u32(end_positions.toint() + req.to(Int64) * Int64(4)).to(Int32)
            if pos >= (end_p - ring_cap):
                row = ld_global_u32(state_rows.toint() + req.to(Int64) * Int64(4)).to(Int32)
                if (row < Int32(0)) | (row >= num_rows):
                    ptx_trap()
                slot = pos % ring_cap
                src_base = (t_idx.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(D)
                dst_base = (
                    row.to(Int64) * ring_row_stride_elems
                    + (h.to(Int64) * ring_cap.to(Int64) + slot.to(Int64)) * Int64(D)
                )
                # Copy 2 BF16 elements (4 bytes) per thread for strictly 4B-aligned coalesced transfers
                d_pair = tid
                while d_pair < Int32(D // 2):
                    byte_off = d_pair.to(Int64) * Int64(4)
                    kv_u32 = ld_global_u32(k_new.toint() + src_base * Int64(2) + byte_off)
                    vv_u32 = ld_global_u32(v_new.toint() + src_base * Int64(2) + byte_off)
                    st_global_u32(k_raw_ring.toint() + dst_base * Int64(2) + byte_off, kv_u32)
                    st_global_u32(v_raw_ring.toint() + dst_base * Int64(2) + byte_off, vv_u32)
                    d_pair = d_pair + Int32(128)


def _get_page0_gauge_kernel(dev_idx: int, D: int):
    key = ("page0_gauge_128", dev_idx, int(D))
    k = _PAGE128_CACHE.get(key)
    if k is None:
        with torch.cuda.device(dev_idx):
            st = current_cuda_stream()
            ptrs = (
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Float32),
                _compile_ptr(dev_idx, Float32),
                _compile_ptr(dev_idx, Float32),
                _compile_ptr(dev_idx, Float32),
            )
            k = cute.compile(
                ComputePage0Gauge128V3Kernel(D),
                ptrs, Int32(1), Int32(1), Int32(256), Int32(1), Int32(1),
                Int64(256 * D), Int64(D), Int32(1), Int32(0), st,
            )
        _PAGE128_CACHE[key] = k
    return k


def _get_pack_page128_kernel(dev_idx: int, D: int):
    key = ("pack_page_128", dev_idx, int(D))
    k = _PAGE128_CACHE.get(key)
    if k is None:
        with torch.cuda.device(dev_idx):
            st = current_cuda_stream()
            ptrs = (
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Float32),
                _compile_ptr(dev_idx, Float32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Uint8),
                _compile_ptr(dev_idx, Float16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Float16),
                _compile_ptr(dev_idx, Int32),
            )
            k = cute.compile(
                PackPage128V3Kernel(D),
                ptrs, Int32(1), Int32(1), Int32(256), Int32(1), Int32(1),
                Int64(256 * D), Int64(D), Int32(1), Int32(1), Int32(1), st,
            )
        _PAGE128_CACHE[key] = k
    return k


def _get_append_ring_kernel(dev_idx: int, D: int):
    key = ("append_ring_128", dev_idx, int(D))
    k = _PAGE128_CACHE.get(key)
    if k is None:
        with torch.cuda.device(dev_idx):
            st = current_cuda_stream()
            ptrs = (
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, BFloat16),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
                _compile_ptr(dev_idx, Int32),
            )
            k = cute.compile(
                AppendRawRing128V3Kernel(D),
                ptrs, Int32(1), Int32(1), Int32(256), Int32(1), Int32(1),
                Int64(256 * D), st,
            )
        _PAGE128_CACHE[key] = k
    return k


def prewarm_page_pack_128_kernels(device: torch.device, dims: tuple[int, ...] = (128,)) -> None:
    """Precompile the 128-token Helios page commit/pack CuTeDSL kernels."""
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    for d in dims:
        _get_page0_gauge_kernel(dev_idx, int(d))
        _get_pack_page128_kernel(dev_idx, int(d))
        _get_append_ring_kernel(dev_idx, int(d))


@torch.no_grad()
def commit_and_pack_pages_128_cutedsl(
    *,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_raw_ring: torch.Tensor,
    v_raw_ring: torch.Tensor,
    lam_d_state: torch.Tensor,
    signs_q_state: torch.Tensor,
    signs_k_state: torch.Tensor,
    pool: PagedIsoCastPool,
    page_table: torch.Tensor,
    positions: torch.Tensor,
    req_ids: torch.Tensor,
    accept_mask: torch.Tensor,
    state_rows: torch.Tensor,
    starts: torch.Tensor,
    query_start_loc: torch.Tensor,
    end_positions: torch.Tensor,
    signs: torch.Tensor,
    stride_m: int = 1,
    d_rot: int = 0,
    pack_pages: bool = True,
    append_ring: bool = True,
) -> None:
    """Zero-host-sync GPU commit of accepted K/V tokens + one-shot 128-token Helios page packing."""
    t_max, h_kv, d = (int(x) for x in k_new.shape)
    if t_max == 0 or (not pack_pages and not append_ring):
        return
    if pool.page_cells != 4:
        raise ValueError(f"commit_and_pack_pages_128 requires page_cells=4, got {pool.page_cells}")
    if d not in (64, 128, 256) or pool.D != d or pool.H_kv != h_kv:
        raise ValueError(f"geometry mismatch: k_new={(t_max, h_kv, d)}, pool=(H_kv={pool.H_kv}, D={pool.D})")
    if int(stride_m) not in (1, d // 64):
        raise ValueError(f"stride_m must be 1 or {d // 64}, got {stride_m}")
    if not (0 <= int(d_rot) <= d and int(d_rot) % 2 == 0):
        raise ValueError(f"d_rot must be even in [0, {d}], got {d_rot}")
    num_rows = int(k_raw_ring.shape[0])
    ring_cap = int(k_raw_ring.shape[2])
    if ring_cap < 128:
        raise ValueError(f"ring_cap must be >= 128 for 128-token page packing, got {ring_cap}")
    if k_raw_ring.shape != (num_rows, h_kv, ring_cap, d) or v_raw_ring.shape != k_raw_ring.shape:
        raise ValueError(f"k_raw_ring/v_raw_ring shape mismatch: {k_raw_ring.shape} vs {v_raw_ring.shape}")
    if (
        k_raw_ring.stride(3) != 1
        or k_raw_ring.stride(2) != d
        or k_raw_ring.stride(1) != ring_cap * d
        or v_raw_ring.stride() != k_raw_ring.stride()
    ):
        raise ValueError(
            f"k_raw_ring/v_raw_ring inner dims must be contiguous with matching row stride; "
            f"got k={k_raw_ring.stride()}, v={v_raw_ring.stride()}"
        )
    ring_row_stride = int(k_raw_ring.stride(0))
    if num_rows > 1 and ring_row_stride < h_kv * ring_cap * d:
        raise ValueError(f"k_raw_ring row stride {ring_row_stride} < {h_kv * ring_cap * d}")
    for name, st_t in (("lam_d_state", lam_d_state), ("signs_q_state", signs_q_state), ("signs_k_state", signs_k_state)):
        if st_t.shape != (num_rows, h_kv, d):
            raise ValueError(f"{name} shape {tuple(st_t.shape)} != {(num_rows, h_kv, d)}")
        if st_t.stride(2) != 1 or st_t.stride(1) != d:
            raise ValueError(f"{name} inner dims must be contiguous, got stride {st_t.stride()}")
    gauge_row_stride = int(lam_d_state.stride(0))
    if signs_q_state.stride(0) != gauge_row_stride or signs_k_state.stride(0) != gauge_row_stride:
        raise ValueError(
            f"gauge state row strides must match: lam_d={gauge_row_stride}, "
            f"signs_q={signs_q_state.stride(0)}, signs_k={signs_k_state.stride(0)}"
        )
    if num_rows > 1 and gauge_row_stride < h_kv * d:
        raise ValueError(f"gauge state row stride {gauge_row_stride} < {h_kv * d}")

    num_reqs = int(state_rows.shape[0])
    if (
        int(starts.shape[0]) != num_reqs
        or int(end_positions.shape[0]) != num_reqs
        or int(page_table.shape[0]) != num_reqs
        or int(query_start_loc.shape[0]) < num_reqs
    ):
        raise ValueError("request metadata batch dimensions do not match state_rows")
    if (
        int(positions.shape[0]) != t_max
        or int(req_ids.shape[0]) != t_max
        or int(accept_mask.shape[0]) != t_max
    ):
        raise ValueError("token metadata lengths do not match k_new.shape[0]")

    dev = k_new.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    max_pages = int(page_table.shape[1])

    k_in = k_new.contiguous()
    v_in = v_new.contiguous()
    pos_i32 = positions.to(torch.int32).contiguous()
    req_i32 = req_ids.to(torch.int32).contiguous()
    acc_i32 = accept_mask.to(torch.int32).contiguous()
    rows_i32 = state_rows.to(torch.int32).contiguous()
    starts_i32 = starts.to(torch.int32).contiguous()
    qsl_i32 = query_start_loc.to(torch.int32).contiguous()
    end_i32 = end_positions.to(torch.int32).contiguous()
    pt_i32 = page_table.to(torch.int32).contiguous()

    fn_g0 = _get_page0_gauge_kernel(dev_idx, d)
    fn_pk = _get_pack_page128_kernel(dev_idx, d)
    fn_ap = _get_append_ring_kernel(dev_idx, d)

    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        if pack_pages:
            fn_g0(
                (
                    _ptr(k_in, BFloat16),
                    _ptr(k_raw_ring, BFloat16),
                    _ptr(pos_i32, Int32),
                    _ptr(req_i32, Int32),
                    _ptr(acc_i32, Int32),
                    _ptr(rows_i32, Int32),
                    _ptr(starts_i32, Int32),
                    _ptr(qsl_i32, Int32),
                    _ptr(signs, Float32),
                    _ptr(lam_d_state, Float32),
                    _ptr(signs_q_state, Float32),
                    _ptr(signs_k_state, Float32),
                ),
                Int32(t_max), Int32(h_kv), Int32(ring_cap), Int32(num_rows), Int32(num_reqs),
                Int64(ring_row_stride), Int64(gauge_row_stride),
                Int32(int(stride_m)), Int32(int(d_rot)), st,
            )
            fn_pk(
                (
                    _ptr(k_in, BFloat16),
                    _ptr(v_in, BFloat16),
                    _ptr(k_raw_ring, BFloat16),
                    _ptr(v_raw_ring, BFloat16),
                    _ptr(pos_i32, Int32),
                    _ptr(req_i32, Int32),
                    _ptr(acc_i32, Int32),
                    _ptr(rows_i32, Int32),
                    _ptr(starts_i32, Int32),
                    _ptr(qsl_i32, Int32),
                    _ptr(signs, Float32),
                    _ptr(signs_k_state, Float32),
                    _ptr(pt_i32, Int32),
                    _ptr(pool.plane_p1, Uint8),
                    _ptr(pool.cell_stats, Float16),
                    _ptr(pool.plane_mo, BFloat16),
                    _ptr(pool.plane_v, Int32),
                    _ptr(pool.s_V, Float16),
                    _ptr(pool.plane_k_lsb, Int32),
                ),
                Int32(t_max), Int32(h_kv), Int32(ring_cap), Int32(num_rows), Int32(num_reqs),
                Int64(ring_row_stride), Int64(gauge_row_stride),
                Int32(max_pages), Int32(int(pool.num_pages)), Int32(int(stride_m)), st,
            )
        if append_ring:
            fn_ap(
                (
                    _ptr(k_in, BFloat16),
                    _ptr(v_in, BFloat16),
                    _ptr(k_raw_ring, BFloat16),
                    _ptr(v_raw_ring, BFloat16),
                    _ptr(pos_i32, Int32),
                    _ptr(req_i32, Int32),
                    _ptr(acc_i32, Int32),
                    _ptr(rows_i32, Int32),
                    _ptr(end_i32, Int32),
                ),
                Int32(t_max), Int32(h_kv), Int32(ring_cap), Int32(num_rows), Int32(num_reqs),
                Int64(ring_row_stride), st,
            )
