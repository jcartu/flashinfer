# SPDX-License-Identifier: Apache-2.0
"""SM12x diffusion attention: native NVFP4 QK, FP32 softmax and BF16 PV."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr

from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    fp8_e4m3_to_f32,
    pack_f32x2_to_bf16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    ld_global_bf16,
    ld_global_f32,
    ld_global_u8,
    ld_global_u16,
    ld_global_u32,
    ld_global_v4_u32,
    ldmatrix_m8n8x4_trans_b16,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    bf16_mma_m16n8k16_f32,
    nvfp4_mma_m16n8k64_f32_e2m1,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled


CHUNK = 256
BM = 64
BN = 32


@cute.jit
def _load8(addr: Int64, vector: cutlass.Constexpr):
    words = cute.make_rmem_tensor((4,), Uint32)
    if const_expr(vector):
        words[0], words[1], words[2], words[3] = ld_global_v4_u32(addr)
    else:
        for j in cutlass.range_constexpr(4):
            words[j] = Uint32(ld_global_u16(addr + 4 * j)) | (
                Uint32(ld_global_u16(addr + 4 * j + 2)) << 16
            )
    return words


class Sage3:
    def __init__(self, dim, masked, vector, fast_math, use_pdl):
        self.dim = dim
        self.masked = masked
        self.vector = vector
        self.fast_math = fast_math
        self.use_pdl = use_pdl
        # One record per row: D/2 bytes of E2M1, D/16 UE4M3 bytes,
        # then an FP32 outer scale. Negative outer scale means invalid.
        self.stride = dim // 2 + dim // 16 + 4

    @cute.jit
    def __call__(
        self,
        q: Int64,
        k: Int64,
        v: Int64,
        mask: Int64,
        out: Int64,
        sums: Int64,
        mean: Int64,
        pq: Int64,
        pk: Int64,
        pv: Int64,
        b: Int32,
        m: Int32,
        n: Int32,
        hq: Int32,
        hk: Int32,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        chunks = (n + CHUNK - 1) // CHUNK
        mp = (m + BM - 1) // BM * BM
        np = (n + BN - 1) // BN * BN
        self.partial(k, mask, sums, n, hk, chunks).launch(
            grid=(b * hk * chunks, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        self.reduce(sums, mean, chunks).launch(
            grid=(b * hk, 1, 1),
            block=(self.dim, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        self.pack(
            q, k, v, mask, mean, pq, pk, pv, m, n, hq, hk, mp, np, b * hq * mp
        ).launch(
            grid=(b * hq * (mp // 16) + b * hk * (np // 16), 1, 1),
            block=(2 * self.dim, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        self.attend(pq, pk, pv, out, m, hq, hk, mp, np, scale).launch(
            grid=(b * hq * (mp // BM), 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def partial(
        self, k: Int64, mask: Int64, sums: Int64, n: Int32, hk: Int32, chunks: Int32
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        d = const_expr(self.dim)
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        bh = block // chunks
        start = (block % chunks) * CHUNK
        col = tid % d
        total = Float32(0)
        count = Float32(0)
        for i in cutlass.range(tid // d, cutlass.min(CHUNK, n - start), 256 // d):
            row = (bh // hk) * n + start + i
            valid = Int32(1)
            if const_expr(self.masked):
                valid = Int32(ld_global_u8(mask + Int64(row)))
            if valid != 0:
                index = (row * hk + bh % hk) * d + col
                total += Float32(ld_global_bf16(k + Int64(index) * 2))
                count += Float32(1)
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(Float32, cute.make_layout((512,)), 16)
        buf[tid] = total
        buf[tid + 256] = count
        cute.arch.sync_threads()
        if tid < d:
            for j in cutlass.range_constexpr(1, 256 // d):
                total += buf[tid + j * d]
                count += buf[tid + j * d + 256]
            dst = sums + Int64(block) * ((d + 1) * 4)
            st_global_f32(dst + tid * 4, total)
            if tid == 0:
                st_global_f32(dst + d * 4, count)
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def reduce(self, sums: Int64, mean: Int64, chunks: Int32):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        d = const_expr(self.dim)
        bh = cute.arch.block_idx()[0]
        col = cute.arch.thread_idx()[0]
        total = Float32(0)
        count = Float32(0)
        for i in cutlass.range(chunks):
            src = sums + Int64(bh * chunks + i) * ((d + 1) * 4)
            total += ld_global_f32(src + col * 4)
            count += ld_global_f32(src + d * 4)
        st_global_f32(
            mean + Int64(bh * d + col) * 4,
            div_rn_f32(total, fmax_f32(count, Float32(1))),
        )
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def pack(
        self,
        q: Int64,
        k: Int64,
        v: Int64,
        mask: Int64,
        mean: Int64,
        pq: Int64,
        pk: Int64,
        pv: Int64,
        m: Int32,
        n: Int32,
        hq: Int32,
        hk: Int32,
        mp: Int32,
        np: Int32,
        qrows: Int32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        d = const_expr(self.dim)
        tid = cute.arch.thread_idx()[0]
        idx = cute.arch.block_idx()[0] * 16 + tid // (d // 8)
        col = tid % (d // 8)
        is_k = idx >= qrows
        row = cutlass.select_(is_k, idx - qrows, idx)
        padded = cutlass.select_(is_k, np, mp)
        length = cutlass.select_(is_k, n, m)
        heads = cutlass.select_(is_k, hk, hq)
        bh = row // padded
        token = row % padded
        valid = token < length
        if const_expr(self.masked):
            if is_k and valid:
                valid = Int32(ld_global_u8(mask + Int64((bh // hk) * n + token))) != 0
        src = cutlass.select_(is_k, k, q)
        dst = cutlass.select_(is_k, pk, pq) + Int64(row) * self.stride
        x = cute.make_rmem_tensor((8,), Float32)
        x.fill(Float32(0))
        values = cute.make_rmem_tensor((4,), Uint32)
        values.fill(Uint32(0))
        if valid:
            offset = (
                Int64(
                    (((bh // heads) * length + token) * heads + bh % heads) * d
                    + col * 8
                )
                * 2
            )
            words = _load8(src + offset, self.vector)
            for j in cutlass.range_constexpr(4):
                x[2 * j], x[2 * j + 1] = bfloat2_to_float2_scaled(words[j], Float32(1))
            if is_k:
                for j in cutlass.range_constexpr(8):
                    x[j] -= ld_global_f32(mean + Int64(bh * d + col * 8 + j) * 4)
                values.store(_load8(v + offset, self.vector).load())
        if is_k:
            st_global_v4_u32(
                pv + Int64(row * d + col * 8) * 2,
                values[0],
                values[1],
                values[2],
                values[3],
            )

        # A pair of lanes shares each scale. Scale the row maximum to 448*6
        # before rounding the block scales, then quantize using the rounded scale.
        peak = Float32(0)
        for j in cutlass.range_constexpr(8):
            peak = fmax_f32(peak, fabs_f32(x[j]))
        block_max = fmax_f32(peak, cute.arch.shuffle_sync_bfly(peak, offset=1))
        row_max = block_max
        for j in cutlass.range_constexpr(d // 64 + 1):
            row_max = fmax_f32(
                row_max, cute.arch.shuffle_sync_bfly(row_max, offset=2 << j)
            )
        outer = div_rn_f32(row_max, Float32(2688))
        outer = cutlass.select_(outer > 0, outer, Float32(1))
        code = cvt_f32_to_e4m3(div_rn_f32(block_max, outer * Float32(6)))
        unit = outer * fp8_e4m3_to_f32(code)
        unit = cutlass.select_(unit > 0, unit, Float32(1))
        for j in cutlass.range_constexpr(8):
            x[j] = div_rn_f32(x[j], unit)
        word = cvt_e2m1x8_f32(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
        st_global_u32(dst + col * 4, word)
        if col % 2 == 0:
            st_global_u8(dst + d // 2 + col // 2, Uint8(code))
        if col == 0:
            st_global_f32(
                dst + self.stride - 4, cutlass.select_(valid, outer, Float32(-1))
            )
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def attend(
        self,
        pq: Int64,
        pk: Int64,
        pv: Int64,
        out: Int64,
        m: Int32,
        hq: Int32,
        hk: Int32,
        mp: Int32,
        np: Int32,
        scale: Float32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        d = const_expr(self.dim)
        stride = const_expr(self.stride)
        tid = cute.arch.thread_idx()[0]
        lane = tid % 32
        r = lane // 4
        c = lane % 4
        first = cute.arch.block_idx()[0] * BM + (tid // 32) * 16
        bh = first // mp
        kbase = (bh // (hq // hk)) * np
        qbase = pq + Int64(first + r) * stride
        # Each lane owns two rows and two columns of every 16x8 accumulator.
        # Scale words for rows r and r+8 ride lanes 4*r and 4*r+1.
        a = cute.make_rmem_tensor((d // 64, 4), Uint32)
        sa = cute.make_rmem_tensor((d // 64,), Uint32)
        qs = cute.make_rmem_tensor((2,), Float32)
        for i in cutlass.range_constexpr(2):
            qs[i] = (
                ld_global_f32(qbase + 8 * i * stride + stride - 4)
                * scale
                * Float32(1.4426950408889634)
            )
        for t in cutlass.range_constexpr(d // 64):
            sa[t] = ld_global_u32(qbase + (c % 2) * 8 * stride + d // 2 + t * 4)
            for j in cutlass.range_constexpr(4):
                a[t, j] = ld_global_u32(
                    qbase + (j % 2) * 8 * stride + t * 32 + (j // 2) * 16 + c * 4
                )

        smem = cutlass.memory.SmemAllocator()
        # One extra 16-byte vector rotates successive rows across banks.
        pitch = const_expr(2 * d + 16)
        tile = smem.allocate_tensor(Uint8, cute.make_layout((BN * pitch,)), 16)
        sm = shared_ptr_to_u32(tile.iterator)
        acc = cute.make_rmem_tensor((d // 8, 4), Float32)
        acc.fill(Float32(0))
        mx = cute.make_rmem_tensor((2,), Float32)
        mx.fill(-Float32.inf)
        denom = cute.make_rmem_tensor((2,), Float32)
        denom.fill(Float32(0))
        for start in cutlass.range(0, np, BN):
            base = kbase + start
            # The four warps share V. Overlap the async copies with QK and
            # softmax; packed K is read directly in the QMMA register layout.
            for j in cutlass.range_constexpr(BN * d // (128 * 8)):
                vec = tid + j * 128
                cp_async4_shared_global(
                    sm + (vec // (d // 8)) * pitch + (vec % (d // 8)) * 16,
                    pv + Int64(base) * d * 2 + vec * 16,
                )
            cute.arch.cp_async_commit_group()
            scores = cute.make_rmem_tensor((BN // 8, 4), Float32)
            scores.fill(Float32(0))
            for j in cutlass.range_constexpr(BN // 8):
                key = pk + Int64(base + 8 * j + r) * stride
                for t in cutlass.range_constexpr(d // 64):
                    b0 = ld_global_u32(key + 32 * t + 4 * c)
                    b1 = ld_global_u32(key + 32 * t + 4 * c + 16)
                    sb = ld_global_u32(key + d // 2 + t * 4)
                    scores[j, 0], scores[j, 1], scores[j, 2], scores[j, 3] = (
                        nvfp4_mma_m16n8k64_f32_e2m1(
                            scores[j, 0],
                            scores[j, 1],
                            scores[j, 2],
                            scores[j, 3],
                            a[t, 0],
                            a[t, 1],
                            a[t, 2],
                            a[t, 3],
                            b0,
                            b1,
                            sa[t],
                            sb,
                        )
                    )
                for u in cutlass.range_constexpr(2):
                    ks = ld_global_f32(
                        pk + Int64(base + 8 * j + 2 * c + u) * stride + stride - 4
                    )
                    for i in cutlass.range_constexpr(2):
                        scores[j, 2 * i + u] = cutlass.select_(
                            ks < 0, -Float32.inf, scores[j, 2 * i + u] * qs[i] * ks
                        )

            # Retain -inf for an empty prefix, but subtract zero in that case
            # so even a fully masked first tile has exactly zero probability.
            for i in cutlass.range_constexpr(2):
                peak = mx[i]
                for j in cutlass.range_constexpr(BN // 8):
                    peak = fmax_f32(
                        peak, fmax_f32(scores[j, 2 * i], scores[j, 2 * i + 1])
                    )
                peak = fmax_f32(peak, cute.arch.shuffle_sync_bfly(peak, offset=2))
                peak = fmax_f32(peak, cute.arch.shuffle_sync_bfly(peak, offset=1))
                shift = cutlass.select_(peak == -Float32.inf, Float32(0), peak)
                alpha = cute.math.exp2(mx[i] - shift, fastmath=self.fast_math)
                mx[i] = peak
                total = Float32(0)
                for j in cutlass.range_constexpr(BN // 8):
                    for u in cutlass.range_constexpr(2):
                        p = cute.math.exp2(
                            scores[j, 2 * i + u] - shift, fastmath=self.fast_math
                        )
                        scores[j, 2 * i + u] = p
                        total += p
                total += cute.arch.shuffle_sync_bfly(total, offset=2)
                total += cute.arch.shuffle_sync_bfly(total, offset=1)
                denom[i] = denom[i] * alpha + total
                for j in cutlass.range_constexpr(d // 8):
                    acc[j, 2 * i] *= alpha
                    acc[j, 2 * i + 1] *= alpha

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            for t in cutlass.range_constexpr(BN // 16):
                prob = cute.make_rmem_tensor((4,), Uint32)
                for j in cutlass.range_constexpr(4):
                    prob[j] = pack_f32x2_to_bf16x2(
                        scores[2 * t + j // 2, 2 * (j % 2)],
                        scores[2 * t + j // 2, 2 * (j % 2) + 1],
                    )
                for j in cutlass.range_constexpr(d // 16):
                    # Matrices 0/1 cover rows 0..15 for the first eight
                    # channels; matrices 2/3 cover the next eight channels.
                    vf = ldmatrix_m8n8x4_trans_b16(
                        sm + (16 * t + lane % 16) * pitch + j * 32 + (lane // 16) * 16
                    )
                    for u in cutlass.range_constexpr(2):
                        z = 2 * j + u
                        acc[z, 0], acc[z, 1], acc[z, 2], acc[z, 3] = (
                            bf16_mma_m16n8k16_f32(
                                acc[z, 0],
                                acc[z, 1],
                                acc[z, 2],
                                acc[z, 3],
                                prob[0],
                                prob[1],
                                prob[2],
                                prob[3],
                                vf[2 * u],
                                vf[2 * u + 1],
                            )
                        )
            cute.arch.sync_threads()

        for i in cutlass.range_constexpr(2):
            row = first % mp + r + 8 * i
            if row < m:
                inv = div_rn_f32(Float32(1), fmax_f32(denom[i], Float32(1)))
                dst = out + Int64(((bh // hq * m + row) * hq + bh % hq) * d + 2 * c) * 2
                for j in cutlass.range_constexpr(d // 8):
                    pair = pack_f32x2_to_bf16x2(
                        acc[j, 2 * i] * inv, acc[j, 2 * i + 1] * inv
                    )
                    if const_expr(self.vector):
                        st_global_u32(dst + j * 16, pair)
                    else:
                        st_global_u16(dst + j * 16, pair)
                        st_global_u16(dst + j * 16 + 2, pair >> 16)
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()
