# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CuTe-DSL four-or-six NVFP4 / MXFP8 activation quantizers and route helpers."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2

from ._math import (
    FP32_MAX,
    div_rn_f32,
    e2m1x2_pack_and_roundtrip,
    e4m3_byte_to_f32,
    f32_as_u32,
    f32_to_e4m3_byte,
    rcp_rn_f32,
    shfl_xor_f32,
    ue8m0_byte_to_f32,
)
from ._tuning import (
    SMEM_LIMIT_BYTES,
    quant_nvfp4_smem_bytes,
    small_route_pack_smem_bytes,
)


@dsl_user_op
def _bf16x2_to_f32x2(word: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.bf16 $0, lo;
            cvt.f32.bf16 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32_to_e4m3x2_u16(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 out16;
                cvt.rn.satfinite.e4m3x2.f32 out16, $2, $1;
                cvt.u32.u16 $0, out16;
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class SituInputQuantNVFP4Kernel:
    """Exact Inkling-2-Mini four-or-six MAE block-16 NVFP4 row quantizer.

    Grid ``(M, 1, 1)``, block ``(128, 1, 1)`` (4 warps).
    Pass 1 buffers the BF16 row into SMEM while computing row amax (zero Pass-2
    HBM reads); Pass 2 loads 16B ``ld_shared_v4_u32`` vectors and writes packed
    FP4 blocks with 64-bit ``st_global_v2_u32``.
    Matches ``situ_experts._quantize(..., FP4=True)`` bit-for-bit on SM120/SM121.
    """

    def __init__(
        self,
        hidden: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        if hidden % 16 != 0:
            raise ValueError(f"hidden must be a multiple of 16, got {hidden}")
        self.hidden = int(hidden)
        self.num_blocks = self.hidden // 16
        self.threads = 128
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.smem_bytes = quant_nvfp4_smem_bytes(self.hidden)
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"NVFP4 input quantizer requires {self.smem_bytes} B shared memory for "
                f"hidden={self.hidden}, exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
            )

    def _get_shared_storage_cls(self):
        row_bytes = self.hidden * 2

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "warp_max": cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16],
            "row_bf16": cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, row_bytes], 16
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # [M, K] bf16
        mQ: cute.Tensor,  # [M, K//2] u8
        mS: cute.Tensor,  # [M, K//16] u8 (E4M3FN bits)
        mOuter: cute.Tensor,  # [M] f32 (stores amax, matching situ_experts)
        stream: cuda.CUstream,
    ):
        m_rows = mX.shape[0]
        self.kernel(mX, mQ, mS, mOuter).launch(
            grid=(m_rows, 1, 1),
            block=[self.threads, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        mOuter: cute.Tensor,
    ):
        row = Int32(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        warp_max_s = storage.warp_max.get_tensor(cute.make_layout((8,)))
        row_s_addr = shared_ptr_to_u32(storage.row_bf16.data_ptr())
        row_x_ptr = get_ptr_as_int64(mX, Int64(row) * Int64(self.hidden))

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        # Pass 1: 16B vectorized global load -> SMEM stage + exact row amax (reads HBM ONCE).
        local_max = Float32(0.0)
        vecs_per_row: cutlass.Constexpr = self.hidden // 8
        iters_max: cutlass.Constexpr = (vecs_per_row + self.threads - 1) // self.threads
        for it in cutlass.range_constexpr(iters_max):
            v = tid + Int32(it * self.threads)
            if v < Int32(vecs_per_row):
                w0, w1, w2, w3 = ld_global_v4_u32(row_x_ptr + Int64(v) * Int64(16))
                st_shared_v4_u32(row_s_addr + v * Int32(16), w0, w1, w2, w3)
                for w in (w0, w1, w2, w3):
                    a0, a1 = _bf16x2_to_f32x2(w)
                    local_max = fmax_f32(
                        local_max, fmax_f32(fabs_f32(a0), fabs_f32(a1))
                    )

        local_max = fmax_f32(local_max, shfl_xor_f32(local_max, 16))
        local_max = fmax_f32(local_max, shfl_xor_f32(local_max, 8))
        local_max = fmax_f32(local_max, shfl_xor_f32(local_max, 4))
        local_max = fmax_f32(local_max, shfl_xor_f32(local_max, 2))
        local_max = fmax_f32(local_max, shfl_xor_f32(local_max, 1))
        if lane == Int32(0):
            warp_max_s[warp] = local_max
        cute.arch.barrier()

        if tid == Int32(0):
            m0 = fmax_f32(warp_max_s[0], warp_max_s[1])
            m1 = fmax_f32(warp_max_s[2], warp_max_s[3])
            row_amax = fmax_f32(m0, m1)
            warp_max_s[4] = row_amax
            mOuter[row] = row_amax
        cute.arch.barrier()

        amax = warp_max_s[4]
        encode = div_rn_f32(Float32(1536.0), amax)
        if amax == Float32(0.0) or encode > Float32(FP32_MAX):
            encode = Float32(FP32_MAX)
        decoder = div_rn_f32(Float32(1.0), encode)
        outer = amax * Float32(1.0 / 1536.0)

        # Pass 2: one thread per 16-element block (2x 16B SMEM reads, 64-bit global store).
        row_q_ptr = get_ptr_as_int64(mQ, Int64(row) * Int64(self.hidden // 2))
        blk_iters: cutlass.Constexpr = (
            self.num_blocks + self.threads - 1
        ) // self.threads
        for it in cutlass.range_constexpr(blk_iters):
            blk = tid + Int32(it * self.threads)
            if blk < Int32(self.num_blocks):
                vals = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                blk_s_addr = row_s_addr + blk * Int32(32)
                sw0, sw1, sw2, sw3 = ld_shared_v4_u32(blk_s_addr)
                sw4, sw5, sw6, sw7 = ld_shared_v4_u32(blk_s_addr + Int32(16))
                bmax = Float32(0.0)
                words = (sw0, sw1, sw2, sw3, sw4, sw5, sw6, sw7)
                for p in cutlass.range_constexpr(8):
                    v0, v1 = _bf16x2_to_f32x2(words[p])
                    vals[2 * p] = v0
                    vals[2 * p + 1] = v1
                    bmax = fmax_f32(bmax, fmax_f32(fabs_f32(v0), fabs_f32(v1)))

                raw6 = bmax * (encode * Float32(1.0 / 6.0))
                if raw6 > Float32(448.0):
                    raw6 = Float32(448.0)
                raw4 = bmax * (encode * Float32(0.25))
                if raw4 > Float32(448.0):
                    raw4 = Float32(448.0)
                s6_u8 = f32_to_e4m3_byte(raw6)
                s4_u8 = f32_to_e4m3_byte(raw4)
                s6_f = e4m3_byte_to_f32(s6_u8)
                s4_f = e4m3_byte_to_f32(s4_u8)

                inv6 = div_rn_f32(Float32(1.0), s6_f * decoder)
                if s6_f * decoder == Float32(0.0) or inv6 > Float32(FP32_MAX):
                    inv6 = Float32(FP32_MAX)
                inv4 = div_rn_f32(Float32(1.0), s4_f * decoder)
                if s4_f * decoder == Float32(0.0) or inv4 > Float32(FP32_MAX):
                    inv4 = Float32(FP32_MAX)

                p6_lo = Uint32(0)
                p6_hi = Uint32(0)
                p4_lo = Uint32(0)
                p4_hi = Uint32(0)
                err6 = Float32(0.0)
                err4 = Float32(0.0)
                s6_out = s6_f * outer
                s4_out = s4_f * outer
                for p in cutlass.range_constexpr(8):
                    x0 = vals[2 * p]
                    x1 = vals[2 * p + 1]
                    b6, r6_0, r6_1 = e2m1x2_pack_and_roundtrip(x0 * inv6, x1 * inv6)
                    b4, r4_0, r4_1 = e2m1x2_pack_and_roundtrip(x0 * inv4, x1 * inv4)
                    err6 = (
                        err6
                        + fabs_f32(r6_0 * s6_out - x0)
                        + fabs_f32(r6_1 * s6_out - x1)
                    )
                    err4 = (
                        err4
                        + fabs_f32(r4_0 * s4_out - x0)
                        + fabs_f32(r4_1 * s4_out - x1)
                    )
                    if const_expr(p < 4):
                        p6_lo = p6_lo | (b6 << Uint32(p * 8))
                        p4_lo = p4_lo | (b4 << Uint32(p * 8))
                    else:
                        p6_hi = p6_hi | (b6 << Uint32((p - 4) * 8))
                        p4_hi = p4_hi | (b4 << Uint32((p - 4) * 8))

                use4 = err4 < err6
                out_lo = Uint32(cutlass.select_(use4, p4_lo, p6_lo))
                out_hi = Uint32(cutlass.select_(use4, p4_hi, p6_hi))
                out_s = Uint32(cutlass.select_(use4, s4_u8, s6_u8))
                st_global_v2_u32(row_q_ptr + Int64(blk) * Int64(8), out_lo, out_hi)
                mS[row, blk] = out_s.to(Uint8)


class SituInputQuantMXFP8Kernel:
    """Exact Inkling-2-Mini MXFP8 block-32 UE8M0 row quantizer.

    Uses 4-lane warp-cooperative subgroups (8 blocks per warp, up to 32 blocks per CTA (with predicated partial tail tile))
    with contiguous 16B ``ld_global_v4_u32`` reads (100% cache-sector
    utilization), 2-step butterfly ``shfl_xor`` block amax reduction, coalesced
    8B ``st_global_v2_u32`` stores, and multi-CTA K-tiling ``grid=(M, k_tiles, 1)``.
    """

    def __init__(
        self,
        hidden: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        if hidden % 32 != 0:
            raise ValueError(f"MXFP8 hidden must be a multiple of 32, got {hidden}")
        self.hidden = int(hidden)
        self.num_blocks = self.hidden // 32
        self.threads = 128
        self.blocks_per_cta = 32  # 4 lanes/block -> 32 blocks/CTA (1024 elems/CTA)
        self.k_tiles = (
            self.num_blocks + self.blocks_per_cta - 1
        ) // self.blocks_per_cta
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # [M, K] bf16
        mQ: cute.Tensor,  # [M, K] u8 (E4M3FN bits)
        mS: cute.Tensor,  # [M, K//32] u8 (UE8M0)
        stream: cuda.CUstream,
    ):
        self.kernel(mX, mQ, mS).launch(
            grid=(mX.shape[0], self.k_tiles, 1),
            block=[self.threads, 1, 1],
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mX: cute.Tensor, mQ: cute.Tensor, mS: cute.Tensor):
        row = Int32(cute.arch.block_idx()[0])
        tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        blk = tile * Int32(self.blocks_per_cta) + (tid >> Int32(2))
        glane = tid & Int32(3)

        row_x_ptr = get_ptr_as_int64(mX, Int64(row) * Int64(self.hidden))
        row_q_ptr = get_ptr_as_int64(mQ, Int64(row) * Int64(self.hidden))

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        lmax = Float32(0.0)

        if blk < Int32(self.num_blocks):
            bx_ptr = row_x_ptr + (Int64(blk) * Int64(4) + Int64(glane)) * Int64(16)
            w0, w1, w2, w3 = ld_global_v4_u32(bx_ptr)
            v0, v1 = _bf16x2_to_f32x2(w0)
            v2, v3 = _bf16x2_to_f32x2(w1)
            v4, v5 = _bf16x2_to_f32x2(w2)
            v6, v7 = _bf16x2_to_f32x2(w3)
            m01 = fmax_f32(fabs_f32(v0), fabs_f32(v1))
            m23 = fmax_f32(fabs_f32(v2), fabs_f32(v3))
            m45 = fmax_f32(fabs_f32(v4), fabs_f32(v5))
            m67 = fmax_f32(fabs_f32(v6), fabs_f32(v7))
            lmax = fmax_f32(fmax_f32(m01, m23), fmax_f32(m45, m67))

        # Convergent 4-lane subgroup butterfly max across all 32 warp lanes.
        bmax = fmax_f32(lmax, shfl_xor_f32(lmax, 2))
        bmax = fmax_f32(bmax, shfl_xor_f32(bmax, 1))

        if blk < Int32(self.num_blocks):
            raw = bmax * Float32(1.0 / 448.0)
            min_f = Float32(2.0**-127)
            raw_bits = f32_as_u32(raw)
            exp = ((raw_bits + Uint32(0x007FFFFF)) & Uint32(0x7F800000)) >> Uint32(23)
            if raw <= min_f:
                exp = Uint32(0)
            elif exp > Uint32(254):
                exp = Uint32(254)
            scale = ue8m0_byte_to_f32(exp)
            inv = rcp_rn_f32(scale)
            if exp == Uint32(0):
                inv = Float32(2.0**127)

            e01 = _f32_to_e4m3x2_u16(v0 * inv, v1 * inv)
            e23 = _f32_to_e4m3x2_u16(v2 * inv, v3 * inv)
            e45 = _f32_to_e4m3x2_u16(v4 * inv, v5 * inv)
            e67 = _f32_to_e4m3x2_u16(v6 * inv, v7 * inv)
            q_lo = e01 | (e23 << Uint32(16))
            q_hi = e45 | (e67 << Uint32(16))
            bq_ptr = row_q_ptr + (Int64(blk) * Int64(4) + Int64(glane)) * Int64(8)
            st_global_v2_u32(bq_ptr, q_lo, q_hi)
            if glane == Int32(0):
                mS[row, blk] = exp.to(Uint8)


class SituSmallRoutePackKernel:
    """Single-CTA deterministic route grouper for decode (M <= 16, R <= 128).

    Replaces three Triton launches (``_clear``, ``_pack``, ``_tasks``) with one
    single-CTA launch producing:
      - ``active_experts[slot]``: expert id (or -1 if unused slot), ``slot < max_slots``
      - ``active_counts[slot]``: number of routes assigned to that expert
      - ``active_routes[slot, k]``: route index ``0..R-1`` in deterministic ascending order

    When ``use_pdl=True``, route packing runs overlapped with the preceding
    ``quant_fc1`` kernel (since ``mIds`` is independent of ``quant_fc1``), then
    calls ``griddepcontrol_wait`` before emitting ``griddepcontrol_launch_dependents``
    and finishing, guaranteeing both ``quant_fc1`` and ``small_pack`` writes are
    visible once FC1 completes its ``griddepcontrol_wait``.
    """

    def __init__(
        self,
        num_experts: int,
        num_routes: int,
        *,
        use_pdl: bool = False,
        release_dependents: bool = False,
    ):
        self.num_experts = int(num_experts)
        self.num_routes = int(num_routes)
        self.max_slots = min(self.num_experts, self.num_routes)
        self.use_pdl = bool(use_pdl)
        self.release_dependents = bool(release_dependents)
        self.smem_bytes = small_route_pack_smem_bytes(self.num_experts, self.num_routes)
        if self.smem_bytes > SMEM_LIMIT_BYTES:
            raise ValueError(
                f"decode route packer requires {self.smem_bytes} B shared memory for "
                f"num_experts={self.num_experts}, num_routes={self.num_routes}, "
                f"exceeding SM120 limit {SMEM_LIMIT_BYTES} B"
            )

    def _get_shared_storage_cls(self):
        E = self.num_experts
        R = self.num_routes

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "ids": cute.struct.MemRange[cutlass.Int32, R],
            "counts": cute.struct.MemRange[cutlass.Int32, E],
            "expert_slot": cute.struct.MemRange[cutlass.Int32, E],
            "cursor": cute.struct.MemRange[cutlass.Int32, E],
            "num_active": cute.struct.MemRange[cutlass.Int32, 1],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mIds: cute.Tensor,  # [live_routes] i32
        mActiveExperts: cute.Tensor,  # [live_slots] i32
        mActiveCounts: cute.Tensor,  # [live_slots] i32
        mActiveRoutes: cute.Tensor,  # [live_slots, max_routes] i32
        live_routes: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mIds, mActiveExperts, mActiveCounts, mActiveRoutes, live_routes
        ).launch(
            grid=(1, 1, 1),
            block=[128, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIds: cute.Tensor,
        mActiveExperts: cute.Tensor,
        mActiveCounts: cute.Tensor,
        mActiveRoutes: cute.Tensor,
        live_routes: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        s_ids = storage.ids.get_tensor(cute.make_layout((self.num_routes,)))
        s_counts = storage.counts.get_tensor(cute.make_layout((self.num_experts,)))
        s_slot = storage.expert_slot.get_tensor(cute.make_layout((self.num_experts,)))
        s_cursor = storage.cursor.get_tensor(cute.make_layout((self.num_experts,)))
        s_num_active = storage.num_active.get_tensor(cute.make_layout((1,)))

        n_routes = cutlass.min(live_routes, Int32(self.num_routes))
        live_slots = cutlass.min(Int32(self.num_experts), n_routes)

        # Parallel load & clear (bounded by live_routes and live_slots)
        e_iters: cutlass.Constexpr = (self.num_experts + 127) // 128
        for it in cutlass.range_constexpr(e_iters):
            e = tid + Int32(it * 128)
            if e < Int32(self.num_experts):
                s_counts[e] = Int32(0)
                s_slot[e] = Int32(-1)
                s_cursor[e] = Int32(0)
        r_iters: cutlass.Constexpr = (self.num_routes + 127) // 128
        for it in cutlass.range_constexpr(r_iters):
            r = tid + Int32(it * 128)
            if r < n_routes:
                s_ids[r] = mIds[r]
        s_iters: cutlass.Constexpr = (self.max_slots + 127) // 128
        for it in cutlass.range_constexpr(s_iters):
            sl = tid + Int32(it * 128)
            if sl < live_slots:
                mActiveExperts[sl] = Int32(-1)
                mActiveCounts[sl] = Int32(0)
        cute.arch.barrier()

        # Thread 0 packs <= live_routes deterministically (zero atomics).
        if tid == Int32(0):
            n_act = Int32(0)
            r = Int32(0)
            while r < n_routes:
                e = s_ids[r]
                if e >= Int32(0) and e < Int32(self.num_experts):
                    sl = s_slot[e]
                    if sl < Int32(0):
                        sl = n_act
                        s_slot[e] = sl
                        mActiveExperts[sl] = e
                        n_act = n_act + Int32(1)
                    pos = s_cursor[e]
                    mActiveRoutes[sl, pos] = r
                    s_cursor[e] = pos + Int32(1)
                    s_counts[e] = pos + Int32(1)
                r = r + Int32(1)
            s_num_active[0] = n_act
        cute.arch.barrier()

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        n_act = s_num_active[0]
        for it in cutlass.range_constexpr(s_iters):
            sl = tid + Int32(it * 128)
            if sl < n_act:
                e = mActiveExperts[sl]
                mActiveCounts[sl] = s_counts[e]


class SituRouteSumKernel:
    """Deterministic FP32 reduction across top-K route outputs -> BF16 ``[M, H]``.

    Uses 16-byte ordered ``ld_global_v4_u32`` / ``st_global_v4_u32`` (8 BF16 elements
    per thread, 1024 BF16 per CTA) when ``hidden % 8 == 0``, with a 4-byte
    ``BF16x2`` fallback for non-multiple-of-8 even ``hidden``.
    """

    def __init__(
        self,
        hidden: int,
        top_k: int,
        num_experts: int,
        *,
        use_pdl: bool = False,
    ):
        if hidden % 2 != 0:
            raise ValueError("hidden must be even")
        self.hidden = int(hidden)
        self.top_k = int(top_k)
        self.num_experts = int(num_experts)
        self.use_pdl = bool(use_pdl)
        self.threads = 128
        self.use_v4 = (self.hidden % 8) == 0
        self.vecs_per_cta = 128  # 1024 BF16 elements/CTA (v4) or 256 BF16/CTA (u32)

    @cute.jit
    def __call__(
        self,
        mRouteOut: cute.Tensor,  # [M * top_k, H] bf16
        mIds: cute.Tensor,  # [M * top_k] i32
        mOut: cute.Tensor,  # [M, H] bf16
        stream: cuda.CUstream,
    ):
        m_rows = mOut.shape[0]
        if const_expr(self.use_v4):
            h_tiles = (self.hidden // 8 + self.vecs_per_cta - 1) // self.vecs_per_cta
        else:
            h_tiles = (self.hidden // 2 + self.vecs_per_cta - 1) // self.vecs_per_cta
        self.kernel(mRouteOut, mIds, mOut).launch(
            grid=(m_rows, h_tiles, 1),
            block=[self.threads, 1, 1],
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mRouteOut: cute.Tensor, mIds: cute.Tensor, mOut: cute.Tensor):
        tok = Int32(cute.arch.block_idx()[0])
        tile = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        base_route = tok * Int32(self.top_k)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if const_expr(self.use_v4):
            vec_col = tile * Int32(self.vecs_per_cta) + tid
            if vec_col < Int32(self.hidden // 8):
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                acc2 = Float32(0.0)
                acc3 = Float32(0.0)
                acc4 = Float32(0.0)
                acc5 = Float32(0.0)
                acc6 = Float32(0.0)
                acc7 = Float32(0.0)
                col_elem = Int64(vec_col) * Int64(8)
                for k in cutlass.range_constexpr(self.top_k):
                    r = base_route + Int32(k)
                    eid = mIds[r]
                    if eid >= Int32(0) and eid < Int32(self.num_experts):
                        ptr = get_ptr_as_int64(
                            mRouteOut,
                            Int64(r) * Int64(self.hidden) + col_elem,
                        )
                        w0, w1, w2, w3 = ld_global_v4_u32(ptr)
                        v0, v1 = _bf16x2_to_f32x2(w0)
                        v2, v3 = _bf16x2_to_f32x2(w1)
                        v4, v5 = _bf16x2_to_f32x2(w2)
                        v6, v7 = _bf16x2_to_f32x2(w3)
                        acc0 = acc0 + v0
                        acc1 = acc1 + v1
                        acc2 = acc2 + v2
                        acc3 = acc3 + v3
                        acc4 = acc4 + v4
                        acc5 = acc5 + v5
                        acc6 = acc6 + v6
                        acc7 = acc7 + v7
                out_ptr = get_ptr_as_int64(
                    mOut, Int64(tok) * Int64(self.hidden) + col_elem
                )
                st_global_v4_u32(
                    out_ptr,
                    pack_f32x2_to_bfloat2(acc0, acc1),
                    pack_f32x2_to_bfloat2(acc2, acc3),
                    pack_f32x2_to_bfloat2(acc4, acc5),
                    pack_f32x2_to_bfloat2(acc6, acc7),
                )
        else:
            pair_col = tile * Int32(self.vecs_per_cta) + tid
            if pair_col < Int32(self.hidden // 2):
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                for k in cutlass.range_constexpr(self.top_k):
                    r = base_route + Int32(k)
                    eid = mIds[r]
                    if eid >= Int32(0) and eid < Int32(self.num_experts):
                        ptr = get_ptr_as_int64(
                            mRouteOut,
                            Int64(r) * Int64(self.hidden) + Int64(pair_col) * Int64(2),
                        )
                        bf2 = ld_global_u32(ptr)
                        v0, v1 = _bf16x2_to_f32x2(bf2)
                        acc0 = acc0 + v0
                        acc1 = acc1 + v1
                out_ptr = get_ptr_as_int64(
                    mOut, Int64(tok) * Int64(self.hidden) + Int64(pair_col) * Int64(2)
                )
                st_global_u32(out_ptr, pack_f32x2_to_bfloat2(acc0, acc1))
