# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CuTeDSL kernels for single-launch fused PCIe RS + RMSNorm + MXFP8 AG.

Fuses four sequential TP/SP stages into one CUDA-graph-capturable launch:
  1. Reduce-scatter push across IPC-mapped peers (either bit-exact BF16 wire
     or opt-in register-level WHT-32 rotated MXFP8+UE8M0 wire at 1.94x fewer
     bytes).
  2. Per-CTA acquire/release system-scope barrier.
  3. Local FP32 reduction in fixed rank order + optional FP32 residual add +
     FP32 RMSNorm + bit-exact block-32 MXFP8+UE8M0 quantization (matching
     ``b12x._lib.quant.mxfp8_rows``) + immediate local output + 1.94x smaller
     MXFP8+UE8M0 All-Gather push to all peers.
  4. Second per-CTA barrier + peer MXFP8 receive with fused CUTLASS 128x4 MMA
     scale swizzling.

RS and AG staging occupy disjoint byte ranges inside each alternating IPC slot
so Phase 2 peer AG writes cannot race with peer Phase 2 RS reads, and two full
all-rank barriers separate consecutive reuses of either slot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    cvt_e8m0_to_f32,
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    graph_epoch_arrive_serialized,
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_global_v4_u32,
    pack_f32x2_to_bf16x2,
    st_relaxed_sys_global_v4_u32,
    sync_threads_after_u32,
    unpack_bf16x2,
)
from ._dcp_cute_common import _fence_acquire_sys
from ._twoshot_cute import (
    _FLAG_STRIDE,
    _GRAPH_BLOCKS_ARRIVED_OFFSET,
    _GRAPH_EPOCH_OFFSET,
    _MAX_BLOCKS,
    _MAX_RANKS,
    _SELF_COUNTER_BYTES,
    _fence_sc_sys,
    _ld_acquire_sys_u32,
    _ld_global_u32,
    _st_global_u32,
    _st_relaxed_sys_u32,
    _st_release_sys_u32,
)

SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8)
SUPPORTED_RS_WIRES = ("bf16", "mxfp8", "wht_mxfp8")
MAX_SMEM_ROW_ELEMS = 8192
_WARP_SIZE = 32
_DEFAULT_THREADS = 256


@dsl_user_op
def _ld_relaxed_sys_u32(address: Int64, *, loc=None, ip=None) -> Uint32:
    """System-coherent load for one IPC-staged packed scale word."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.sys.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def wht32_warp(val: Float32, lane: Int32) -> Float32:
    """In-register 32-point Walsh-Hadamard transform across one 32-lane warp.

    Computes ``y = H_32 @ x`` (unnormalized, so ``H_32 @ H_32 = 32 * I``).
    All 32 lanes must execute this helper uniformly.
    """
    x = val
    for shift in cutlass.range_constexpr(5):
        stride = 1 << shift
        partner = cute.arch.shuffle_sync_bfly(x, offset=stride)
        if (lane & Int32(stride)) == Int32(0):
            x = x + partner
        else:
            x = partner - x
    return x


@cute.jit
def _load_bf16_lane(row_base: Int64, col: Int32) -> Float32:
    """Load one BF16 element at ``col`` via a coalesced 32-bit pair load."""
    pair_addr = row_base + Int64(col & Int32(~1)) * Int64(2)
    packed = ld_global_nc_u32(pair_addr)
    lo, hi = unpack_bf16x2(packed)
    return hi if (col & Int32(1)) != Int32(0) else lo


@cute.jit
def _scale_mma_offset_u32(
    row: Int32,
    group_aligned4: Int32,
    k_tiles_4: Int32,
) -> Int64:
    """Byte offset into CUTLASS SM120 128x4 MMA swizzled UE8M0 scale tensor.

    ``group_aligned4`` must be a multiple of 4 so ``k4 == 0`` and the four
    consecutive scale bytes occupy one 4-byte aligned ``uint32`` slot.
    """
    row32 = row % Int32(32)
    row4 = (row // Int32(32)) % Int32(4)
    tile_m = row // Int32(128)
    tile_k = group_aligned4 // Int32(4)
    return (
        Int64(row32) * Int64(16)
        + Int64(row4) * Int64(4)
        + Int64(tile_m) * Int64(k_tiles_4) * Int64(512)
        + Int64(tile_k) * Int64(512)
    )


class _WireMxfp8RSAGLaunch:
    """Single-launch fused PCIe RS + Residual + RMSNorm + MXFP8 AG kernel."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        rs_wire: str,
        row_elems: int,
        has_residual: bool,
        write_residual_out: bool,
        write_scale_rows: bool,
        write_scale_mma: bool,
        zero_centered: bool,
        device_slot_selection: bool,
        slot_bias: int,
        threads: int = _DEFAULT_THREADS,
        pairwise: bool = False,
        release_dependents: bool = False,
    ) -> None:
        if world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"wire MXFP8 RSAG supports world sizes {SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if rs_wire not in SUPPORTED_RS_WIRES:
            raise ValueError(
                f"rs_wire must be one of {SUPPORTED_RS_WIRES}, got {rs_wire!r}"
            )
        if row_elems <= 0 or row_elems % 128 != 0 or row_elems > MAX_SMEM_ROW_ELEMS:
            raise ValueError(
                f"row_elems must be a multiple of 128 in [128, {MAX_SMEM_ROW_ELEMS}], got {row_elems}"
            )
        if pairwise and world_size != 4:
            raise ValueError("pairwise peer scheduling requires world_size == 4")
        if threads != _DEFAULT_THREADS:
            raise ValueError(f"threads must be {_DEFAULT_THREADS}, got {threads}")
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._rs_wire = str(rs_wire)
        self._row_elems = int(row_elems)
        self._groups_k = self._row_elems // 32
        self._k_tiles_4 = self._groups_k // 4
        self._has_residual = bool(has_residual)
        self._write_residual_out = bool(write_residual_out)
        self._write_scale_rows = bool(write_scale_rows)
        self._write_scale_mma = bool(write_scale_mma)
        self._zero_centered = bool(zero_centered)
        self._device_slot_selection = bool(device_slot_selection)
        self._slot_bias = int(slot_bias) & 1
        self._threads = int(threads)
        self._warps = self._threads // _WARP_SIZE
        self._pairwise = bool(pairwise)
        self._release_dependents = bool(release_dependents)

    @cute.jit
    def __call__(
        self,
        inp: cute.Pointer,
        residual: cute.Pointer,
        norm_weight: cute.Pointer,
        out_values: cute.Pointer,
        out_scale_rows: cute.Pointer,
        out_scale_mma: cute.Pointer,
        residual_out: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        eps: Float32,
        rs_shard_bytes: Int64,
        rs_sf_offset: Int64,
        rs_sf_shard_bytes: Int64,
        ag_offset: Int64,
        ag_shard_bytes: Int64,
        ag_sf_offset: Int64,
        ag_sf_shard_bytes: Int64,
        slot_bytes: Int64,
        shard_rows: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            inp,
            residual,
            norm_weight,
            out_values,
            out_scale_rows,
            out_scale_mma,
            residual_out,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            eps,
            rs_shard_bytes,
            rs_sf_offset,
            rs_sf_shard_bytes,
            ag_offset,
            ag_shard_bytes,
            ag_sf_offset,
            ag_sf_shard_bytes,
            slot_bytes,
            shard_rows,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            max_number_threads=(self._threads, 1, 1),
            min_blocks_per_mp=1,
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _select_address(
        self,
        pointers: Sequence[cute.Pointer],
        index: Int32,
    ) -> Int64:
        address = Int64(pointers[0].toint())
        if cutlass.const_expr(self._world_size == 2):
            if index == Int32(1):
                address = Int64(pointers[1].toint())
            return address
        if index < Int32(4):
            if index < Int32(2):
                address = Int64(pointers[0].toint())
                if index == Int32(1):
                    address = Int64(pointers[1].toint())
            else:
                address = Int64(pointers[2].toint())
                if index == Int32(3):
                    address = Int64(pointers[3].toint())
        else:
            if index < Int32(6):
                address = Int64(pointers[4].toint())
                if index == Int32(5):
                    address = Int64(pointers[5].toint())
            else:
                address = Int64(pointers[6].toint())
                if cutlass.const_expr(self._world_size == 8):
                    if index == Int32(7):
                        address = Int64(pointers[7].toint())
        return address

    @cute.jit
    def _peer_rank(self, local_rank: Int32, peer_index: Int32) -> Int32:
        if cutlass.const_expr(self._pairwise):
            return local_rank ^ peer_index
        return (local_rank + peer_index) % Int32(self._world_size)

    @cute.jit
    def _barrier(self, signals: Sequence[cute.Pointer], local_rank: Int32) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        _fence_sc_sys()
        cute.arch.barrier()
        if tidx < Int32(self._world_size):
            self_base = Int64(signals[self._rank].toint())
            self_counter_address = self_base + (
                Int64(bidx) * Int64(_MAX_RANKS) + Int64(tidx)
            ) * Int64(4)
            value = _ld_global_u32(self_counter_address) + Uint32(1)
            _st_global_u32(self_counter_address, value)

            flag_slot = Int64(value % Uint32(2))
            peer_base = self._select_address(signals, tidx)
            peer_flag_address = (
                peer_base
                + Int64(_SELF_COUNTER_BYTES)
                + (
                    (flag_slot * Int64(_MAX_BLOCKS) + Int64(bidx))
                    * Int64(_MAX_RANKS * _FLAG_STRIDE)
                    + Int64(local_rank) * Int64(_FLAG_STRIDE)
                )
                * Int64(4)
            )
            self_flag_address = (
                self_base
                + Int64(_SELF_COUNTER_BYTES)
                + (
                    (flag_slot * Int64(_MAX_BLOCKS) + Int64(bidx))
                    * Int64(_MAX_RANKS * _FLAG_STRIDE)
                    + Int64(tidx) * Int64(_FLAG_STRIDE)
                )
                * Int64(4)
            )
            _st_release_sys_u32(peer_flag_address, value)
            observed = _ld_acquire_sys_u32(self_flag_address)
            while observed != value:
                observed = _ld_acquire_sys_u32(self_flag_address)
        cute.arch.barrier()
        _fence_acquire_sys()

    @cute.jit
    def _push_rs_bf16(
        self,
        inp_base: Int64,
        staging: Sequence[cute.Pointer],
        staging_slot_offset: Int64,
        local_rank: Int32,
        rs_shard_bytes: Int64,
        shard_rows: Int32,
        row_begin: Int32,
        row_end: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        packs_per_row = Int32(self._row_elems // 8)
        row_bytes = Int64(self._row_elems) * Int64(2)
        peer_index = Int32(1)
        while peer_index < Int32(self._world_size):
            dst = self._peer_rank(local_rank, peer_index)
            dst_base = (
                self._select_address(staging, dst)
                + staging_slot_offset
                + Int64(local_rank) * rs_shard_bytes
            )
            src_shard_base = inp_base + Int64(dst) * Int64(shard_rows) * row_bytes
            row = row_begin
            while row < row_end:
                src_row = src_shard_base + Int64(row) * row_bytes
                dst_row = dst_base + Int64(row) * row_bytes
                pack = Int32(tidx)
                while pack < packs_per_row:
                    off = Int64(pack) * Int64(16)
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(src_row + off)
                    st_relaxed_sys_global_v4_u32(dst_row + off, w0, w1, w2, w3)
                    pack += Int32(self._threads)
                row += Int32(1)
            peer_index += Int32(1)

    @cute.jit
    def _push_rs_wht_mxfp8(
        self,
        inp_base: Int64,
        staging: Sequence[cute.Pointer],
        staging_slot_offset: Int64,
        local_rank: Int32,
        rs_shard_bytes: Int64,
        rs_sf_offset: Int64,
        rs_sf_shard_bytes: Int64,
        shard_rows: Int32,
        row_begin: Int32,
        row_end: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        warp = Int32(tidx) // Int32(_WARP_SIZE)
        lane = Int32(tidx) % Int32(_WARP_SIZE)
        base4 = (lane >> Int32(2)) << Int32(2)
        half_base = (lane >> Int32(4)) << Int32(4)
        half_idx = lane >> Int32(4)
        bf16_row_bytes = Int64(self._row_elems) * Int64(2)
        fp8_row_bytes = Int64(self._row_elems)
        sf_row_bytes = Int64(self._groups_k)

        peer_index = Int32(1)
        while peer_index < Int32(self._world_size):
            dst = self._peer_rank(local_rank, peer_index)
            dst_slot = self._select_address(staging, dst) + staging_slot_offset
            dst_val_shard = dst_slot + Int64(local_rank) * rs_shard_bytes
            dst_sf_shard = (
                dst_slot + rs_sf_offset + Int64(local_rank) * rs_sf_shard_bytes
            )
            src_shard_base = inp_base + Int64(dst) * Int64(shard_rows) * bf16_row_bytes

            row = row_begin
            while row < row_end:
                src_row = src_shard_base + Int64(row) * bf16_row_bytes
                dst_val_row = dst_val_shard + Int64(row) * fp8_row_bytes
                dst_sf_row = dst_sf_shard + Int64(row) * sf_row_bytes
                group_tile = warp
                while group_tile < Int32(self._k_tiles_4):
                    packed_sf = Uint32(0)
                    for j in cutlass.range_constexpr(4):
                        group = group_tile * Int32(4) + Int32(j)
                        col = group * Int32(32) + lane
                        x_val = _load_bf16_lane(src_row, col)
                        w_val = (
                            wht32_warp(x_val, lane)
                            if cutlass.const_expr(self._rs_wire == "wht_mxfp8")
                            else x_val
                        )

                        max_abs = fabs_f32(w_val)
                        for shift in cutlass.range_constexpr(5):
                            max_abs = fmax_f32(
                                max_abs,
                                cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                            )
                        _, scale_byte = pow2_ceil_ue8m0(
                            max_abs * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if max_abs == Float32(0.0):
                            scale_byte = Uint32(127)
                        inv_scale = ue8m0_to_output_scale(scale_byte)
                        scaled = w_val * inv_scale

                        f0 = cute.arch.shuffle_sync(scaled, base4)
                        f1 = cute.arch.shuffle_sync(scaled, base4 + Int32(1))
                        f2 = cute.arch.shuffle_sync(scaled, base4 + Int32(2))
                        f3 = cute.arch.shuffle_sync(scaled, base4 + Int32(3))
                        word = cvt_f32x4_to_e4m3x4(f0, f1, f2, f3)

                        p0 = cute.arch.shuffle_sync(word, half_base)
                        p1 = cute.arch.shuffle_sync(word, half_base + Int32(4))
                        p2 = cute.arch.shuffle_sync(word, half_base + Int32(8))
                        p3 = cute.arch.shuffle_sync(word, half_base + Int32(12))
                        if (lane & Int32(15)) == Int32(0):
                            st_relaxed_sys_global_v4_u32(
                                dst_val_row
                                + (Int64(group) * Int64(2) + Int64(half_idx))
                                * Int64(16),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                        packed_sf = packed_sf | (
                            (scale_byte & Uint32(0xFF)) << Uint32(j * 8)
                        )
                    if lane == Int32(0):
                        _st_relaxed_sys_u32(
                            dst_sf_row + Int64(group_tile) * Int64(4), packed_sf
                        )
                    group_tile += Int32(self._warps)
                row += Int32(1)
            peer_index += Int32(1)

    @cute.jit
    def _reduce_row_bf16_to_smem(
        self,
        inp_base: Int64,
        residual_base: Int64,
        residual_out_base: Int64,
        local_slot: Int64,
        rs_shard_bytes: Int64,
        local_rank: Int32,
        shard_rows: Int32,
        row: Int32,
        smem_row: cute.Tensor,
    ) -> Float32:
        tidx, _, _ = cute.arch.thread_idx()
        packs_per_row = Int32(self._row_elems // 8)
        row_bytes = Int64(self._row_elems) * Int64(2)
        global_row = local_rank * shard_rows + row
        local_in_row = inp_base + Int64(global_row) * row_bytes
        res_in_row = residual_base + Int64(row) * row_bytes
        res_out_row = residual_out_base + Int64(row) * row_bytes

        local_sq = Float32(0.0)
        pack = Int32(tidx)
        while pack < packs_per_row:
            off = Int64(pack) * Int64(16)
            w0, w1, w2, w3 = ld_global_nc_v4_u32(local_in_row + off)
            a0, a1 = unpack_bf16x2(w0)
            a2, a3 = unpack_bf16x2(w1)
            a4, a5 = unpack_bf16x2(w2)
            a6, a7 = unpack_bf16x2(w3)

            peer_index = Int32(1)
            while peer_index < Int32(self._world_size):
                src = self._peer_rank(local_rank, peer_index)
                peer_row = (
                    local_slot + Int64(src) * rs_shard_bytes + Int64(row) * row_bytes
                )
                pw0, pw1, pw2, pw3 = ld_relaxed_sys_global_v4_u32(peer_row + off)
                p0, p1 = unpack_bf16x2(pw0)
                p2, p3 = unpack_bf16x2(pw1)
                p4, p5 = unpack_bf16x2(pw2)
                p6, p7 = unpack_bf16x2(pw3)
                a0 = a0 + p0
                a1 = a1 + p1
                a2 = a2 + p2
                a3 = a3 + p3
                a4 = a4 + p4
                a5 = a5 + p5
                a6 = a6 + p6
                a7 = a7 + p7
                peer_index += Int32(1)

            if cutlass.const_expr(self._has_residual):
                rw0, rw1, rw2, rw3 = ld_global_nc_v4_u32(res_in_row + off)
                r0, r1 = unpack_bf16x2(rw0)
                r2, r3 = unpack_bf16x2(rw1)
                r4, r5 = unpack_bf16x2(rw2)
                r6, r7 = unpack_bf16x2(rw3)
                a0 = a0 + r0
                a1 = a1 + r1
                a2 = a2 + r2
                a3 = a3 + r3
                a4 = a4 + r4
                a5 = a5 + r5
                a6 = a6 + r6
                a7 = a7 + r7

            if cutlass.const_expr(self._write_residual_out):
                st_global_v4_u32(
                    res_out_row + off,
                    pack_f32x2_to_bf16x2(a0, a1),
                    pack_f32x2_to_bf16x2(a2, a3),
                    pack_f32x2_to_bf16x2(a4, a5),
                    pack_f32x2_to_bf16x2(a6, a7),
                )

            col0 = pack * Int32(8)
            smem_row[col0 + Int32(0)] = a0
            smem_row[col0 + Int32(1)] = a1
            smem_row[col0 + Int32(2)] = a2
            smem_row[col0 + Int32(3)] = a3
            smem_row[col0 + Int32(4)] = a4
            smem_row[col0 + Int32(5)] = a5
            smem_row[col0 + Int32(6)] = a6
            smem_row[col0 + Int32(7)] = a7

            local_sq = (
                local_sq
                + a0 * a0
                + a1 * a1
                + a2 * a2
                + a3 * a3
                + a4 * a4
                + a5 * a5
                + a6 * a6
                + a7 * a7
            )
            pack += Int32(self._threads)
        return local_sq

    @cute.jit
    def _reduce_row_wht_mxfp8_to_smem(
        self,
        inp_base: Int64,
        residual_base: Int64,
        residual_out_base: Int64,
        local_slot: Int64,
        rs_shard_bytes: Int64,
        rs_sf_offset: Int64,
        rs_sf_shard_bytes: Int64,
        local_rank: Int32,
        shard_rows: Int32,
        row: Int32,
        smem_row: cute.Tensor,
    ) -> Float32:
        tidx, _, _ = cute.arch.thread_idx()
        warp = Int32(tidx) // Int32(_WARP_SIZE)
        lane = Int32(tidx) % Int32(_WARP_SIZE)
        half_base = (lane >> Int32(4)) << Int32(4)
        word_in_half = (lane >> Int32(2)) & Int32(3)
        byte_in_word = lane & Int32(3)
        bf16_row_bytes = Int64(self._row_elems) * Int64(2)
        fp8_row_bytes = Int64(self._row_elems)
        sf_row_bytes = Int64(self._groups_k)

        global_row = local_rank * shard_rows + row
        local_in_row = inp_base + Int64(global_row) * bf16_row_bytes
        res_in_row = residual_base + Int64(row) * bf16_row_bytes
        res_out_row = residual_out_base + Int64(row) * bf16_row_bytes

        peer_sf_words = cute.make_rmem_tensor((8,), Uint32)
        local_sq = Float32(0.0)
        group_tile = warp
        while group_tile < Int32(self._k_tiles_4):
            # Load each remote peer's packed 4-group UE8M0 word once per tile.
            for peer_idx in cutlass.range_constexpr(1, self._world_size):
                src = self._peer_rank(local_rank, Int32(peer_idx))
                peer_sf_row = (
                    local_slot
                    + rs_sf_offset
                    + Int64(src) * rs_sf_shard_bytes
                    + Int64(row) * sf_row_bytes
                )
                sf_w = Uint32(0)
                if lane == Int32(0):
                    sf_w = _ld_relaxed_sys_u32(
                        peer_sf_row + Int64(group_tile) * Int64(4)
                    )
                peer_sf_words[peer_idx] = cute.arch.shuffle_sync(sf_w, Int32(0))

            for j in cutlass.range_constexpr(4):
                group = group_tile * Int32(4) + Int32(j)
                col = group * Int32(32) + lane
                local_x = _load_bf16_lane(local_in_row, col)
                acc_wht = (
                    wht32_warp(local_x, lane)
                    if cutlass.const_expr(self._rs_wire == "wht_mxfp8")
                    else local_x
                )

                for peer_idx in cutlass.range_constexpr(1, self._world_size):
                    src = self._peer_rank(local_rank, Int32(peer_idx))
                    peer_val_row = (
                        local_slot
                        + Int64(src) * rs_shard_bytes
                        + Int64(row) * fp8_row_bytes
                    )
                    sf_byte = (peer_sf_words[peer_idx] >> Uint32(j * 8)) & Uint32(0xFF)
                    peer_scale = cvt_e8m0_to_f32(sf_byte)

                    p0 = Uint32(0)
                    p1 = Uint32(0)
                    p2 = Uint32(0)
                    p3 = Uint32(0)
                    if (lane & Int32(15)) == Int32(0):
                        half_idx = lane >> Int32(4)
                        p0, p1, p2, p3 = ld_relaxed_sys_global_v4_u32(
                            peer_val_row
                            + (Int64(group) * Int64(2) + Int64(half_idx)) * Int64(16)
                        )
                    p0 = cute.arch.shuffle_sync(p0, half_base)
                    p1 = cute.arch.shuffle_sync(p1, half_base)
                    p2 = cute.arch.shuffle_sync(p2, half_base)
                    p3 = cute.arch.shuffle_sync(p3, half_base)
                    chosen_word = p0
                    if word_in_half == Int32(1):
                        chosen_word = p1
                    elif word_in_half == Int32(2):
                        chosen_word = p2
                    elif word_in_half == Int32(3):
                        chosen_word = p3
                    q0, q1, q2, q3 = cvt_e4m3x4_to_f32x4(chosen_word)
                    q_val = q0
                    if byte_in_word == Int32(1):
                        q_val = q1
                    elif byte_in_word == Int32(2):
                        q_val = q2
                    elif byte_in_word == Int32(3):
                        q_val = q3
                    acc_wht = acc_wht + q_val * peer_scale

                val = (
                    wht32_warp(acc_wht, lane) * Float32(1.0 / 32.0)
                    if cutlass.const_expr(self._rs_wire == "wht_mxfp8")
                    else acc_wht
                )
                if cutlass.const_expr(self._has_residual):
                    val = val + _load_bf16_lane(res_in_row, col)
                if cutlass.const_expr(self._write_residual_out):
                    partner_val = cute.arch.shuffle_sync(val, lane ^ Int32(1))
                    if (lane & Int32(1)) == Int32(0):
                        st_global_u32(
                            res_out_row + Int64(col) * Int64(2),
                            pack_f32x2_to_bf16x2(val, partner_val),
                        )
                smem_row[col] = val
                local_sq = local_sq + val * val
            group_tile += Int32(self._warps)
        return local_sq

    @cute.jit
    def _norm_quant_and_push_ag_row(
        self,
        smem_row: cute.Tensor,
        norm_weight_base: Int64,
        out_values_base: Int64,
        out_scale_rows_base: Int64,
        out_scale_mma_base: Int64,
        staging: Sequence[cute.Pointer],
        staging_slot_offset: Int64,
        ag_offset: Int64,
        ag_shard_bytes: Int64,
        ag_sf_offset: Int64,
        ag_sf_shard_bytes: Int64,
        local_rank: Int32,
        shard_rows: Int32,
        row: Int32,
        inv_rms: Float32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        warp = Int32(tidx) // Int32(_WARP_SIZE)
        lane = Int32(tidx) % Int32(_WARP_SIZE)
        subgroup = lane // Int32(4)
        lane8 = lane % Int32(4)
        half_lane0 = (lane >> Int32(4)) << Int32(4)
        pair_partner = lane ^ Int32(1)

        global_row = local_rank * shard_rows + row
        fp8_row_bytes = Int64(self._row_elems)
        sf_row_bytes = Int64(self._groups_k)
        out_val_row = out_values_base + Int64(global_row) * fp8_row_bytes
        out_sf_row = out_scale_rows_base + Int64(global_row) * sf_row_bytes
        group_tiles = Int32((self._groups_k + 7) // 8)

        tile = warp
        while tile < group_tiles:
            group_base = tile * Int32(8)
            group = group_base + subgroup
            in_bounds = group < Int32(self._groups_k)

            values = cute.make_rmem_tensor((8,), Float32)
            for elem in cutlass.range_constexpr(8):
                values[elem] = Float32(0.0)

            k0 = group * Int32(32) + lane8 * Int32(8)
            if in_bounds:
                w0, w1, w2, w3 = ld_global_nc_v4_u32(
                    norm_weight_base + Int64(k0) * Int64(2)
                )
                g0, g1 = unpack_bf16x2(w0)
                g2, g3 = unpack_bf16x2(w1)
                g4, g5 = unpack_bf16x2(w2)
                g6, g7 = unpack_bf16x2(w3)
                if cutlass.const_expr(self._zero_centered):
                    g0 = g0 + Float32(1.0)
                    g1 = g1 + Float32(1.0)
                    g2 = g2 + Float32(1.0)
                    g3 = g3 + Float32(1.0)
                    g4 = g4 + Float32(1.0)
                    g5 = g5 + Float32(1.0)
                    g6 = g6 + Float32(1.0)
                    g7 = g7 + Float32(1.0)
                values[0] = smem_row[k0 + Int32(0)] * inv_rms * g0
                values[1] = smem_row[k0 + Int32(1)] * inv_rms * g1
                values[2] = smem_row[k0 + Int32(2)] * inv_rms * g2
                values[3] = smem_row[k0 + Int32(3)] * inv_rms * g3
                values[4] = smem_row[k0 + Int32(4)] * inv_rms * g4
                values[5] = smem_row[k0 + Int32(5)] * inv_rms * g5
                values[6] = smem_row[k0 + Int32(6)] * inv_rms * g6
                values[7] = smem_row[k0 + Int32(7)] * inv_rms * g7

            # Warp-uniform subgroup max_abs reduction (exact match to mxfp8_rows.py).
            max_abs = fabs_f32(values[0])
            for elem in cutlass.range_constexpr(1, 8):
                max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
            for shift in cutlass.range_constexpr(2):
                max_abs = fmax_f32(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift)
                )

            _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
            if max_abs == Float32(0.0):
                scale_byte = Uint32(127)
            inv_scale = ue8m0_to_output_scale(scale_byte)
            q0 = cvt_f32x4_to_e4m3x4(
                values[0] * inv_scale,
                values[1] * inv_scale,
                values[2] * inv_scale,
                values[3] * inv_scale,
            )
            q1 = cvt_f32x4_to_e4m3x4(
                values[4] * inv_scale,
                values[5] * inv_scale,
                values[6] * inv_scale,
                values[7] * inv_scale,
            )

            # Local FP8 store (8 bytes per lane, coalesced 256 B/warp).
            if in_bounds:
                st_global_v2_u32(out_val_row + Int64(k0), q0, q1)

            # Pair adjacent lanes into 16-byte v4_u32 PCIe posted writes.
            q2 = cute.arch.shuffle_sync(q0, pair_partner)
            q3 = cute.arch.shuffle_sync(q1, pair_partner)

            # Pack 4 consecutive group scale bytes per half-warp (warp-uniform).
            sb0 = scale_byte & Uint32(0xFF)
            sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
            sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
            sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
            packed_sf = (
                sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
            )
            half_group0 = group_base + ((lane >> Int32(4)) << Int32(2))
            half_in_bounds = (half_group0 + Int32(3)) < Int32(self._groups_k)

            # Local UE8M0 scale stores (row-major + CUTLASS 128x4 MMA swizzled).
            if half_in_bounds and ((lane & Int32(15)) == Int32(0)):
                if cutlass.const_expr(self._write_scale_rows):
                    st_global_u32(out_sf_row + Int64(half_group0), packed_sf)
                if cutlass.const_expr(self._write_scale_mma):
                    mma_off = _scale_mma_offset_u32(
                        global_row, half_group0, Int32(self._k_tiles_4)
                    )
                    st_global_u32(out_scale_mma_base + mma_off, packed_sf)

            # Push MXFP8 values + UE8M0 scales to every peer AG staging slot.
            peer_index = Int32(1)
            while peer_index < Int32(self._world_size):
                dst = self._peer_rank(local_rank, peer_index)
                dst_slot = self._select_address(staging, dst) + staging_slot_offset
                if in_bounds and ((lane & Int32(1)) == Int32(0)):
                    dst_val_row = (
                        dst_slot
                        + ag_offset
                        + Int64(local_rank) * ag_shard_bytes
                        + Int64(row) * fp8_row_bytes
                    )
                    st_relaxed_sys_global_v4_u32(
                        dst_val_row + Int64(k0), q0, q1, q2, q3
                    )
                if half_in_bounds and ((lane & Int32(15)) == Int32(0)):
                    dst_sf_row = (
                        dst_slot
                        + ag_sf_offset
                        + Int64(local_rank) * ag_sf_shard_bytes
                        + Int64(row) * sf_row_bytes
                    )
                    _st_relaxed_sys_u32(dst_sf_row + Int64(half_group0), packed_sf)
                peer_index += Int32(1)

            tile += Int32(self._warps)

    @cute.kernel
    def kernel(
        self,
        inp: cute.Pointer,
        residual: cute.Pointer,
        norm_weight: cute.Pointer,
        out_values: cute.Pointer,
        out_scale_rows: cute.Pointer,
        out_scale_mma: cute.Pointer,
        residual_out: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        eps: Float32,
        rs_shard_bytes: Int64,
        rs_sf_offset: Int64,
        rs_sf_shard_bytes: Int64,
        ag_offset: Int64,
        ag_shard_bytes: Int64,
        ag_sf_offset: Int64,
        ag_sf_shard_bytes: Int64,
        slot_bytes: Int64,
        shard_rows: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = Int32(tidx) // Int32(_WARP_SIZE)
        lane = Int32(tidx) % Int32(_WARP_SIZE)
        local_rank = Int32(self._rank)

        allocator = cutlass.utils.SmemAllocator()
        smem_row = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self._row_elems,)),
            byte_alignment=16,
        )
        smem_warp_sq = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self._warps,)),
            byte_alignment=16,
        )

        # Row slice owned by this CTA (strictly matched across all peer ranks).
        rows_per_cta = (shard_rows + Int32(gdim) - Int32(1)) // Int32(gdim)
        row_begin = Int32(bidx) * rows_per_cta
        row_end = row_begin + rows_per_cta
        if row_end > shard_rows:
            row_end = shard_rows

        # Graph-safe 2-slot epoch selection (retire before Phase 1 push).
        staging_slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            self_signal = Int64(signals[self._rank].toint())
            generation = ld_relaxed_gpu_u32(self_signal + Int64(_GRAPH_EPOCH_OFFSET))
            generation = sync_threads_after_u32(generation)
            staging_slot_offset = (
                Int64((generation + Uint32(self._slot_bias)) % Uint32(2)) * slot_bytes
            )
            if Int32(tidx) == Int32(self._threads - 1):
                graph_epoch_arrive_serialized(
                    self_signal + Int64(_GRAPH_EPOCH_OFFSET),
                    self_signal + Int64(_GRAPH_BLOCKS_ARRIVED_OFFSET),
                    Uint32(gdim),
                )

        inp_base = Int64(inp.toint())
        residual_base = Int64(residual.toint())
        norm_weight_base = Int64(norm_weight.toint())
        out_values_base = Int64(out_values.toint())
        out_scale_rows_base = Int64(out_scale_rows.toint())
        out_scale_mma_base = Int64(out_scale_mma.toint())
        residual_out_base = Int64(residual_out.toint())
        local_slot = Int64(staging[self._rank].toint()) + staging_slot_offset

        # Phase 1: Push RS shards to remote peers.
        if cutlass.const_expr(self._rs_wire == "bf16"):
            self._push_rs_bf16(
                inp_base,
                staging,
                staging_slot_offset,
                local_rank,
                rs_shard_bytes,
                shard_rows,
                row_begin,
                row_end,
            )
        else:
            self._push_rs_wht_mxfp8(
                inp_base,
                staging,
                staging_slot_offset,
                local_rank,
                rs_shard_bytes,
                rs_sf_offset,
                rs_sf_shard_bytes,
                shard_rows,
                row_begin,
                row_end,
            )

        # Barrier 1: all peers' RS shards for this CTA's row slice have arrived.
        self._barrier(signals, local_rank)

        # Phase 2: Fused Local Reduce + Residual + RMSNorm + MXFP8 Quant + AG Push.
        row = row_begin
        while row < row_end:
            if cutlass.const_expr(self._rs_wire == "bf16"):
                local_sq = self._reduce_row_bf16_to_smem(
                    inp_base,
                    residual_base,
                    residual_out_base,
                    local_slot,
                    rs_shard_bytes,
                    local_rank,
                    shard_rows,
                    row,
                    smem_row,
                )
            else:
                local_sq = self._reduce_row_wht_mxfp8_to_smem(
                    inp_base,
                    residual_base,
                    residual_out_base,
                    local_slot,
                    rs_shard_bytes,
                    rs_sf_offset,
                    rs_sf_shard_bytes,
                    local_rank,
                    shard_rows,
                    row,
                    smem_row,
                )

            # Warp + CTA sum-of-squares reduction -> inv_rms.
            for shift in cutlass.range_constexpr(5):
                local_sq = local_sq + cute.arch.shuffle_sync_bfly(
                    local_sq, offset=1 << shift
                )
            if lane == Int32(0):
                smem_warp_sq[warp] = local_sq
            cute.arch.barrier()
            if warp == Int32(0):
                w_sq = smem_warp_sq[lane] if lane < Int32(self._warps) else Float32(0.0)
                for shift in cutlass.range_constexpr(3):
                    w_sq = w_sq + cute.arch.shuffle_sync_bfly(w_sq, offset=1 << shift)
                if lane == Int32(0):
                    mean_sq = w_sq * Float32(1.0 / float(self._row_elems))
                    smem_warp_sq[Int32(0)] = cute.math.rsqrt(mean_sq + eps)
            cute.arch.barrier()
            inv_rms = smem_warp_sq[Int32(0)]

            self._norm_quant_and_push_ag_row(
                smem_row,
                norm_weight_base,
                out_values_base,
                out_scale_rows_base,
                out_scale_mma_base,
                staging,
                staging_slot_offset,
                ag_offset,
                ag_shard_bytes,
                ag_sf_offset,
                ag_sf_shard_bytes,
                local_rank,
                shard_rows,
                row,
                inv_rms,
            )
            cute.arch.barrier()
            row += Int32(1)

        # Barrier 2: all peers' MXFP8 AG shards for this CTA's row slice have arrived.
        self._barrier(signals, local_rank)

        # Phase 3: Receive remote MXFP8 shards + write row-major & swizzled MMA scales.
        fp8_packs_per_row = Int32(self._row_elems // 16)
        fp8_row_bytes = Int64(self._row_elems)
        sf_row_bytes = Int64(self._groups_k)
        sf_words_per_row = Int32(self._k_tiles_4)

        peer_index = Int32(1)
        while peer_index < Int32(self._world_size):
            src = self._peer_rank(local_rank, peer_index)
            src_val_shard = local_slot + ag_offset + Int64(src) * ag_shard_bytes
            src_sf_shard = local_slot + ag_sf_offset + Int64(src) * ag_sf_shard_bytes
            row = row_begin
            while row < row_end:
                global_row = src * shard_rows + row
                src_val_row = src_val_shard + Int64(row) * fp8_row_bytes
                dst_val_row = out_values_base + Int64(global_row) * fp8_row_bytes
                pack = Int32(tidx)
                while pack < fp8_packs_per_row:
                    off = Int64(pack) * Int64(16)
                    q0, q1, q2, q3 = ld_relaxed_sys_global_v4_u32(src_val_row + off)
                    st_global_v4_u32(dst_val_row + off, q0, q1, q2, q3)
                    pack += Int32(self._threads)

                src_sf_row = src_sf_shard + Int64(row) * sf_row_bytes
                dst_sf_row = out_scale_rows_base + Int64(global_row) * sf_row_bytes
                sf_w = Int32(tidx)
                while sf_w < sf_words_per_row:
                    packed_sf = _ld_relaxed_sys_u32(src_sf_row + Int64(sf_w) * Int64(4))
                    if cutlass.const_expr(self._write_scale_rows):
                        st_global_u32(dst_sf_row + Int64(sf_w) * Int64(4), packed_sf)
                    if cutlass.const_expr(self._write_scale_mma):
                        mma_off = _scale_mma_offset_u32(
                            global_row, sf_w * Int32(4), Int32(self._k_tiles_4)
                        )
                        st_global_u32(out_scale_mma_base + mma_off, packed_sf)
                    sf_w += Int32(self._threads)
                row += Int32(1)
            peer_index += Int32(1)

        # Zero trailing padded rows of CUTLASS 128x4 scale_mma when M % 128 != 0
        # so preallocated graph-captured buffers stay deterministic across replays.
        if cutlass.const_expr(self._write_scale_mma):
            if Int32(bidx) == Int32(0):
                total_rows = shard_rows * Int32(self._world_size)
                padded_rows = ((total_rows + Int32(127)) // Int32(128)) * Int32(128)
                pad_row = total_rows
                while pad_row < padded_rows:
                    sf_w = Int32(tidx)
                    while sf_w < sf_words_per_row:
                        mma_off = _scale_mma_offset_u32(
                            pad_row, sf_w * Int32(4), Int32(self._k_tiles_4)
                        )
                        st_global_u32(out_scale_mma_base + mma_off, Uint32(0))
                        sf_w += Int32(self._threads)
                    pad_row += Int32(1)

        if cutlass.const_expr(self._release_dependents):
            cute.arch.griddepcontrol_launch_dependents()


def _resolve_device_index(device) -> int:
    if device is None:
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    if isinstance(device, int):
        return int(device)
    dev = torch.device(device)
    if dev.index is not None:
        return int(dev.index)
    if dev.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


@program_cache
def _compiled_wire_mxfp8_rsag(
    world_size: int,
    rank: int,
    rs_wire: str,
    row_elems: int,
    has_residual: bool,
    write_residual_out: bool,
    write_scale_rows: bool,
    write_scale_mma: bool,
    zero_centered: bool,
    device_slot_selection: bool,
    slot_bias: int,
    threads: int,
    pairwise: bool,
    release_dependents: bool,
    device_index: int,
) -> Callable:
    del device_index  # part of the process-local @program_cache key
    launch = _WireMxfp8RSAGLaunch(
        world_size=world_size,
        rank=rank,
        rs_wire=rs_wire,
        row_elems=row_elems,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        write_scale_rows=write_scale_rows,
        write_scale_mma=write_scale_mma,
        zero_centered=zero_centered,
        device_slot_selection=device_slot_selection,
        slot_bias=slot_bias,
        threads=threads,
        pairwise=pairwise,
        release_dependents=release_dependents,
    )
    cache_key = (
        int(world_size),
        int(rank),
        str(rs_wire),
        int(row_elems),
        bool(has_residual),
        bool(write_residual_out),
        bool(write_scale_rows),
        bool(write_scale_mma),
        bool(zero_centered),
        bool(device_slot_selection),
        int(slot_bias) & 1,
        int(threads),
        bool(pairwise),
        bool(release_dependents),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    spec = KernelCompileSpec.from_key(
        "comm.pcie_wire_mxfp8.rs_rmsnorm_mxfp8_ag",
        1,
        cache_key,
        labels=(
            "world_size",
            "rank",
            "rs_wire",
            "row_elems",
            "has_residual",
            "write_residual_out",
            "write_scale_rows",
            "write_scale_mma",
            "zero_centered",
            "device_slot_selection",
            "slot_bias",
            "threads",
            "pairwise",
            "release_dependents",
        ),
    )
    dummy_ptrs = (
        *(
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
            for _ in range(4)
        ),
        make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=4),
        *(
            make_ptr(cutlass.Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
            for _ in range(17)
        ),
    )
    return b12x_compile(
        launch,
        *dummy_ptrs,
        Float32(1e-6),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(1),
        current_cuda_stream(),
        compile_spec=spec,
    )


def get_wire_mxfp8_rsag_launcher(
    *,
    world_size: int,
    rank: int,
    rs_wire: str = "bf16",
    row_elems: int,
    has_residual: bool = False,
    write_residual_out: bool = False,
    write_scale_rows: bool = True,
    write_scale_mma: bool = True,
    zero_centered: bool = False,
    device_slot_selection: bool = False,
    slot_bias: int = 0,
    threads: int = _DEFAULT_THREADS,
    pairwise: bool = False,
    release_dependents: bool = False,
    device=None,
) -> Callable:
    """Compile or return the cached fused PCIe RS + RMSNorm + MXFP8 AG launcher."""
    device_index = _resolve_device_index(device)
    return _compiled_wire_mxfp8_rsag(
        int(world_size),
        int(rank),
        str(rs_wire),
        int(row_elems),
        bool(has_residual),
        bool(write_residual_out),
        bool(write_scale_rows),
        bool(write_scale_mma),
        bool(zero_centered),
        bool(device_slot_selection),
        int(slot_bias) & 1,
        int(threads),
        bool(pairwise),
        bool(release_dependents),
        device_index,
    )


def launch_wire_mxfp8_rsag(
    *,
    inp_ptr: int,
    residual_ptr: int,
    norm_weight_ptr: int,
    out_values_ptr: int,
    out_scale_rows_ptr: int,
    out_scale_mma_ptr: int,
    residual_out_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    world_size: int,
    rank: int,
    rs_wire: str,
    row_elems: int,
    eps: float,
    rs_shard_bytes: int,
    rs_sf_offset: int,
    rs_sf_shard_bytes: int,
    ag_offset: int,
    ag_shard_bytes: int,
    ag_sf_offset: int,
    ag_sf_shard_bytes: int,
    slot_bytes: int,
    shard_rows: int,
    grid_x: int,
    has_residual: bool = False,
    write_residual_out: bool = False,
    write_scale_rows: bool = True,
    write_scale_mma: bool = True,
    zero_centered: bool = False,
    device_slot_selection: bool = False,
    slot_bias: int = 0,
    threads: int = _DEFAULT_THREADS,
    pairwise: bool = False,
    release_dependents: bool = False,
    device=None,
    stream: cuda.CUstream | None = None,
) -> None:
    """Launch the compiled single-shot fused PCIe RS + RMSNorm + MXFP8 AG kernel."""
    if len(staging_ptrs) != 8 or len(signal_ptrs) != 8:
        raise ValueError("staging_ptrs and signal_ptrs must each have length 8")
    launcher = get_wire_mxfp8_rsag_launcher(
        world_size=world_size,
        rank=rank,
        rs_wire=rs_wire,
        row_elems=row_elems,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        write_scale_rows=write_scale_rows,
        write_scale_mma=write_scale_mma,
        zero_centered=zero_centered,
        device_slot_selection=device_slot_selection,
        slot_bias=slot_bias,
        threads=threads,
        pairwise=pairwise,
        release_dependents=release_dependents,
        device=device,
    )
    cuda_stream = current_cuda_stream() if stream is None else stream
    require_min_compute_sms(
        int(grid_x),
        device=device,
        stream=cuda_stream,
        owner="PCIe wire_mxfp8_rsag",
    )
    ptrs = [
        make_ptr(cutlass.Uint8, int(inp_ptr), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            cutlass.Uint8, int(residual_ptr), cute.AddressSpace.gmem, assumed_align=16
        ),
        make_ptr(
            cutlass.Uint8,
            int(norm_weight_ptr),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Uint8, int(out_values_ptr), cute.AddressSpace.gmem, assumed_align=16
        ),
        make_ptr(
            cutlass.Uint8,
            int(out_scale_rows_ptr),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Uint8,
            int(out_scale_mma_ptr),
            cute.AddressSpace.gmem,
            assumed_align=4,
        ),
        make_ptr(
            cutlass.Uint8,
            int(residual_out_ptr),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        *(
            make_ptr(cutlass.Uint8, int(p), cute.AddressSpace.gmem, assumed_align=16)
            for p in (*staging_ptrs, *signal_ptrs)
        ),
    ]
    launcher(
        *ptrs,
        Float32(eps),
        Int64(rs_shard_bytes),
        Int64(rs_sf_offset),
        Int64(rs_sf_shard_bytes),
        Int64(ag_offset),
        Int64(ag_shard_bytes),
        Int64(ag_sf_offset),
        Int64(ag_sf_shard_bytes),
        Int64(slot_bytes),
        Int32(shard_rows),
        Int32(grid_x),
        cuda_stream,
    )
