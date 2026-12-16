# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native CuTe DSL persistent SM120 in-place FFN megakernel (W4A8 MXFP4 + MXFP8 shared).

Fuses Phase 0 MXFP8 input quantization + Router GEMV + Exact Top-K + Lock-free
O(1) coalescing + Early Shared Expert MXFP8 (Gate/Up + SwiGLU + Down overlapped
with Router/Route) + Routed MXFP4 MoE (FC1 with dynamic wave-aligned split-K and
r1_parts=1 SMEM-direct SwiGLU + chunk-pipelined FC2) + deterministic slot-order
FP32 Top-K reduction + optional zero-fence Push-v2 PCIe AllReduce (1-shot M<=16,
2-shot M>=17, world_size in {1, 3, 4}) + optional fused Post-FFN mHC & RMSNorm
into a single persistent CuTe DSL kernel launch for M = 1..96 on both TP=4
(H=5120, N=576) and TP=3 (H=5120, N=768), Target (E=384, top_k=6) and DSpark
Draft (E=128, top_k=3).

Reads b12x native MXFP4 weights (n64-repacked for N=576; N256-packed for N=768)
with either dense or branchless predicated inline CSF scales (``csf_inline=True``)
and MXFP8 shared expert weights (scale_mma layout) in place with zero raw `.cu`
code and zero local stack spill.
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_i32,
    ld_shared_v4_f32,
    st_global_i32,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_f32,
)
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3
from b12x._lib.intrinsics.math import align_up, div_rn_f32, fabs_f32, fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_nc_v4_f32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u8,
    st_global_u32,
    st_global_v4_f32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import (
    bf16_mma_m16n8k16_f32,
    e2m1x8_to_qmma_e2m1x8,
    e2m1x8_to_qmma_e2m1x8_presplit,
    mxfp8_mma_m16n8k32_f32_e2m1_e4m3,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
)

from .persistent_layer._csf import CSF_INLINE_SUPPORTS_BRANCHLESS, make_csf_readers
from .persistent_layer._layout import (
    LAYER_HIDDEN,
    LAYER_MAX_ROWS,
    LAYER_SUPPORTED_INTERS,
    LAYER_SUPPORTED_MAX_ROWS,
    attach_compiled_meta,
    materialize_default_executor,
    require_persistent_min_compute_sms,
    resolve_cuda_device_index,
    resolve_layer_max_rows,
    resolve_persistent_sm_count,
    static_router_min_grid,
    validate_compiled_meta,
    validate_positions_tensor,
    validate_rank_and_world_size,
    validate_sh_dn_k_stride,
    validate_steering_inputs,
)
from .persistent_layer._intrinsics import (
    atom_add_acq_rel_gpu_i32,
    bf_round_f32,
    fast_rcp_f32,
    ld_acquire_gpu_u32,
    ld_global_ca_v4_u32,
    ld_global_ca_v8_u32,
    ld_global_cg_i32,
    ld_global_cg_i64,
    ld_global_cg_v4_f32,
    ld_global_cg_v4_u32,
    ld_global_cs_u32_ro,
    ld_global_cs_v4_u32_ro,
    ld_global_ef_v8_u32_ro,
    ld_global_nc_f32_ro,
    ld_relaxed_gpu_u32,
    mma_mxf8_mxf8_m16n8k32_imm,
    opt_barrier_i32x4,
    pack8_nonzero,
    pack_bf16x2_rn,
    pow2_ceil_ue8m0_and_inv,
    read_tid_x_barrier,
    red_global_add_v4_f32,
    spin_wait_ge_u32,
    st_global_cg_f32,
    st_global_cg_i32,
    st_global_cg_u32,
    st_global_cg_v4_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_relaxed_sys_v4_u32,
    st_release_gpu_u32,
    unpack_bf16x2_fast,
    warp_reduce_max_f32,
)
from .persistent_layer._push_v2 import (
    PUSH_V2_CHUNK_COLS,
    PUSH_V2_CHUNK_VECS,
    PUSH_V2_CHUNKS,
    PUSH_V2_CTRL_EPOCH_W0_OFF,
    PUSH_V2_CTRL_EPOCH_W1_OFF,
    PUSH_V2_SUPPORTED_WORLD_SIZES,
    PUSH_V2_TWO_SHOT_MIN_M,
    PUSH_V2_TWO_SHOT_W1_MIN_M,
    apply_post_mhc_v4,
    finalize_steer_coeffs,
    load_peer_bases,
    pack_peer_ptrs_tensor,
    pub_chunk_byte_off,
    push_v2_inbox_ctrl_offset,
    push_v2_inbox_nbytes,
    push_v2_poll_and_reduce_v4,
    push_v2_poll_s1_v4,
    push_v2_send_peers_v4,
    push_v2_slot_nbytes,
    push_v2_stage0_base_bytes,
    push_v2_stage1_base_bytes,
    reduce_and_store_chunk_ysq,
    run_post_norm_chunk,
    select_peer_base,
)

# -----------------------------------------------------------------------------
# Architecture & Problem Geometry Constants (TP=4: N=576, TP=3: N=768)
# -----------------------------------------------------------------------------

PERSISTENT_FFN_THREADS = 256
PERSISTENT_FFN_WARPS = 8
PERSISTENT_FFN_MAX_ROWS = LAYER_MAX_ROWS
PERSISTENT_FFN_SUPPORTED_MAX_ROWS = LAYER_SUPPORTED_MAX_ROWS
PERSISTENT_FFN_HIDDEN = LAYER_HIDDEN
PERSISTENT_FFN_HIDDEN_K128 = PERSISTENT_FFN_HIDDEN // 128  # 40
PERSISTENT_FFN_HIDDEN_K32 = PERSISTENT_FFN_HIDDEN // 32  # 160
PERSISTENT_FFN_INTER = 576
PERSISTENT_FFN_SUPPORTED_INTERS = LAYER_SUPPORTED_INTERS
PERSISTENT_FFN_MAX_TOPK = 6
PERSISTENT_FFN_SH_GU_SPLIT_K = 4
PERSISTENT_FFN_FC2_OUT_TILES = PERSISTENT_FFN_HIDDEN // 128  # 40
PERSISTENT_FFN_MAX_EXPERTS = 384

_INTER_SF_ROW_STRIDE = 128
_CTRL_WORDS = 24  # 23 resettable counters + 1 persistent epoch counter

_resolve_regime_max_rows = resolve_layer_max_rows


def _build_workspace_layout(
    intermediate: int = PERSISTENT_FFN_INTER,
    max_rows: int = 8,
) -> dict[str, tuple[int, int]]:
    intermediate = int(intermediate)
    max_rows = int(max_rows)
    if intermediate not in PERSISTENT_FFN_SUPPORTED_INTERS:
        raise ValueError(
            f"intermediate must be in {PERSISTENT_FFN_SUPPORTED_INTERS}, "
            f"got {intermediate}"
        )
    if max_rows not in PERSISTENT_FFN_SUPPORTED_MAX_ROWS:
        raise ValueError(
            f"max_rows must be in {PERSISTENT_FFN_SUPPORTED_MAX_ROWS}, got {max_rows}"
        )
    inter_half_tiles = intermediate // 64  # 9 or 12
    inter_k128_ceil = (intermediate + 127) // 128  # 5 or 6
    span = 8 if max_rows == 8 else 16
    tg_size = span
    max_tgs = (max_rows + tg_size - 1) // tg_size  # 1, 1, or 6
    max_pairs = max_rows * PERSISTENT_FFN_MAX_TOPK  # 48, 96, or 576
    max_entries = min(max_pairs, PERSISTENT_FFN_MAX_EXPERTS + max_pairs // span)
    sh_gu_tasks = inter_half_tiles * PERSISTENT_FFN_SH_GU_SPLIT_K * max_tgs
    # Keep max_rows=8 compact while sizing max_rows=16/96 for sk=2 up to ng=47 (47*inter_half_tiles*2).
    if max_rows == 8:
        if intermediate == 576:
            max_fc1_partial_slots = 512
        elif intermediate == 768:
            max_fc1_partial_slots = 640
        else:
            max_fc1_partial_slots = 960
        router_max_splits = 10
    elif max_rows == 16:
        max_fc1_partial_slots = 1728 if intermediate == 1152 else 1152
        router_max_splits = 10
    else:
        max_fc1_partial_slots = 1728 if intermediate == 1152 else 1152
        router_max_splits = 5

    layout: dict[str, tuple[int, int]] = {}
    cursor = 0

    def alloc(name: str, nbytes: int, align: int = 128) -> None:
        nonlocal cursor
        cursor = align_up(cursor, align)
        layout[name] = (cursor, nbytes)
        cursor += nbytes

    # Phase 0 quantized input views (128B aligned for 256-bit LDG)
    alloc("y_fp8_b12x", max_rows * PERSISTENT_FFN_HIDDEN_K128 * 32 * 4)
    alloc("y_fp8_ptx", max_rows * PERSISTENT_FFN_HIDDEN_K128 * 32 * 4)
    alloc("y_sf_u32", max_rows * PERSISTENT_FFN_HIDDEN_K128 * 4)

    # Phase 1A router partials, logits, arrival counters
    alloc("router_partials", 24 * router_max_splits * max_tgs * tg_size * 16 * 4)
    alloc("router_logits", max_rows * PERSISTENT_FFN_MAX_EXPERTS * 4)
    alloc("router_arrive", (24 * max_tgs + max_tgs + 2) * 4)

    # Lock-free O(1) coalescing table (supports M = 1..96, E = 128 or 384)
    alloc("ecount", PERSISTENT_FFN_MAX_EXPERTS * 4, align=128)
    alloc("table_routes", PERSISTENT_FFN_MAX_EXPERTS * max_rows * 4, align=128)
    alloc("entry_expert", max_entries * 4, align=16)
    alloc("entry_chunk", max_entries * 4, align=16)
    alloc("topk_w", max_pairs * 4, align=16)
    alloc("fc1_split_k", 4, align=16)
    alloc("total_fc1_tasks", 4, align=4)

    # Phase 1B shared expert gate/up -> SwiGLU -> MXFP8
    alloc("sh_gu_partials", sh_gu_tasks * 2 * tg_size * 64 * 4)
    alloc("sh_gu_arrive", inter_half_tiles * max_tgs * 4)
    alloc("sh_inter_fp8_ptx", max_rows * inter_k128_ceil * 32 * 4)
    alloc("sh_inter_sf", max_rows * _INTER_SF_ROW_STRIDE)

    # Phase 2/3 routed FC1 -> SwiGLU -> MXFP8 -> chunk-pipelined FC2
    alloc("fc1_partials", max_fc1_partial_slots * 2 * span * 64 * 4)
    alloc("fc1_tile_arrive", max_entries * inter_half_tiles * 4)
    alloc("expert_nt_done", max_entries * 4)
    alloc("entry_fc1_ready", max_entries * 4)
    alloc("inter_fp8_b12x", max_pairs * inter_k128_ceil * 32 * 4)
    alloc("inter_sf", max_pairs * _INTER_SF_ROW_STRIDE)

    # Phase 3 outputs -> Phase 4 chunk-pipelined J_XF (+ optional Post-FFN mHC)
    alloc("route_out", max_pairs * PERSISTENT_FFN_HIDDEN * 2)
    alloc("shared_out", max_rows * PERSISTENT_FFN_HIDDEN * 2)
    alloc("r2_chunk_done", PERSISTENT_FFN_FC2_OUT_TILES * 4, align=128)
    alloc("sh2_chunk_done", PERSISTENT_FFN_FC2_OUT_TILES * 4, align=128)
    alloc("ysq", max_rows * PERSISTENT_FFN_FC2_OUT_TILES * 4, align=128)
    alloc("steer_dot_chunks", max_rows * PERSISTENT_FFN_FC2_OUT_TILES * 4, align=128)
    alloc("steer_coeff", max_rows * 4, align=128)

    # Lock-free atomic control counters + persistent epoch word
    alloc("ctrl", _CTRL_WORDS * 4, align=128)

    total = align_up(cursor, 128)
    layout["total"] = (0, total)
    return layout


_WS_LAYOUTS: dict[tuple[int, int], dict[str, tuple[int, int]]] = {
    (n, mr): _build_workspace_layout(n, mr)
    for n in PERSISTENT_FFN_SUPPORTED_INTERS
    for mr in PERSISTENT_FFN_SUPPORTED_MAX_ROWS
}
_WS_LAYOUT = _WS_LAYOUTS[(PERSISTENT_FFN_INTER, 8)]
PERSISTENT_FFN_WORKSPACE_BYTES = _WS_LAYOUT["total"][1]


def persistent_ffn_workspace_layout(
    intermediate: int = PERSISTENT_FFN_INTER,
    max_rows: int = 8,
) -> dict[str, tuple[int, int]]:
    """Return a copy of the 128B-aligned workspace byte layout."""
    key = (int(intermediate), int(max_rows))
    if key not in _WS_LAYOUTS:
        raise ValueError(
            f"intermediate must be in {PERSISTENT_FFN_SUPPORTED_INTERS} and "
            f"max_rows in {PERSISTENT_FFN_SUPPORTED_MAX_ROWS}, got {key}"
        )
    return dict(_WS_LAYOUTS[key])


def persistent_ffn_workspace_nbytes(
    intermediate: int = PERSISTENT_FFN_INTER,
    max_rows: int = 8,
) -> int:
    """Return the exact minimum zero-initialized workspace size in bytes."""
    key = (int(intermediate), int(max_rows))
    if key not in _WS_LAYOUTS:
        raise ValueError(
            f"intermediate must be in {PERSISTENT_FFN_SUPPORTED_INTERS} and "
            f"max_rows in {PERSISTENT_FFN_SUPPORTED_MAX_ROWS}, got {key}"
        )
    return _WS_LAYOUTS[key]["total"][1]


# -----------------------------------------------------------------------------
# Local SM120 PTX Helpers specific to FFN tile loads
# -----------------------------------------------------------------------------


@dsl_user_op
def _ld_global_ef_v8_u32_ordered(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """256-bit streaming global load pinned before griddepcontrol.wait."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_ca_v2_u32(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_ca_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_ca_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_ca_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cs_u16_zext_u32_ro(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_u8_zext_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_bf16_to_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; ld.global.ca.b16 b, [$1]; cvt.f32.bf16 $0, b; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _swiglu_and_quant_64(
    gate_smem_base: Int32,
    up_smem_base: Int32,
    dst_fp8_base: Int64,
    dst_sf_base: Int64,
    half_tile: Int32,
    lane: Int32,
    swiglu_limit: Float32,
    *,
    b12x_order: cutlass.Constexpr,
    fast_rcp: cutlass.Constexpr = False,
):
    """Clamped SwiGLU + inline MXFP8 quant for 64 rows (2 K32 blocks)."""
    k128_slice = half_tile >> Int32(1)
    s_base = (half_tile & Int32(1)) * Int32(2)
    neg_limit = Float32(0.0) - swiglu_limit

    for sub in cutlass.range_constexpr(2):
        col = Int32(sub * 32) + lane
        col_bytes = col << Int32(2)
        g_raw = ld_shared_f32(gate_smem_base + col_bytes)
        u_raw = ld_shared_f32(up_smem_base + col_bytes)
        g_val = fmin_f32(g_raw, swiglu_limit)
        u_val = fmax_f32(fmin_f32(u_raw, swiglu_limit), neg_limit)
        if cutlass.const_expr(fast_rcp):
            act = (
                g_val
                * fast_rcp_f32(
                    Float32(1.0) + cute.math.exp(Float32(0.0) - g_val, fastmath=True)
                )
                * u_val
            )
        else:
            act = (
                div_rn_f32(
                    g_val,
                    Float32(1.0) + cute.math.exp(Float32(0.0) - g_val, fastmath=True),
                )
                * u_val
            )

        amax = warp_reduce_max_f32(fabs_f32(act))
        sf, inv_s = pow2_ceil_ue8m0_and_inv(amax * Float32(1.0 / 448.0))
        q0 = cvt_f32_to_e4m3(act * inv_s)
        q1 = cute.arch.shuffle_sync_down(q0, offset=1)
        q2 = cute.arch.shuffle_sync_down(q0, offset=2)
        q3 = cute.arch.shuffle_sync_down(q0, offset=3)
        s_idx = s_base + Int32(sub)
        if (lane & Int32(3)) == Int32(0):
            p4 = q0 | (q1 << Uint32(8)) | (q2 << Uint32(16)) | (q3 << Uint32(24))
            if cutlass.const_expr(b12x_order):
                c_dst = lane >> Int32(3)
                w_dst = (lane >> Int32(2)) & Int32(1)
                word_idx = (
                    (k128_slice * Int32(4) + c_dst) * Int32(8)
                    + s_idx * Int32(2)
                    + w_dst
                )
                st_global_u32(dst_fp8_base + Int64(word_idx) * Int64(4), p4)
            else:
                q_dst = (lane & Int32(15)) >> Int32(2)
                hi_dst = lane >> Int32(4)
                word_idx = (
                    (k128_slice * Int32(4) + q_dst) * Int32(8)
                    + s_idx * Int32(2)
                    + hi_dst
                )
                st_global_u32(dst_fp8_base + Int64(word_idx) * Int64(4), p4)
        if lane == Int32(0):
            st_global_u8(
                dst_sf_base + Int64(k128_slice * Int32(4) + s_idx),
                Uint8(sf),
            )


@cute.jit
def _swiglu_and_quant_32_gmem_clear(
    gate_gmem_ptr: Int64,
    up_gmem_ptr: Int64,
    dst_fp8_base: Int64,
    dst_sf_base: Int64,
    half_tile: Int32,
    sub: Int32,
    lane: Int32,
    swiglu_limit: Float32,
    *,
    b12x_order: cutlass.Constexpr = True,
):
    """Direct-register clamped SwiGLU + MXFP8 quant for 1 K32 block straight from FP32 hacc (clears in-place!)."""
    k128_slice = half_tile >> Int32(1)
    s_idx = (half_tile & Int32(1)) * Int32(2) + sub
    neg_limit = Float32(0.0) - swiglu_limit
    col_off = Int64((sub << Int32(5)) + lane) * Int64(4)
    g_ptr = gate_gmem_ptr + col_off
    u_ptr = up_gmem_ptr + col_off
    g_raw = ld_global_cg_f32(g_ptr)
    u_raw = ld_global_cg_f32(u_ptr)
    st_global_cg_f32(g_ptr, Float32(0.0))
    st_global_cg_f32(u_ptr, Float32(0.0))
    g_val = fmin_f32(g_raw, swiglu_limit)
    u_val = fmax_f32(fmin_f32(u_raw, swiglu_limit), neg_limit)
    act = (
        g_val
        * fast_rcp_f32(
            Float32(1.0) + cute.math.exp(Float32(0.0) - g_val, fastmath=True)
        )
        * u_val
    )
    amax = warp_reduce_max_f32(fabs_f32(act))
    sf, inv_s = pow2_ceil_ue8m0_and_inv(amax * Float32(1.0 / 448.0))
    q0 = cvt_f32_to_e4m3(act * inv_s)
    q1 = cute.arch.shuffle_sync_down(q0, offset=1)
    q2 = cute.arch.shuffle_sync_down(q0, offset=2)
    q3 = cute.arch.shuffle_sync_down(q0, offset=3)
    if (lane & Int32(3)) == Int32(0):
        p4 = q0 | (q1 << Uint32(8)) | (q2 << Uint32(16)) | (q3 << Uint32(24))
        if cutlass.const_expr(b12x_order):
            c_dst = lane >> Int32(3)
            w_dst = (lane >> Int32(2)) & Int32(1)
            word_idx = (
                (k128_slice * Int32(4) + c_dst) * Int32(8) + s_idx * Int32(2) + w_dst
            )
            st_global_u32(dst_fp8_base + Int64(word_idx) * Int64(4), p4)
        else:
            q_dst = (lane & Int32(15)) >> Int32(2)
            hi_dst = lane >> Int32(4)
            word_idx = (
                (k128_slice * Int32(4) + q_dst) * Int32(8) + s_idx * Int32(2) + hi_dst
            )
            st_global_u32(dst_fp8_base + Int64(word_idx) * Int64(4), p4)
    if lane == Int32(0):
        st_global_u8(
            dst_sf_base + Int64(k128_slice * Int32(4) + s_idx),
            Uint8(sf),
        )


# -----------------------------------------------------------------------------
# Main Native CuTe DSL Persistent FFN Megakernel (M = 1..96, TP=3 & TP=4)
# -----------------------------------------------------------------------------


@cute.jit
def _transpose_mma_16x8(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    lane: Int32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Transpose 16x8 MMA fragment into 4 contiguous rows per lane for 128-bit red.global.add.v4.f32."""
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


class W4A8PersistentFFNMegakernel:
    """In-place persistent SM120 FFN megakernel (M = 1..96) with optional Push-v2 & Post-mHC."""

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        *,
        hidden: int = PERSISTENT_FFN_HIDDEN,
        intermediate: int = PERSISTENT_FFN_INTER,
        max_rows: int = 8,
        ctas_per_sm: int = 2,
        sm_count: int | None = None,
        use_pdl: bool = True,
        score_func: str = "sqrtsoftplus",
        csf_inline: bool = False,
        world_size: int = 1,
        fuse_post_mhc: bool = False,
        two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
        inbox_max_rows: int | None = None,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        steer_enabled: bool = False,
    ):
        num_experts = int(num_experts)
        top_k = int(top_k)
        hidden = int(hidden)
        intermediate = int(intermediate)
        max_rows = int(max_rows)
        ctas_per_sm = int(ctas_per_sm)
        world_size = int(world_size)
        if (num_experts, top_k) not in ((384, 6), (128, 3)):
            raise ValueError(
                f"W4A8PersistentFFNMegakernel supports (384, 6) or (128, 3), "
                f"got ({num_experts}, {top_k})"
            )
        if (
            hidden != PERSISTENT_FFN_HIDDEN
            or intermediate not in PERSISTENT_FFN_SUPPORTED_INTERS
        ):
            raise ValueError(
                f"W4A8PersistentFFNMegakernel requires hidden=5120, "
                f"intermediate in {PERSISTENT_FFN_SUPPORTED_INTERS}, "
                f"got hidden={hidden}, intermediate={intermediate}"
            )
        if max_rows not in PERSISTENT_FFN_SUPPORTED_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in {PERSISTENT_FFN_SUPPORTED_MAX_ROWS}, got {max_rows}"
            )
        if ctas_per_sm not in (1, 2):
            raise ValueError(f"ctas_per_sm must be 1 or 2, got {ctas_per_sm}")
        if score_func not in ("sqrtsoftplus", "sigmoid"):
            raise ValueError(
                f"score_func must be 'sqrtsoftplus' or 'sigmoid', got {score_func!r}"
            )
        if world_size not in PUSH_V2_SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"world_size must be in {PUSH_V2_SUPPORTED_WORLD_SIZES}, got {world_size}"
            )

        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden = hidden
        self.intermediate = intermediate
        self.max_rows = max_rows
        self.span = 8 if max_rows == 8 else 16
        self.log2_span = 3 if self.span == 8 else 4
        self.tg_size = self.span
        self.max_tgs = (max_rows + self.tg_size - 1) // self.tg_size
        self.n64_repack = (intermediate % 128) != 0
        self.inter_half_tiles = intermediate // 64  # 9, 12, or 18
        self.inter_k32 = intermediate // 32  # 18, 24, or 36
        self.inter_k128_ceil = (intermediate + 127) // 128  # 5, 6, or 9
        self.inter_k128_h0 = (self.inter_k128_ceil + 1) // 2  # 3 (N=768) or 5 (N=1152)
        self.inter_k128_h1 = self.inter_k128_ceil - self.inter_k128_h0  # 3 or 4
        self.fc1_n256_tiles_per_proj = intermediate // 256
        self.fc1_n256_tiles_total = (2 * intermediate) // 256  # 6 (N=768) or 9 (N=1152)
        self.fc2_n256_tiles = hidden // 256  # 20

        self.world_size = world_size
        self.fuse_post_mhc = bool(fuse_post_mhc)
        self.steer_enabled = bool(steer_enabled)
        self.two_shot_w1_min = int(two_shot_w1_min)
        self.inbox_max_rows = int(
            max_rows if inbox_max_rows is None else inbox_max_rows
        )
        if self.inbox_max_rows < self.max_rows:
            raise ValueError(
                f"inbox_max_rows ({self.inbox_max_rows}) must be >= max_rows ({self.max_rows})"
            )
        self.full_tail = False
        self.gate_tasks_per_tg = 0
        self._ws_off_y_norm_bf16 = 0
        self._ws_off_mix_ready = 0
        self._ws_off_rs = 0
        self._ws_off_wob_chunk_done = 0
        self._ws_off_xa_chunk_done = 0
        self._ws_off_woa_group_ready = 0
        self._woa_group_ready_words = 0
        self.pub_slot_bytes = push_v2_slot_nbytes(self.inbox_max_rows, hidden)
        self.inbox_ctrl_off = push_v2_inbox_ctrl_offset(
            self.inbox_max_rows, world_size, hidden
        )

        ws_layout = _WS_LAYOUTS[(intermediate, max_rows)]
        self._ws_off_y_fp8_b12x = ws_layout["y_fp8_b12x"][0]
        self._ws_off_y_fp8_ptx = ws_layout["y_fp8_ptx"][0]
        self._ws_off_y_sf_u32 = ws_layout["y_sf_u32"][0]
        self._ws_off_router_partials = ws_layout["router_partials"][0]
        self._ws_off_router_logits = ws_layout["router_logits"][0]
        self._ws_off_router_arrive = ws_layout["router_arrive"][0]
        self._ws_off_ecount = ws_layout["ecount"][0]
        self._ws_off_table_routes = ws_layout["table_routes"][0]
        self._ws_off_entry_expert = ws_layout["entry_expert"][0]
        self._ws_off_entry_chunk = ws_layout["entry_chunk"][0]
        self._ws_off_topk_w = ws_layout["topk_w"][0]
        self._ws_off_fc1_split_k = ws_layout["fc1_split_k"][0]
        self._ws_off_total_fc1_tasks = ws_layout["total_fc1_tasks"][0]
        self._ws_off_sh_gu_partials = ws_layout["sh_gu_partials"][0]
        self._ws_off_sh_gu_arrive = ws_layout["sh_gu_arrive"][0]
        self._ws_off_sh_inter_fp8_ptx = ws_layout["sh_inter_fp8_ptx"][0]
        self._ws_off_sh_inter_sf = ws_layout["sh_inter_sf"][0]
        self._ws_off_fc1_partials = ws_layout["fc1_partials"][0]
        self._max_fc1_partial_slots = ws_layout["fc1_partials"][1] // (
            2 * self.span * 64 * 4
        )
        self._ws_off_fc1_tile_arrive = ws_layout["fc1_tile_arrive"][0]
        self._ws_off_expert_nt_done = ws_layout["expert_nt_done"][0]
        self._ws_off_entry_fc1_ready = ws_layout["entry_fc1_ready"][0]
        self._ws_off_inter_fp8_b12x = ws_layout["inter_fp8_b12x"][0]
        self._ws_off_inter_sf = ws_layout["inter_sf"][0]
        self._ws_off_route_out = ws_layout["route_out"][0]
        self._ws_off_shared_out = ws_layout["shared_out"][0]
        self._ws_off_r2_chunk_done = ws_layout["r2_chunk_done"][0]
        self._ws_off_sh2_chunk_done = ws_layout["sh2_chunk_done"][0]
        self._ws_off_ysq = ws_layout["ysq"][0]
        self._ws_off_steer_dot_chunks = ws_layout["steer_dot_chunks"][0]
        self._ws_off_steer_coeff = ws_layout["steer_coeff"][0]
        self._ws_off_ctrl = ws_layout["ctrl"][0]

        # Control counter offsets (0..22 reset on final CTA; 23 is persistent epoch)
        self._ws_off_p0_cursor = self._ws_off_ctrl + 0 * 4
        self._ws_off_phase0_arrive = self._ws_off_ctrl + 1 * 4
        self._ws_off_phase0_ready = self._ws_off_ctrl + 2 * 4
        self._ws_off_router_cursor = self._ws_off_ctrl + 3 * 4
        self._ws_off_route_tgs_done = self._ws_off_ctrl + 4 * 4
        self._ws_off_route_ready = self._ws_off_ctrl + 5 * 4
        self._ws_off_num_groups = self._ws_off_ctrl + 6 * 4
        self._ws_off_sh_gu_cursor = self._ws_off_ctrl + 7 * 4
        self._ws_off_sh_gu_tiles_done = self._ws_off_ctrl + 8 * 4
        self._ws_off_sh_gu_ready = self._ws_off_ctrl + 9 * 4
        self._ws_off_sh_dn_cursor = self._ws_off_ctrl + 10 * 4
        self._ws_off_sh2_all_done = self._ws_off_ctrl + 11 * 4
        self._ws_off_fc1_cursor = self._ws_off_ctrl + 12 * 4
        self._ws_off_fc1_all_done = self._ws_off_ctrl + 13 * 4
        self._ws_off_fc2_cursor = self._ws_off_ctrl + 14 * 4
        self._ws_off_xf_cursor = self._ws_off_ctrl + 15 * 4
        self._ws_off_xf_all_done = self._ws_off_ctrl + 16 * 4
        self._ws_off_pn_cursor = self._ws_off_ctrl + 17 * 4
        self._ws_off_cta_done_count = self._ws_off_ctrl + 18 * 4
        self._ws_off_sh_steer_ready = self._ws_off_ctrl + 19 * 4
        self._ws_off_epoch = self._ws_off_ctrl + 23 * 4

        self.ctas_per_sm = ctas_per_sm
        self.sm_count = resolve_persistent_sm_count(sm_count)
        self.grid_ctas = self.sm_count * ctas_per_sm
        self.use_pdl = bool(use_pdl)
        self.score_func = score_func
        self.csf_inline = bool(csf_inline)
        self.weight_pack = normalize_w4a8_weight_pack(weight_pack)
        self.canonical_presplit = (
            self.weight_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )

        self._init_ffn_only_smem_layout()

        if self.csf_inline:
            self.csf_w13_reader, self.csf_down_reader = make_csf_readers(
                num_experts, intermediate, hidden
            )
        else:
            self.csf_w13_reader = None
            self.csf_down_reader = None

        static_min_grid = static_router_min_grid(num_experts)

        self.router_n_blocks = num_experts // 16  # 24 or 8
        if max_rows == 96:
            self.router_split_k = 5
        elif max_rows == 8:
            self.router_split_k = 5 if num_experts == 384 else 10
        else:
            self.router_split_k = (
                10 if (num_experts == 128 or self.grid_ctas >= 280) else 5
            )
        if (
            (not self.full_tail)
            and self.max_tgs == 1
            and self.grid_ctas < static_min_grid
        ):
            # Wave-aligned low-SM router split-K: choose the largest valid divisor of
            # 10 (= 80 // 8 warps) whose static Router CTAs fit in <= 3/4 of the grid
            # (leaving room for concurrent Phase 0 + SH1 in a single wave while keeping
            # PDL w_router prefetch enabled).
            chosen_rsk = 1
            for cand in (10, 5, 2, 1):
                if cand > self.router_split_k:
                    continue
                r_tasks = self.router_n_blocks * cand
                if r_tasks < self.grid_ctas and r_tasks <= (self.grid_ctas * 3) // 4:
                    chosen_rsk = cand
                    break
            self.router_split_k = chosen_rsk

        self.sh_gu_split_k = PERSISTENT_FFN_SH_GU_SPLIT_K
        self.router_tasks_per_tg = self.router_n_blocks * self.router_split_k
        self.steps_per_router_warp = 80 // (self.router_split_k * PERSISTENT_FFN_WARPS)
        self.phase0_ctas_per_tok = 5
        self.vec_iters = num_experts // 128  # 3 or 1

        self.use_static_router_partition = (
            (not self.full_tail)
            and self.max_tgs == 1
            and self.grid_ctas > self.router_tasks_per_tg
        )
        self.use_cooperative_phase0_router = (
            (not self.full_tail)
            and (not self.use_static_router_partition)
            and self.grid_ctas < static_min_grid
        )
        self.use_low_sm_fc1_split_k = (
            not self.full_tail
        ) and self.grid_ctas < static_min_grid

    def _init_smem_meta_offsets(self, meta_off: int) -> None:
        self._smem_meta_off = meta_off
        self._smem_flag_off = meta_off + 0
        self._smem_task0_off = meta_off + 4
        self._smem_epoch_off = meta_off + 8
        self._smem_mlive_off = meta_off + 12
        self._smem_epoch_w1_off = meta_off + 16
        self._smem_batch_end_off = meta_off + 20
        self._smem_fc1_ready_off = meta_off + 24
        self._smem_tok_valid_off = meta_off + 32
        # Dedicated per-phase cursor broadcast words inside the 128 B metadata
        # block prevent inter-phase WAR/RAW hazards when a loop exits without a
        # trailing barrier before the next phase stores its initial cursor.
        self._smem_task_p0_off = meta_off + 48
        self._smem_task_rt_off = meta_off + 52
        self._smem_task_sh1_off = meta_off + 56
        self._smem_task_fc1_off = meta_off + 60
        self._smem_task_sh2_off = meta_off + 64
        self._smem_task_fc2_off = meta_off + 68
        self._smem_any_steered_off = meta_off + 72
        self._smem_steer_alpha_off = meta_off + 76
        self._smem_tok_steered_off = meta_off + 80
        self._smem_meta_end = meta_off + 128

    def _init_ffn_only_smem_layout(self) -> None:
        """Configure compact ffn_only SMEM keeping 2 CTAs/SM inside the 48 KiB carve-out.

        Layout (all offsets 128B aligned; total <= 11.1 KiB/CTA for max_rows=8 ->
        full 80+ KiB L1 cache per SM at 2 CTAs/SM):
          [0 .. union_bytes): Router / SH1 / SH2 / FC1 epilogue / Push-v2 union,
                              reused during FC1 K-loops for bulk 8-kb double-buffered
                              CSF slots (8 KiB).
          [union_bytes .. +128): scalar CTA metadata, batch bounds, tok_valid bitmask
          [union_bytes+128 .. +896): optional CSF column bounds (p0: 384 B, p1: 384 B)
          [union_bytes+896 .. +3200): optional FC2 CSF slots (disjoint from smem_base)
        """
        base_union = (
            4096 if self.max_rows == 8 else (8192 if self.max_rows == 16 else 16384)
        )
        self._smem_union_bytes = (
            max(base_union, 8192) if self.csf_inline else base_union
        )
        self._smem_fc1_csf_slots_off = 0
        self._init_smem_meta_offsets(self._smem_union_bytes)
        self._smem_csf_bounds_p0_off = self._smem_meta_end
        self._smem_csf_bounds_p1_off = self._smem_meta_end + 384
        # Keep FC2 CSF slots disjoint from smem_base [0..4096) because k_half == 0 writes
        # the FC2 k-reduction epilogue into smem_base before k_half == 1 finishes CSF decode.
        self._smem_fc2_csf_slots_off = self._smem_meta_end + 768
        self._smem_csf_slots_off = self._smem_fc2_csf_slots_off
        total_smem_bytes = (
            self._smem_fc2_csf_slots_off + max(2048, self.inter_k128_ceil * 256)
            if self.csf_inline
            else self._smem_meta_end
        )
        self.smem_total_words = total_smem_bytes // 4

    @cute.jit
    def _unpack_e2m1x8(self, word: Uint32) -> Tuple[Uint32, Uint32]:
        if cutlass.const_expr(self.canonical_presplit):
            return e2m1x8_to_qmma_e2m1x8_presplit(word)
        return e2m1x8_to_qmma_e2m1x8(word)

    @cute.jit
    def __call__(
        self,
        y_norm: cute.Pointer,
        w_router: cute.Pointer,
        correction_bias: cute.Pointer,
        vision_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        positions: cute.Pointer,
        w13_rp: cute.Pointer,
        w13_sfb: cute.Pointer,
        w2_rp: cute.Pointer,
        w2_sfb: cute.Pointer,
        sh_gu_vals: cute.Pointer,
        sh_gu_scale_mma: cute.Pointer,
        sh_dn_vals: cute.Pointer,
        sh_dn_scale_mma: cute.Pointer,
        ws: cute.Pointer,
        combined_out: cute.Pointer,
        peer_ptrs: cute.Pointer,
        pm_resid1: cute.Pointer,
        pm_ffn_post: cute.Pointer,
        pm_ffn_comb: cute.Pointer,
        pm_ffn_pre: cute.Pointer,
        pm_next_norm: cute.Pointer,
        pm_next_resid: cute.Pointer,
        pm_next_norm_out: cute.Pointer,
        pm_next_a_vals: cute.Pointer,
        pm_next_a_smma: cute.Pointer,
        steer_scale: cute.Pointer,
        steer_alpha: cute.Pointer,
        steer_dir: cute.Pointer,
        m_tokens: Int32,
        has_vision_bias: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        routed_scaling_factor: Float32,
        swiglu_limit: Float32,
        pm_norm_eps: Float32,
        pm_min_amax: Float32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((Int64(1) << Int64(50),))
        self.kernel(
            cute.make_tensor(y_norm, flat),
            cute.make_tensor(w_router, flat),
            cute.make_tensor(correction_bias, flat),
            cute.make_tensor(vision_correction_bias, flat),
            cute.make_tensor(image_mask, flat),
            cute.make_tensor(num_valid_tokens, flat),
            cute.make_tensor(positions, flat),
            cute.make_tensor(w13_rp, flat),
            cute.make_tensor(w13_sfb, flat),
            cute.make_tensor(w2_rp, flat),
            cute.make_tensor(w2_sfb, flat),
            cute.make_tensor(sh_gu_vals, flat),
            cute.make_tensor(sh_gu_scale_mma, flat),
            cute.make_tensor(sh_dn_vals, flat),
            cute.make_tensor(sh_dn_scale_mma, flat),
            cute.make_tensor(ws, flat),
            cute.make_tensor(combined_out, flat),
            cute.make_tensor(peer_ptrs, flat),
            cute.make_tensor(pm_resid1, flat),
            cute.make_tensor(pm_ffn_post, flat),
            cute.make_tensor(pm_ffn_comb, flat),
            cute.make_tensor(pm_ffn_pre, flat),
            cute.make_tensor(pm_next_norm, flat),
            cute.make_tensor(pm_next_resid, flat),
            cute.make_tensor(pm_next_norm_out, flat),
            cute.make_tensor(pm_next_a_vals, flat),
            cute.make_tensor(pm_next_a_smma, flat),
            cute.make_tensor(steer_scale, flat),
            cute.make_tensor(steer_alpha, flat),
            cute.make_tensor(steer_dir, flat),
            m_tokens,
            has_vision_bias,
            has_valid_tokens,
            positions_mode,
            sh_dn_k_stride,
            rank,
            pm_norm_is_bf16,
            pm_emit_mxfp8,
            pm_mma_tile_m_stride,
            routed_scaling_factor,
            swiglu_limit,
            pm_norm_eps,
            pm_min_amax,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=[PERSISTENT_FFN_THREADS, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _is_tok_valid(self, smem_tok_valid: Int32, tok: Int32) -> Int32:
        word = ld_shared_i32(smem_tok_valid + ((tok >> Int32(5)) << Int32(2))).to(
            Uint32
        )
        bit = (word >> (tok & Int32(31)).to(Uint32)) & Uint32(1)
        return bit.to(Int32)

    @cute.jit
    def _run_shared_down_tile(
        self,
        ws_base: Int64,
        sh_dn_vals_base: Int64,
        sh_dn_sfa_base: Int64,
        sh_dn_k_stride: Int32,
        smem_base: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        q: Int32,
        tg: Int32,
        ot: Int32,
        m_live: Int32,
        num_tgs: Int32,
        steer_scale: cute.Tensor,
        steer_dir: cute.Tensor,
    ):
        if cutlass.const_expr(self.full_tail):
            tid_sd = read_tid_x_barrier()
            warp = cute.arch.make_warp_uniform(tid_sd >> Int32(5))
            lane = tid_sd & Int32(31)
            g = lane >> Int32(2)
            q = lane & Int32(3)
        tg_first = tg * Int32(self.tg_size)
        tg_cnt = cutlass.min(Int32(self.tg_size), m_live - tg_first)
        if tg_cnt < Int32(0):
            tg_cnt = Int32(0)

        k_half = warp >> Int32(2)
        n32 = warp & Int32(3)
        two_tile = (
            Int32(1)
            if (cutlass.const_expr(self.tg_size == 16) and tg_cnt > Int32(8))
            else Int32(0)
        )
        tt = k_half if two_tile != Int32(0) else Int32(0)
        tok_local = tt * Int32(8) + g
        if tok_local >= tg_cnt:
            tok_local = tg_cnt - Int32(1) if tg_cnt > Int32(0) else Int32(0)
        act_tok = tg_first + tok_local

        a00 = Float32(0.0)
        a01 = Float32(0.0)
        a02 = Float32(0.0)
        a03 = Float32(0.0)
        a10 = Float32(0.0)
        a11 = Float32(0.0)
        a12 = Float32(0.0)
        a13 = Float32(0.0)

        if tg_cnt > Int32(0):
            row0_a = ot * Int32(128) + n32 * Int32(32) + g
            row0_b = row0_a + Int32(8)
            row1_a = row0_a + Int32(16)
            row1_b = row1_a + Int32(8)
            sf_row0 = row0_a + (lane & Int32(1)) * Int32(8)
            sf_row1 = row1_a + (lane & Int32(1)) * Int32(8)

            sf0_lane_off = (sf_row0 & Int32(31)) * Int32(4) + (
                (sf_row0 >> Int32(5)) & Int32(3)
            )
            sf1_lane_off = (sf_row1 & Int32(31)) * Int32(4) + (
                (sf_row1 >> Int32(5)) & Int32(3)
            )

            row0_a_ptr = (
                sh_dn_vals_base
                + Int64(row0_a) * Int64(sh_dn_k_stride)
                + Int64(q * Int32(4))
            )
            row0_b_ptr = (
                sh_dn_vals_base
                + Int64(row0_b) * Int64(sh_dn_k_stride)
                + Int64(q * Int32(4))
            )
            row1_a_ptr = (
                sh_dn_vals_base
                + Int64(row1_a) * Int64(sh_dn_k_stride)
                + Int64(q * Int32(4))
            )
            row1_b_ptr = (
                sh_dn_vals_base
                + Int64(row1_b) * Int64(sh_dn_k_stride)
                + Int64(q * Int32(4))
            )

            act_fp8_base = (
                ws_base
                + Int64(self._ws_off_sh_inter_fp8_ptx)
                + Int64(act_tok * Int32(self.inter_k128_ceil * 32) + q * Int32(8))
                * Int64(4)
            )
            act_sf_base = (
                ws_base
                + Int64(self._ws_off_sh_inter_sf)
                + Int64(act_tok * Int32(_INTER_SF_ROW_STRIDE))
            )
            sfa_ot_base = sh_dn_sfa_base + Int64(
                ot * Int32(self.inter_k128_ceil * 128)
            ) * Int64(4)

            if cutlass.const_expr(not self.n64_repack):
                _ld_sh_dn = (
                    _ld_global_ca_u32
                    if cutlass.const_expr(self.max_tgs > 1)
                    else ld_global_cs_u32_ro
                )
                stride_8 = Int64(sh_dn_k_stride) << Int64(3)
                sl_start = (
                    Int32(0)
                    if (two_tile != Int32(0) or k_half == Int32(0))
                    else Int32(self.inter_k128_h0)
                )
                sl_end = (
                    Int32(self.inter_k128_ceil)
                    if (two_tile != Int32(0) or k_half != Int32(0))
                    else Int32(self.inter_k128_h0)
                )
                for k128_sl in cutlass.range(sl_start, sl_end, unroll=1):
                    b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                        act_fp8_base + Int64(k128_sl) * Int64(32 * 4)
                    )
                    sfb = _ld_global_ca_u32(act_sf_base + Int64(k128_sl) * Int64(4))
                    sfa_sl = sfa_ot_base + Int64(k128_sl) * Int64(128 * 4)
                    sfa0 = _ld_sh_dn(sfa_sl + Int64(sf0_lane_off) * Int64(4))
                    sfa1 = _ld_sh_dn(sfa_sl + Int64(sf1_lane_off) * Int64(4))
                    k_sl_byte = Int64(k128_sl) * Int64(128)
                    b_pairs = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                    for s in cutlass.range_constexpr(4):
                        p_r0a = row0_a_ptr + k_sl_byte + Int64(s * 32)
                        p_r0b = p_r0a + stride_8
                        p_r1a = p_r0b + stride_8
                        p_r1b = p_r1a + stride_8
                        # Issue both row0 and row1 weight loads before MMA for 2x HBM MLP!
                        w0 = _ld_sh_dn(p_r0a)
                        w1 = _ld_sh_dn(p_r0b)
                        w2 = _ld_sh_dn(p_r0a + Int64(16))
                        w3 = _ld_sh_dn(p_r0b + Int64(16))
                        u0 = _ld_sh_dn(p_r1a)
                        u1 = _ld_sh_dn(p_r1b)
                        u2 = _ld_sh_dn(p_r1a + Int64(16))
                        u3 = _ld_sh_dn(p_r1b + Int64(16))
                        a00, a01, a02, a03 = mma_mxf8_mxf8_m16n8k32_imm(
                            a00,
                            a01,
                            a02,
                            a03,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs[s][0],
                            b_pairs[s][1],
                            sfa0,
                            sfb,
                            s,
                            s,
                        )
                        a10, a11, a12, a13 = mma_mxf8_mxf8_m16n8k32_imm(
                            a10,
                            a11,
                            a12,
                            a13,
                            u0,
                            u1,
                            u2,
                            u3,
                            b_pairs[s][0],
                            b_pairs[s][1],
                            sfa1,
                            sfb,
                            s,
                            s,
                        )
            else:
                # N=576: 18 K32 slices (slices 0..3 full 4 K32s + slice 4 has 2 K32s)
                if two_tile != Int32(0) or k_half == Int32(0):
                    sl_end_h0 = Int32(4) if two_tile != Int32(0) else Int32(2)
                    k128_sl = Int32(0)
                    while k128_sl < sl_end_h0:
                        b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                            act_fp8_base + Int64(k128_sl) * Int64(32 * 4)
                        )
                        sfb = _ld_global_ca_u32(act_sf_base + Int64(k128_sl) * Int64(4))
                        sfa_sl = sfa_ot_base + Int64(k128_sl) * Int64(128 * 4)
                        sfa0 = ld_global_cs_u32_ro(
                            sfa_sl + Int64(sf0_lane_off) * Int64(4)
                        )
                        sfa1 = ld_global_cs_u32_ro(
                            sfa_sl + Int64(sf1_lane_off) * Int64(4)
                        )
                        k_sl_byte = Int64(k128_sl) * Int64(128)
                        b_pairs = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                        for s in cutlass.range_constexpr(4):
                            k_byte = k_sl_byte + Int64(s * 32)
                            w0 = ld_global_cs_u32_ro(row0_a_ptr + k_byte)
                            w1 = ld_global_cs_u32_ro(row0_b_ptr + k_byte)
                            w2 = ld_global_cs_u32_ro(row0_a_ptr + k_byte + Int64(16))
                            w3 = ld_global_cs_u32_ro(row0_b_ptr + k_byte + Int64(16))
                            a00, a01, a02, a03 = mma_mxf8_mxf8_m16n8k32_imm(
                                a00,
                                a01,
                                a02,
                                a03,
                                w0,
                                w1,
                                w2,
                                w3,
                                b_pairs[s][0],
                                b_pairs[s][1],
                                sfa0,
                                sfb,
                                s,
                                s,
                            )
                            w0 = ld_global_cs_u32_ro(row1_a_ptr + k_byte)
                            w1 = ld_global_cs_u32_ro(row1_b_ptr + k_byte)
                            w2 = ld_global_cs_u32_ro(row1_a_ptr + k_byte + Int64(16))
                            w3 = ld_global_cs_u32_ro(row1_b_ptr + k_byte + Int64(16))
                            a10, a11, a12, a13 = mma_mxf8_mxf8_m16n8k32_imm(
                                a10,
                                a11,
                                a12,
                                a13,
                                w0,
                                w1,
                                w2,
                                w3,
                                b_pairs[s][0],
                                b_pairs[s][1],
                                sfa1,
                                sfb,
                                s,
                                s,
                            )
                        k128_sl = k128_sl + Int32(1)
                    if two_tile == Int32(0):
                        # k128_sl == 2, s == 0 (k32 == 8)
                        b0, b1 = _ld_global_ca_v2_u32(act_fp8_base + Int64(2 * 32 * 4))
                        sfb = _ld_global_ca_u32(act_sf_base + Int64(2 * 4))
                        sfa0 = ld_global_cs_u32_ro(
                            sfa_ot_base + Int64(2 * 128 + sf0_lane_off) * Int64(4)
                        )
                        sfa1 = ld_global_cs_u32_ro(
                            sfa_ot_base + Int64(2 * 128 + sf1_lane_off) * Int64(4)
                        )
                        k_byte = Int64(8 * 32)
                        w0 = ld_global_cs_u32_ro(row0_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row0_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row0_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row0_b_ptr + k_byte + Int64(16))
                        a00, a01, a02, a03 = mma_mxf8_mxf8_m16n8k32_imm(
                            a00, a01, a02, a03, w0, w1, w2, w3, b0, b1, sfa0, sfb, 0, 0
                        )
                        w0 = ld_global_cs_u32_ro(row1_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row1_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row1_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row1_b_ptr + k_byte + Int64(16))
                        a10, a11, a12, a13 = mma_mxf8_mxf8_m16n8k32_imm(
                            a10, a11, a12, a13, w0, w1, w2, w3, b0, b1, sfa1, sfb, 0, 0
                        )
                if two_tile == Int32(0) and k_half == Int32(1):
                    # k128_sl == 2, s in 1..3
                    b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                        act_fp8_base + Int64(2 * 32 * 4)
                    )
                    sfb = _ld_global_ca_u32(act_sf_base + Int64(2 * 4))
                    sfa0 = ld_global_cs_u32_ro(
                        sfa_ot_base + Int64(2 * 128 + sf0_lane_off) * Int64(4)
                    )
                    sfa1 = ld_global_cs_u32_ro(
                        sfa_ot_base + Int64(2 * 128 + sf1_lane_off) * Int64(4)
                    )
                    b_pairs2 = ((b2, b3), (b4, b5), (b6, b7))
                    for idx_s in cutlass.range_constexpr(3):
                        s = idx_s + 1
                        k_byte = Int64((8 + s) * 32)
                        w0 = ld_global_cs_u32_ro(row0_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row0_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row0_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row0_b_ptr + k_byte + Int64(16))
                        a00, a01, a02, a03 = mma_mxf8_mxf8_m16n8k32_imm(
                            a00,
                            a01,
                            a02,
                            a03,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs2[idx_s][0],
                            b_pairs2[idx_s][1],
                            sfa0,
                            sfb,
                            s,
                            s,
                        )
                        w0 = ld_global_cs_u32_ro(row1_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row1_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row1_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row1_b_ptr + k_byte + Int64(16))
                        a10, a11, a12, a13 = mma_mxf8_mxf8_m16n8k32_imm(
                            a10,
                            a11,
                            a12,
                            a13,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs2[idx_s][0],
                            b_pairs2[idx_s][1],
                            sfa1,
                            sfb,
                            s,
                            s,
                        )
                    # k128_sl == 3, s in 0..3
                    b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                        act_fp8_base + Int64(3 * 32 * 4)
                    )
                    sfb = _ld_global_ca_u32(act_sf_base + Int64(3 * 4))
                    sfa0 = ld_global_cs_u32_ro(
                        sfa_ot_base + Int64(3 * 128 + sf0_lane_off) * Int64(4)
                    )
                    sfa1 = ld_global_cs_u32_ro(
                        sfa_ot_base + Int64(3 * 128 + sf1_lane_off) * Int64(4)
                    )
                    b_pairs3 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                    for s in cutlass.range_constexpr(4):
                        k_byte = Int64((12 + s) * 32)
                        w0 = ld_global_cs_u32_ro(row0_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row0_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row0_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row0_b_ptr + k_byte + Int64(16))
                        a00, a01, a02, a03 = mma_mxf8_mxf8_m16n8k32_imm(
                            a00,
                            a01,
                            a02,
                            a03,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs3[s][0],
                            b_pairs3[s][1],
                            sfa0,
                            sfb,
                            s,
                            s,
                        )
                        w0 = ld_global_cs_u32_ro(row1_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row1_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row1_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row1_b_ptr + k_byte + Int64(16))
                        a10, a11, a12, a13 = mma_mxf8_mxf8_m16n8k32_imm(
                            a10,
                            a11,
                            a12,
                            a13,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs3[s][0],
                            b_pairs3[s][1],
                            sfa1,
                            sfb,
                            s,
                            s,
                        )
                if two_tile != Int32(0) or k_half == Int32(1):
                    # k128_sl == 4, s in 0..1 (k32 in 16..17)
                    b0, b1, b2, b3 = ld_global_ca_v4_u32(
                        act_fp8_base + Int64(4 * 32 * 4)
                    )
                    sfb = _ld_global_ca_u32(act_sf_base + Int64(4 * 4))
                    sfa0 = ld_global_cs_u32_ro(
                        sfa_ot_base + Int64(4 * 128 + sf0_lane_off) * Int64(4)
                    )
                    sfa1 = ld_global_cs_u32_ro(
                        sfa_ot_base + Int64(4 * 128 + sf1_lane_off) * Int64(4)
                    )
                    b_pairs4 = ((b0, b1), (b2, b3))
                    for s in cutlass.range_constexpr(2):
                        k_byte = Int64((16 + s) * 32)
                        w0 = ld_global_cs_u32_ro(row0_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row0_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row0_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row0_b_ptr + k_byte + Int64(16))
                        a00, a01, a02, a03 = mma_mxf8_mxf8_m16n8k32_imm(
                            a00,
                            a01,
                            a02,
                            a03,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs4[s][0],
                            b_pairs4[s][1],
                            sfa0,
                            sfb,
                            s,
                            s,
                        )
                        w0 = ld_global_cs_u32_ro(row1_a_ptr + k_byte)
                        w1 = ld_global_cs_u32_ro(row1_b_ptr + k_byte)
                        w2 = ld_global_cs_u32_ro(row1_a_ptr + k_byte + Int64(16))
                        w3 = ld_global_cs_u32_ro(row1_b_ptr + k_byte + Int64(16))
                        a10, a11, a12, a13 = mma_mxf8_mxf8_m16n8k32_imm(
                            a10,
                            a11,
                            a12,
                            a13,
                            w0,
                            w1,
                            w2,
                            w3,
                            b_pairs4[s][0],
                            b_pairs4[s][1],
                            sfa1,
                            sfb,
                            s,
                            s,
                        )

        v0, v1, v2, v3 = _transpose_mma_16x8(a00, a01, a02, a03, lane)
        u0, u1, u2, u3 = _transpose_mma_16x8(a10, a11, a12, a13, lane)
        tok_l = (
            (tt << Int32(3))
            + ((lane & Int32(3)) << Int32(1))
            + ((lane >> Int32(2)) & Int32(1))
        )
        row_q = (
            (n32 << Int32(5))
            + ((lane >> Int32(4)) << Int32(2))
            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        )
        if two_tile != Int32(0):
            if tok_l < tg_cnt:
                dst_sh = (
                    ws_base
                    + Int64(self._ws_off_shared_out)
                    + Int64(
                        (tg_first + tok_l) * Int32(PERSISTENT_FFN_HIDDEN)
                        + (ot << Int32(7))
                        + row_q
                    )
                    * Int64(2)
                )
                st_global_v2_u32(dst_sh, pack_bf16x2_rn(v0, v1), pack_bf16x2_rn(v2, v3))
                st_global_v2_u32(
                    dst_sh + Int64(32), pack_bf16x2_rn(u0, u1), pack_bf16x2_rn(u2, u3)
                )
            cute.arch.sync_threads()
        else:
            smem_kh_off = smem_base + (((n32 << Int32(5)) + lane) << Int32(5))
            if k_half == Int32(0):
                st_shared_v4_f32(smem_kh_off, v0, v1, v2, v3)
                st_shared_v4_f32(smem_kh_off + Int32(16), u0, u1, u2, u3)
            cute.arch.sync_threads()
            if k_half == Int32(1) and tok_l < tg_cnt:
                sv0, sv1, sv2, sv3 = ld_shared_v4_f32(smem_kh_off)
                su0, su1, su2, su3 = ld_shared_v4_f32(smem_kh_off + Int32(16))
                dst_sh = (
                    ws_base
                    + Int64(self._ws_off_shared_out)
                    + Int64(
                        (tg_first + tok_l) * Int32(PERSISTENT_FFN_HIDDEN)
                        + (ot << Int32(7))
                        + row_q
                    )
                    * Int64(2)
                )
                st_global_v2_u32(
                    dst_sh,
                    pack_bf16x2_rn(sv0 + v0, sv1 + v1),
                    pack_bf16x2_rn(sv2 + v2, sv3 + v3),
                )
                st_global_v2_u32(
                    dst_sh + Int64(32),
                    pack_bf16x2_rn(su0 + u0, su1 + u1),
                    pack_bf16x2_rn(su2 + u2, su3 + u3),
                )
            cute.arch.sync_threads()

        # Optional inline Point-2 shared-expert steering: 1-pass 16-subwarp
        # deterministic chunk dot reduction over shared_out[tg_first..tg_first+tg_cnt, ot].
        if cutlass.const_expr(self.steer_enabled):
            smem_any_steered_sd = smem_base + Int32(self._smem_any_steered_off)
            if ld_shared_i32(smem_any_steered_sd) != Int32(0):
                smem_tok_steered_sd = smem_base + Int32(self._smem_tok_steered_off)
                steer_dir_base_sd = get_ptr_as_int64(steer_dir, Int64(0))
                sub_st = tid >> Int32(4)
                vec_st = tid & Int32(15)
                col0_st = ot * Int32(PUSH_V2_CHUNK_COLS) + (vec_st << Int32(3))
                active_st = Int32(1) if sub_st < tg_cnt else Int32(0)
                tok_st = tg_first + sub_st
                steered_st = Int32(0)
                dot_st = Float32(0.0)
                if active_st != Int32(0):
                    steered_st = self._is_tok_valid(smem_tok_steered_sd, tok_st)
                    if steered_st != Int32(0):
                        d_ptr = steer_dir_base_sd + (col0_st.to(Int64) << Int64(2))
                        d0, d1, d2, d3 = ld_global_nc_v4_f32(d_ptr)
                        d4, d5, d6, d7 = ld_global_nc_v4_f32(d_ptr + Int64(16))
                        sh_off = (
                            tok_st.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN)
                            + col0_st.to(Int64)
                        ) << Int64(1)
                        u0, u1, u2, u3 = ld_global_ca_v4_u32(
                            ws_base + Int64(self._ws_off_shared_out) + sh_off
                        )
                        x0, x1 = unpack_bf16x2_fast(u0)
                        x2, x3 = unpack_bf16x2_fast(u1)
                        x4, x5 = unpack_bf16x2_fast(u2)
                        x6, x7 = unpack_bf16x2_fast(u3)
                        dot_st = ((x0 * d0 + x1 * d1) + (x2 * d2 + x3 * d3)) + (
                            (x4 * d4 + x5 * d5) + (x6 * d6 + x7 * d7)
                        )
                dot_st = dot_st + cute.arch.shuffle_sync_bfly(dot_st, offset=1)
                dot_st = dot_st + cute.arch.shuffle_sync_bfly(dot_st, offset=2)
                dot_st = dot_st + cute.arch.shuffle_sync_bfly(dot_st, offset=4)
                dot_st = dot_st + cute.arch.shuffle_sync_bfly(dot_st, offset=8)
                if (
                    active_st != Int32(0)
                    and steered_st != Int32(0)
                    and vec_st == Int32(0)
                ):
                    st_global_cg_f32(
                        ws_base
                        + Int64(self._ws_off_steer_dot_chunks)
                        + ((tok_st * Int32(PUSH_V2_CHUNKS) + ot).to(Int64) << Int64(2)),
                        dot_st,
                    )
                cute.arch.sync_threads()

        if tid == Int32(0):
            atom_add_acq_rel_gpu_i32(
                ws_base + Int64(self._ws_off_sh2_chunk_done) + Int64(ot) * Int64(4),
                Int32(1),
            )
            prev_sh2 = atom_add_acq_rel_gpu_i32(
                ws_base + Int64(self._ws_off_sh2_all_done), Int32(1)
            )
            if cutlass.const_expr(self.steer_enabled):
                if ld_shared_i32(
                    smem_base + Int32(self._smem_any_steered_off)
                ) != Int32(0):
                    st_shared_i32(
                        smem_base + Int32(self._smem_flag_off),
                        Int32(1)
                        if prev_sh2
                        == num_tgs * Int32(PERSISTENT_FFN_FC2_OUT_TILES) - Int32(1)
                        else Int32(0),
                    )
        if cutlass.const_expr(self.steer_enabled):
            if ld_shared_i32(smem_base + Int32(self._smem_any_steered_off)) != Int32(0):
                cute.arch.sync_threads()
                if ld_shared_i32(smem_base + Int32(self._smem_flag_off)) == Int32(1):
                    steer_scale_base_sd = get_ptr_as_int64(steer_scale, Int64(0))
                    finalize_steer_coeffs(
                        m_live,
                        tid,
                        PERSISTENT_FFN_THREADS,
                        smem_base + Int32(self._smem_steer_alpha_off),
                        smem_base + Int32(self._smem_tok_steered_off),
                        ws_base + Int64(self._ws_off_steer_dot_chunks),
                        steer_scale_base_sd,
                        ws_base + Int64(self._ws_off_steer_coeff),
                    )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_sh_steer_ready), Uint32(1)
                        )

    @cute.jit
    def _sum_local_chunk_vec(
        self,
        ws_base: Int64,
        smem_tok_valid: Int32,
        any_steered: Int32,
        smem_tok_steered: Int32,
        steer_dir_base: Int64,
        tok: Int32,
        col0: Int32,
    ) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
        """Deterministic slot-order FP32 Top-K sum + shared add for 8 BF16 columns."""
        p0 = Uint32(0)
        p1 = Uint32(0)
        p2 = Uint32(0)
        p3 = Uint32(0)
        if self._is_tok_valid(smem_tok_valid, tok) != Int32(0):
            out_off = (
                tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN) + col0.to(Int64)
            ) << Int64(1)
            su0, su1, su2, su3 = ld_global_cg_v4_u32(
                ws_base + Int64(self._ws_off_shared_out) + out_off
            )
            s0, s1 = unpack_bf16x2_fast(su0)
            s2, s3 = unpack_bf16x2_fast(su1)
            s4, s5 = unpack_bf16x2_fast(su2)
            s6, s7 = unpack_bf16x2_fast(su3)

            if cutlass.const_expr(self.steer_enabled):
                if any_steered != Int32(0) and self._is_tok_valid(
                    smem_tok_steered, tok
                ) != Int32(0):
                    coeff_t = ld_global_cg_f32(
                        ws_base
                        + Int64(self._ws_off_steer_coeff)
                        + (tok.to(Int64) << Int64(2))
                    )
                    d_ptr = steer_dir_base + (col0.to(Int64) << Int64(2))
                    d0, d1, d2, d3 = ld_global_nc_v4_f32(d_ptr)
                    d4, d5, d6, d7 = ld_global_nc_v4_f32(d_ptr + Int64(16))
                    s0 = bf_round_f32(s0 - coeff_t * d0)
                    s1 = bf_round_f32(s1 - coeff_t * d1)
                    s2 = bf_round_f32(s2 - coeff_t * d2)
                    s3 = bf_round_f32(s3 - coeff_t * d3)
                    s4 = bf_round_f32(s4 - coeff_t * d4)
                    s5 = bf_round_f32(s5 - coeff_t * d5)
                    s6 = bf_round_f32(s6 - coeff_t * d6)
                    s7 = bf_round_f32(s7 - coeff_t * d7)

            if cutlass.const_expr(self.full_tail):
                # FP32 yracc[tok, col0..col0+7] accumulated by coalesced 128-bit red4 in FC2;
                # read + clear in-place (3.5x less memory traffic than 6x BF16 route_out!).
                yr_ptr = (
                    ws_base
                    + Int64(self._ws_off_route_out)
                    + (
                        (tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN) + col0.to(Int64))
                        << Int64(2)
                    )
                )
                r0, r1, r2, r3 = ld_global_cg_v4_f32(yr_ptr)
                r4, r5, r6, r7 = ld_global_cg_v4_f32(yr_ptr + Int64(16))
                st_global_cg_v4_f32(
                    yr_ptr, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                )
                st_global_cg_v4_f32(
                    yr_ptr + Int64(16),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                s0 = s0 + r0
                s1 = s1 + r1
                s2 = s2 + r2
                s3 = s3 + r3
                s4 = s4 + r4
                s5 = s5 + r5
                s6 = s6 + r6
                s7 = s7 + r7
            else:
                route_base_tok = ws_base + Int64(self._ws_off_route_out)
                for k_i in cutlass.range_constexpr(self.top_k):
                    p_i = tok * Int32(self.top_k) + Int32(k_i)
                    r_off = (
                        p_i.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN) + col0.to(Int64)
                    ) << Int64(1)
                    ru0, ru1, ru2, ru3 = ld_global_cg_v4_u32(route_base_tok + r_off)
                    r0, r1 = unpack_bf16x2_fast(ru0)
                    r2, r3 = unpack_bf16x2_fast(ru1)
                    r4, r5 = unpack_bf16x2_fast(ru2)
                    r6, r7 = unpack_bf16x2_fast(ru3)
                    s0 = s0 + r0
                    s1 = s1 + r1
                    s2 = s2 + r2
                    s3 = s3 + r3
                    s4 = s4 + r4
                    s5 = s5 + r5
                    s6 = s6 + r6
                    s7 = s7 + r7

            p0 = pack_bf16x2_rn(s0, s1)
            p1 = pack_bf16x2_rn(s2, s3)
            p2 = pack_bf16x2_rn(s4, s5)
            p3 = pack_bf16x2_rn(s6, s7)
        return p0, p1, p2, p3

    @cute.jit
    def _run_xf_chunk(
        self,
        chunk_k: Int32,
        m_tokens: Int32,
        m_live: Int32,
        tid: Int32,
        rank: Int32,
        smem_epoch: Int32,
        ws_base: Int64,
        combined_out: cute.Tensor,
        smem_base: Int32,
        smem_tok_valid: Int32,
        peer_ptrs: cute.Tensor,
        pm_resid1: cute.Tensor,
        pm_ffn_post: cute.Tensor,
        pm_ffn_comb: cute.Tensor,
        pm_ffn_pre: cute.Tensor,
        pm_next_resid: cute.Tensor,
        pm_next_norm_out: cute.Tensor,
        steer_dir: cute.Tensor,
    ):
        """Execute chunk k (128 cols): local FFN sum + optional Push-v2 AllReduce + optional Post-mHC."""
        out_base = get_ptr_as_int64(combined_out, Int64(0))
        any_steered = Int32(0)
        smem_tok_steered = Int32(0)
        steer_dir_base = Int64(0)
        if cutlass.const_expr(self.steer_enabled):
            any_steered = ld_shared_i32(smem_base + Int32(self._smem_any_steered_off))
            smem_tok_steered = smem_base + Int32(self._smem_tok_steered_off)
            if any_steered != Int32(0):
                if tid == Int32(0):
                    spin_wait_ge_u32(
                        ws_base + Int64(self._ws_off_sh_steer_ready), Uint32(1)
                    )
                cute.arch.sync_threads()
                steer_dir_base = get_ptr_as_int64(steer_dir, Int64(0))
        pm_resid1_base = Int64(0)
        pm_ffn_post_base = Int64(0)
        pm_ffn_comb_base = Int64(0)
        pm_ffn_pre_base = Int64(0)
        pm_next_resid_base = Int64(0)
        pm_next_norm_out_base = Int64(0)
        if cutlass.const_expr(self.full_tail and self.fuse_post_mhc):
            if tid == Int32(0):
                spin_wait_ge_u32(ws_base + Int64(self._ws_off_mix_ready), Uint32(1))
            cute.arch.sync_threads()
        if cutlass.const_expr(self.fuse_post_mhc):
            pm_resid1_base = get_ptr_as_int64(pm_resid1, Int64(0))
            pm_ffn_post_base = get_ptr_as_int64(pm_ffn_post, Int64(0))
            pm_ffn_comb_base = get_ptr_as_int64(pm_ffn_comb, Int64(0))
            pm_ffn_pre_base = get_ptr_as_int64(pm_ffn_pre, Int64(0))
            pm_next_resid_base = get_ptr_as_int64(pm_next_resid, Int64(0))
            pm_next_norm_out_base = get_ptr_as_int64(pm_next_norm_out, Int64(0))
        nv_live = m_live * Int32(PUSH_V2_CHUNK_VECS)
        nv_total = m_tokens * Int32(PUSH_V2_CHUNK_VECS)
        vec = tid & Int32(15)
        col0 = chunk_k * Int32(PUSH_V2_CHUNK_COLS) + (vec << Int32(3))
        ysq_base = ws_base + Int64(self._ws_off_ysq)

        if cutlass.const_expr(self.world_size == 1):
            # Single-GPU direct path
            base = Int32(0)
            while base < nv_total:
                i = base + tid
                active = Int32(1) if i < nv_total else Int32(0)
                tok = i >> Int32(4)
                sq_y = Float32(0.0)
                if active != Int32(0):
                    o0 = Uint32(0)
                    o1 = Uint32(0)
                    o2 = Uint32(0)
                    o3 = Uint32(0)
                    if i < nv_live:
                        o0, o1, o2, o3 = self._sum_local_chunk_vec(
                            ws_base,
                            smem_tok_valid,
                            any_steered,
                            smem_tok_steered,
                            steer_dir_base,
                            tok,
                            col0,
                        )
                    out_off = (
                        tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN) + col0.to(Int64)
                    ) << Int64(1)
                    st_global_v4_u32(out_base + out_off, o0, o1, o2, o3)
                    if cutlass.const_expr(self.fuse_post_mhc):
                        sq_y = apply_post_mhc_v4(
                            tok,
                            col0,
                            o0,
                            o1,
                            o2,
                            o3,
                            pm_resid1_base,
                            pm_ffn_post_base,
                            pm_ffn_comb_base,
                            pm_ffn_pre_base,
                            pm_next_resid_base,
                            pm_next_norm_out_base,
                        )
                if cutlass.const_expr(self.fuse_post_mhc):
                    reduce_and_store_chunk_ysq(
                        tok, chunk_k, vec, active, sq_y, ysq_base
                    )
                base = base + Int32(PERSISTENT_FFN_THREADS)
        else:
            # Multi-GPU Push-v2 PCIe AllReduce (zero MEMBAR.SYS)
            peer_ptrs_base = get_ptr_as_int64(peer_ptrs, Int64(0))
            p0, p1, p2, p3 = load_peer_bases(peer_ptrs_base)
            epoch_bit = ld_shared_i32(smem_epoch) & Int32(1)
            self_base = select_peer_base(
                rank, p0, p1, p2, p3, world_size=self.world_size
            )
            epoch_base_bytes = push_v2_stage0_base_bytes(
                1,
                epoch_bit,
                Int32(0),
                world_size=self.world_size,
                slot_bytes=self.pub_slot_bytes,
            )
            tx_slot_bytes = push_v2_stage0_base_bytes(
                1,
                epoch_bit,
                rank,
                world_size=self.world_size,
                slot_bytes=self.pub_slot_bytes,
            )
            s1_slot_bytes = push_v2_stage1_base_bytes(
                1,
                epoch_bit,
                world_size=self.world_size,
                slot_bytes=self.pub_slot_bytes,
            )
            two_shot = (
                Int32(1)
                if (
                    cutlass.const_expr(
                        self.world_size > 2 and self.max_rows >= self.two_shot_w1_min
                    )
                    and m_tokens >= Int32(self.two_shot_w1_min)
                )
                else Int32(0)
            )
            owner = chunk_k % Int32(self.world_size)

            if two_shot != Int32(0) and rank != owner:
                # 2-shot non-owner: push all live vecs to owner, then poll s1 broadcast
                tx_owner_base = select_peer_base(
                    owner, p0, p1, p2, p3, world_size=self.world_size
                )
                base = Int32(0)
                while base < nv_live:
                    i = base + tid
                    if i < nv_live:
                        tok = i >> Int32(4)
                        vs0, vs1, vs2, vs3 = self._sum_local_chunk_vec(
                            ws_base,
                            smem_tok_valid,
                            any_steered,
                            smem_tok_steered,
                            steer_dir_base,
                            tok,
                            col0,
                        )
                        nz0, nz1, nz2, nz3 = pack8_nonzero(vs0, vs1, vs2, vs3)
                        poff = pub_chunk_byte_off(
                            tok, vec, chunk_k, self.inbox_max_rows
                        )
                        st_relaxed_sys_v4_u32(
                            tx_owner_base + tx_slot_bytes + poff, nz0, nz1, nz2, nz3
                        )
                    base = base + Int32(PERSISTENT_FFN_THREADS)

                base = Int32(0)
                while base < nv_live:
                    i = base + tid
                    active = Int32(1) if i < nv_live else Int32(0)
                    tok = i >> Int32(4)
                    sq_y = Float32(0.0)
                    if active != Int32(0):
                        poff = pub_chunk_byte_off(
                            tok, vec, chunk_k, self.inbox_max_rows
                        )
                        s0, s1, s2, s3 = push_v2_poll_s1_v4(
                            self_base + s1_slot_bytes + poff
                        )
                        out_off = (
                            tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN)
                            + col0.to(Int64)
                        ) << Int64(1)
                        st_global_v4_u32(out_base + out_off, s0, s1, s2, s3)
                        if cutlass.const_expr(self.fuse_post_mhc):
                            sq_y = apply_post_mhc_v4(
                                tok,
                                col0,
                                s0,
                                s1,
                                s2,
                                s3,
                                pm_resid1_base,
                                pm_ffn_post_base,
                                pm_ffn_comb_base,
                                pm_ffn_pre_base,
                                pm_next_resid_base,
                                pm_next_norm_out_base,
                            )
                    if cutlass.const_expr(self.fuse_post_mhc):
                        reduce_and_store_chunk_ysq(
                            tok, chunk_k, vec, active, sq_y, ysq_base
                        )
                    base = base + Int32(PERSISTENT_FFN_THREADS)
            elif two_shot != Int32(0):
                # 2-shot owner: poll all peers, reduce canonically, broadcast s1 to peers
                base = Int32(0)
                while base < nv_live:
                    i = base + tid
                    active = Int32(1) if i < nv_live else Int32(0)
                    tok = i >> Int32(4)
                    sq_y = Float32(0.0)
                    if active != Int32(0):
                        vs0, vs1, vs2, vs3 = self._sum_local_chunk_vec(
                            ws_base,
                            smem_tok_valid,
                            any_steered,
                            smem_tok_steered,
                            steer_dir_base,
                            tok,
                            col0,
                        )
                        poff = pub_chunk_byte_off(
                            tok, vec, chunk_k, self.inbox_max_rows
                        )
                        s0, s1, s2, s3 = push_v2_poll_and_reduce_v4(
                            vs0,
                            vs1,
                            vs2,
                            vs3,
                            rank,
                            self_base,
                            epoch_base_bytes,
                            poff,
                            world_size=self.world_size,
                            slot_bytes=self.pub_slot_bytes,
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
                            world_size=self.world_size,
                        )
                        out_off = (
                            tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN)
                            + col0.to(Int64)
                        ) << Int64(1)
                        st_global_v4_u32(out_base + out_off, s0, s1, s2, s3)
                        if cutlass.const_expr(self.fuse_post_mhc):
                            sq_y = apply_post_mhc_v4(
                                tok,
                                col0,
                                s0,
                                s1,
                                s2,
                                s3,
                                pm_resid1_base,
                                pm_ffn_post_base,
                                pm_ffn_comb_base,
                                pm_ffn_pre_base,
                                pm_next_resid_base,
                                pm_next_norm_out_base,
                            )
                    if cutlass.const_expr(self.fuse_post_mhc):
                        reduce_and_store_chunk_ysq(
                            tok, chunk_k, vec, active, sq_y, ysq_base
                        )
                    base = base + Int32(PERSISTENT_FFN_THREADS)
            else:
                # 1-shot Push-v2: register-direct when max_rows <= 16 (nv_live <= 256 == threads!),
                # SMEM-buffered when max_rows > 16.
                if cutlass.const_expr(self.max_rows <= 16):
                    i = tid
                    active = Int32(1) if i < nv_live else Int32(0)
                    tok = i >> Int32(4)
                    sq_y = Float32(0.0)
                    if active != Int32(0):
                        vs0, vs1, vs2, vs3 = self._sum_local_chunk_vec(
                            ws_base,
                            smem_tok_valid,
                            any_steered,
                            smem_tok_steered,
                            steer_dir_base,
                            tok,
                            col0,
                        )
                        nz0, nz1, nz2, nz3 = pack8_nonzero(vs0, vs1, vs2, vs3)
                        poff = pub_chunk_byte_off(
                            tok, vec, chunk_k, self.inbox_max_rows
                        )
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
                            tx_slot_bytes + poff,
                            world_size=self.world_size,
                        )
                        s0, s1, s2, s3 = push_v2_poll_and_reduce_v4(
                            vs0,
                            vs1,
                            vs2,
                            vs3,
                            rank,
                            self_base,
                            epoch_base_bytes,
                            poff,
                            world_size=self.world_size,
                            slot_bytes=self.pub_slot_bytes,
                        )
                        out_off = (
                            tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN)
                            + col0.to(Int64)
                        ) << Int64(1)
                        st_global_v4_u32(out_base + out_off, s0, s1, s2, s3)
                        if cutlass.const_expr(self.fuse_post_mhc):
                            sq_y = apply_post_mhc_v4(
                                tok,
                                col0,
                                s0,
                                s1,
                                s2,
                                s3,
                                pm_resid1_base,
                                pm_ffn_post_base,
                                pm_ffn_comb_base,
                                pm_ffn_pre_base,
                                pm_next_resid_base,
                                pm_next_norm_out_base,
                            )
                    if cutlass.const_expr(self.fuse_post_mhc):
                        reduce_and_store_chunk_ysq(
                            tok, chunk_k, vec, active, sq_y, ysq_base
                        )
                else:
                    bt_cap_vecs = self._smem_union_bytes // 16
                    chunk0 = Int32(0)
                    while chunk0 < nv_live:
                        chunk_end = cutlass.min(nv_live, chunk0 + Int32(bt_cap_vecs))
                        # Stage 1: push all to peers and cache self vector in SMEM
                        base = chunk0
                        while base < chunk_end:
                            i = base + tid
                            if i < chunk_end:
                                tok = i >> Int32(4)
                                vs0, vs1, vs2, vs3 = self._sum_local_chunk_vec(
                                    ws_base,
                                    smem_tok_valid,
                                    any_steered,
                                    smem_tok_steered,
                                    steer_dir_base,
                                    tok,
                                    col0,
                                )
                                st_shared_v4_u32(
                                    smem_base + ((i - chunk0) << Int32(4)),
                                    vs0,
                                    vs1,
                                    vs2,
                                    vs3,
                                )
                                nz0, nz1, nz2, nz3 = pack8_nonzero(vs0, vs1, vs2, vs3)
                                poff = pub_chunk_byte_off(
                                    tok, vec, chunk_k, self.inbox_max_rows
                                )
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
                                    tx_slot_bytes + poff,
                                    world_size=self.world_size,
                                )
                            base = base + Int32(PERSISTENT_FFN_THREADS)
                        # Stage 2: poll peers, clear local slots, reduce canonically
                        base = chunk0
                        while base < chunk_end:
                            i = base + tid
                            active = Int32(1) if i < chunk_end else Int32(0)
                            tok = i >> Int32(4)
                            sq_y = Float32(0.0)
                            if active != Int32(0):
                                vs0, vs1, vs2, vs3 = ld_shared_v4_u32(
                                    smem_base + ((i - chunk0) << Int32(4))
                                )
                                poff = pub_chunk_byte_off(
                                    tok, vec, chunk_k, self.inbox_max_rows
                                )
                                s0, s1, s2, s3 = push_v2_poll_and_reduce_v4(
                                    vs0,
                                    vs1,
                                    vs2,
                                    vs3,
                                    rank,
                                    self_base,
                                    epoch_base_bytes,
                                    poff,
                                    world_size=self.world_size,
                                    slot_bytes=self.pub_slot_bytes,
                                )
                                out_off = (
                                    tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN)
                                    + col0.to(Int64)
                                ) << Int64(1)
                                st_global_v4_u32(out_base + out_off, s0, s1, s2, s3)
                                if cutlass.const_expr(self.fuse_post_mhc):
                                    sq_y = apply_post_mhc_v4(
                                        tok,
                                        col0,
                                        s0,
                                        s1,
                                        s2,
                                        s3,
                                        pm_resid1_base,
                                        pm_ffn_post_base,
                                        pm_ffn_comb_base,
                                        pm_ffn_pre_base,
                                        pm_next_resid_base,
                                        pm_next_norm_out_base,
                                    )
                            if cutlass.const_expr(self.fuse_post_mhc):
                                reduce_and_store_chunk_ysq(
                                    tok, chunk_k, vec, active, sq_y, ysq_base
                                )
                            base = base + Int32(PERSISTENT_FFN_THREADS)
                        chunk0 = chunk_end

            # Tail padding rows [m_live .. m_tokens): zero out (no PCIe traffic!)
            base = nv_live
            while base < nv_total:
                i = base + tid
                active = Int32(1) if i < nv_total else Int32(0)
                tok = i >> Int32(4)
                sq_y = Float32(0.0)
                if active != Int32(0):
                    out_off = (
                        tok.to(Int64) * Int64(PERSISTENT_FFN_HIDDEN) + col0.to(Int64)
                    ) << Int64(1)
                    st_global_v4_u32(
                        out_base + out_off, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    )
                    if cutlass.const_expr(self.fuse_post_mhc):
                        sq_y = apply_post_mhc_v4(
                            tok,
                            col0,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            pm_resid1_base,
                            pm_ffn_post_base,
                            pm_ffn_comb_base,
                            pm_ffn_pre_base,
                            pm_next_resid_base,
                            pm_next_norm_out_base,
                        )
                if cutlass.const_expr(self.fuse_post_mhc):
                    reduce_and_store_chunk_ysq(
                        tok, chunk_k, vec, active, sq_y, ysq_base
                    )
                base = base + Int32(PERSISTENT_FFN_THREADS)

        if cutlass.const_expr(
            self.fuse_post_mhc or (self.world_size > 1 and self.max_rows > 16)
        ):
            cute.arch.sync_threads()
        if cutlass.const_expr(self.fuse_post_mhc):
            if tid == Int32(0):
                atom_add_acq_rel_gpu_i32(
                    ws_base + Int64(self._ws_off_xf_all_done), Int32(1)
                )

    @cute.kernel
    def kernel(
        self,
        y_norm: cute.Tensor,
        w_router: cute.Tensor,
        correction_bias: cute.Tensor,
        vision_correction_bias: cute.Tensor,
        image_mask: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        positions: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        sh_gu_vals: cute.Tensor,
        sh_gu_scale_mma: cute.Tensor,
        sh_dn_vals: cute.Tensor,
        sh_dn_scale_mma: cute.Tensor,
        ws: cute.Tensor,
        combined_out: cute.Tensor,
        peer_ptrs: cute.Tensor,
        pm_resid1: cute.Tensor,
        pm_ffn_post: cute.Tensor,
        pm_ffn_comb: cute.Tensor,
        pm_ffn_pre: cute.Tensor,
        pm_next_norm: cute.Tensor,
        pm_next_resid: cute.Tensor,
        pm_next_norm_out: cute.Tensor,
        pm_next_a_vals: cute.Tensor,
        pm_next_a_smma: cute.Tensor,
        steer_scale: cute.Tensor,
        steer_alpha: cute.Tensor,
        steer_dir: cute.Tensor,
        m_tokens: Int32,
        has_vision_bias: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        routed_scaling_factor: Float32,
        swiglu_limit: Float32,
        pm_norm_eps: Float32,
        pm_min_amax: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        bid = Int32(bidx)
        warp = cute.arch.make_warp_uniform(tid >> Int32(5))
        lane = tid & Int32(31)
        g = lane >> Int32(2)  # 0..7
        q = lane & Int32(3)  # 0..3

        ws_base = get_ptr_as_int64(ws, Int64(0))

        smem = (
            cutlass.memory.SmemAllocator()
            if hasattr(cutlass, "memory") and hasattr(cutlass.memory, "SmemAllocator")
            else cutlass.utils.SmemAllocator()
        )

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.smem_total_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_flag = smem_base + Int32(self._smem_flag_off)
        smem_task0 = smem_base + Int32(self._smem_task0_off)
        smem_epoch = smem_base + Int32(self._smem_epoch_off)
        smem_mlive = smem_base + Int32(self._smem_mlive_off)
        smem_tok_valid = smem_base + Int32(self._smem_tok_valid_off)
        smem_csf_bounds_p0 = smem_base + Int32(self._smem_csf_bounds_p0_off)
        smem_csf_bounds_p1 = smem_base + Int32(self._smem_csf_bounds_p1_off)
        smem_csf_slots = smem_base + Int32(self._smem_csf_slots_off)

        # PDL prologue: prefetch immutable w_router slice 0 for single-TG regimes
        pre_wa0 = Uint32(0)
        pre_wa1 = Uint32(0)
        pre_wa2 = Uint32(0)
        pre_wa3 = Uint32(0)
        pre_wa4 = Uint32(0)
        pre_wa5 = Uint32(0)
        pre_wa6 = Uint32(0)
        pre_wa7 = Uint32(0)
        pre_wb0 = Uint32(0)
        pre_wb1 = Uint32(0)
        pre_wb2 = Uint32(0)
        pre_wb3 = Uint32(0)
        pre_wb4 = Uint32(0)
        pre_wb5 = Uint32(0)
        pre_wb6 = Uint32(0)
        pre_wb7 = Uint32(0)
        if cutlass.const_expr(self.use_static_router_partition):
            if bid < Int32(self.router_tasks_per_tg):
                w_router_pre = get_ptr_as_int64(w_router, Int64(0))
                r_nt = bid // Int32(self.router_split_k)
                r_ks = bid % Int32(self.router_split_k)
                first_e0 = r_nt * Int32(16)
                r_cb = r_ks * Int32(80 // self.router_split_k) + warp * Int32(
                    self.steps_per_router_warp
                )
                k_off0 = r_cb * Int32(64) + q * Int32(16)
                (
                    pre_wa0,
                    pre_wa1,
                    pre_wa2,
                    pre_wa3,
                    pre_wa4,
                    pre_wa5,
                    pre_wa6,
                    pre_wa7,
                ) = _ld_global_ef_v8_u32_ordered(
                    w_router_pre
                    + (
                        Int64(first_e0 + g) * Int64(PERSISTENT_FFN_HIDDEN)
                        + Int64(k_off0)
                    )
                    * Int64(2)
                )
                (
                    pre_wb0,
                    pre_wb1,
                    pre_wb2,
                    pre_wb3,
                    pre_wb4,
                    pre_wb5,
                    pre_wb6,
                    pre_wb7,
                ) = _ld_global_ef_v8_u32_ordered(
                    w_router_pre
                    + (
                        Int64(first_e0 + g + Int32(8)) * Int64(PERSISTENT_FFN_HIDDEN)
                        + Int64(k_off0)
                    )
                    * Int64(2)
                )

        # Hoist only truly immutable peer_ptrs setup ahead of griddepcontrol_wait().
        # Mutable/dynamic reads (epoch, num_valid_tokens, positions) stay after
        # griddepcontrol_wait() to avoid stale-RO / RAW hazards against preceding
        # PDL producers.
        self_inbox_base = Int64(0)
        if cutlass.const_expr(self.world_size > 1):
            if tid == Int32(0):
                pp_base = get_ptr_as_int64(peer_ptrs, Int64(0))
                pb0, pb1, pb2, pb3 = load_peer_bases(pp_base)
                self_inbox_base = select_peer_base(
                    rank, pb0, pb1, pb2, pb3, world_size=self.world_size
                )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Load persistent epoch and mutable prologue metadata after PDL wait, then
        # publish all prologue SMEM state.
        if tid == Int32(0):
            if cutlass.const_expr(self.world_size > 1):
                ep_u = ld_relaxed_gpu_u32(
                    self_inbox_base
                    + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W1_OFF)
                )
            else:
                ep_u = ld_relaxed_gpu_u32(ws_base + Int64(self._ws_off_epoch))
            st_shared_i32(smem_epoch, ep_u.to(Int32))
            live_m = m_tokens
            if has_valid_tokens != Int32(0):
                nv_base = get_ptr_as_int64(num_valid_tokens, Int64(0))
                v_tok = ld_global_cg_i32(nv_base)
                if v_tok < Int32(0):
                    v_tok = Int32(0)
                if v_tok > m_tokens:
                    v_tok = m_tokens
                live_m = v_tok
            pos_base = get_ptr_as_int64(positions, Int64(0))
            steer_scale_base = Int64(0)
            s_alpha = Float32(0.0)
            if cutlass.const_expr(self.steer_enabled):
                steer_scale_base = get_ptr_as_int64(steer_scale, Int64(0))
                steer_alpha_base = get_ptr_as_int64(steer_alpha, Int64(0))
                s_alpha = ld_global_cg_f32(steer_alpha_base)
            m0 = Uint32(0)
            m1 = Uint32(0)
            m2 = Uint32(0)
            st0 = Uint32(0)
            st1 = Uint32(0)
            st2 = Uint32(0)
            any_st = Int32(0)
            tight_live = Int32(0)
            t_i = Int32(0)
            while t_i < live_m:
                ok = Int32(1)
                if positions_mode == Int32(1):
                    if ld_global_cg_i64(pos_base + (t_i.to(Int64) << Int64(3))) < Int64(
                        0
                    ):
                        ok = Int32(0)
                elif positions_mode == Int32(2):
                    if ld_global_cg_i32(pos_base + (t_i.to(Int64) << Int64(2))) < Int32(
                        0
                    ):
                        ok = Int32(0)
                if ok != Int32(0):
                    tight_live = t_i + Int32(1)
                    bit_v = Uint32(1) << (t_i & Int32(31)).to(Uint32)
                    w_idx = t_i >> Int32(5)
                    if w_idx == Int32(0):
                        m0 = m0 | bit_v
                    elif w_idx == Int32(1):
                        m1 = m1 | bit_v
                    else:
                        m2 = m2 | bit_v
                    if cutlass.const_expr(self.steer_enabled):
                        s_t = ld_global_cg_f32(
                            steer_scale_base + (t_i.to(Int64) << Int64(2))
                        )
                        if s_t != Float32(0.0):
                            any_st = Int32(1)
                            if w_idx == Int32(0):
                                st0 = st0 | bit_v
                            elif w_idx == Int32(1):
                                st1 = st1 | bit_v
                            else:
                                st2 = st2 | bit_v
                t_i = t_i + Int32(1)
            st_shared_i32(smem_tok_valid + Int32(0), m0.to(Int32))
            st_shared_i32(smem_tok_valid + Int32(4), m1.to(Int32))
            st_shared_i32(smem_tok_valid + Int32(8), m2.to(Int32))
            st_shared_i32(smem_mlive, tight_live)
            if cutlass.const_expr(self.steer_enabled):
                smem_any_steered = smem_base + Int32(self._smem_any_steered_off)
                smem_steer_alpha = smem_base + Int32(self._smem_steer_alpha_off)
                smem_tok_steered = smem_base + Int32(self._smem_tok_steered_off)
                st_shared_i32(smem_any_steered, any_st)
                st_shared_f32(smem_steer_alpha, s_alpha)
                st_shared_i32(smem_tok_steered + Int32(0), st0.to(Int32))
                st_shared_i32(smem_tok_steered + Int32(4), st1.to(Int32))
                st_shared_i32(smem_tok_steered + Int32(8), st2.to(Int32))
        cute.arch.sync_threads()

        self._run_ffn_body(
            tid,
            bid,
            warp,
            lane,
            g,
            q,
            ws_base,
            smem_base,
            smem_flag,
            smem_task0,
            smem_epoch,
            smem_mlive,
            smem_tok_valid,
            smem_csf_bounds_p0,
            smem_csf_bounds_p1,
            smem_csf_slots,
            pre_wa0,
            pre_wa1,
            pre_wa2,
            pre_wa3,
            pre_wa4,
            pre_wa5,
            pre_wa6,
            pre_wa7,
            pre_wb0,
            pre_wb1,
            pre_wb2,
            pre_wb3,
            pre_wb4,
            pre_wb5,
            pre_wb6,
            pre_wb7,
            y_norm,
            w_router,
            correction_bias,
            vision_correction_bias,
            image_mask,
            w13_rp,
            w13_sfb,
            w2_rp,
            w2_sfb,
            sh_gu_vals,
            sh_gu_scale_mma,
            sh_dn_vals,
            sh_dn_scale_mma,
            combined_out,
            peer_ptrs,
            pm_resid1,
            pm_ffn_post,
            pm_ffn_comb,
            pm_ffn_pre,
            pm_next_norm,
            pm_next_resid,
            pm_next_norm_out,
            pm_next_a_vals,
            pm_next_a_smma,
            steer_scale,
            steer_dir,
            m_tokens,
            has_vision_bias,
            sh_dn_k_stride,
            rank,
            pm_norm_is_bf16,
            pm_emit_mxfp8,
            pm_mma_tile_m_stride,
            routed_scaling_factor,
            swiglu_limit,
            pm_norm_eps,
            pm_min_amax,
        )
        self._final_cta_reset(
            tid,
            ws_base,
            smem_flag,
            smem_epoch,
            smem_epoch,
            peer_ptrs,
            rank,
            ctrl_reset_words=_CTRL_WORDS - 1,
        )

    @cute.jit
    def _run_ffn_body(
        self,
        tid: Int32,
        bid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        q: Int32,
        ws_base: Int64,
        smem_base: Int32,
        smem_flag: Int32,
        smem_task0: Int32,
        smem_epoch: Int32,
        smem_mlive: Int32,
        smem_tok_valid: Int32,
        smem_csf_bounds_p0: Int32,
        smem_csf_bounds_p1: Int32,
        smem_csf_slots: Int32,
        pre_wa0: Uint32,
        pre_wa1: Uint32,
        pre_wa2: Uint32,
        pre_wa3: Uint32,
        pre_wa4: Uint32,
        pre_wa5: Uint32,
        pre_wa6: Uint32,
        pre_wa7: Uint32,
        pre_wb0: Uint32,
        pre_wb1: Uint32,
        pre_wb2: Uint32,
        pre_wb3: Uint32,
        pre_wb4: Uint32,
        pre_wb5: Uint32,
        pre_wb6: Uint32,
        pre_wb7: Uint32,
        y_norm: cute.Tensor,
        w_router: cute.Tensor,
        correction_bias: cute.Tensor,
        vision_correction_bias: cute.Tensor,
        image_mask: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb: cute.Tensor,
        w2_rp: cute.Tensor,
        w2_sfb: cute.Tensor,
        sh_gu_vals: cute.Tensor,
        sh_gu_scale_mma: cute.Tensor,
        sh_dn_vals: cute.Tensor,
        sh_dn_scale_mma: cute.Tensor,
        combined_out: cute.Tensor,
        peer_ptrs: cute.Tensor,
        pm_resid1: cute.Tensor,
        pm_ffn_post: cute.Tensor,
        pm_ffn_comb: cute.Tensor,
        pm_ffn_pre: cute.Tensor,
        pm_next_norm: cute.Tensor,
        pm_next_resid: cute.Tensor,
        pm_next_norm_out: cute.Tensor,
        pm_next_a_vals: cute.Tensor,
        pm_next_a_smma: cute.Tensor,
        steer_scale: cute.Tensor,
        steer_dir: cute.Tensor,
        m_tokens: Int32,
        has_vision_bias: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        routed_scaling_factor: Float32,
        swiglu_limit: Float32,
        pm_norm_eps: Float32,
        pm_min_amax: Float32,
    ):
        # =====================================================================
        # PHASE 0 (Quantize y_norm) + PHASE 1A (Router GEMV & Lock-Free Route)
        # High-SM grids use a disjoint CTA partition for Phase 0 and Router;
        # low-SM grids run all CTAs cooperatively through Phase 0 then Router.
        # =====================================================================
        m_live_p0 = ld_shared_i32(smem_mlive)
        if cutlass.const_expr(self.use_cooperative_phase0_router):
            run_phase0_cta = Int32(1)
            is_router_cta = Int32(1)
        elif cutlass.const_expr(self.max_tgs == 1):
            is_router_cta = (
                Int32(1) if bid < Int32(self.router_tasks_per_tg) else Int32(0)
            )
            run_phase0_cta = Int32(1) - is_router_cta
        elif cutlass.const_expr(self.full_tail):
            # In full_tail, J_XNORM already finished -> all CTAs work-steal Router.
            run_phase0_cta = Int32(0)
            is_router_cta = Int32(1)
        else:
            # In ffn_only r96, assign 3/4 of CTAs to Router and 1/4 to Phase 0.
            is_router_cta = Int32(1) if (bid & Int32(3)) != Int32(0) else Int32(0)
            run_phase0_cta = Int32(1) - is_router_cta
        static_p0_ffn = (
            self.use_static_router_partition
            and (not self.use_low_sm_fc1_split_k)
            and (self.grid_ctas - self.router_tasks_per_tg)
            >= self.max_rows * self.phase0_ctas_per_tok
        )
        total_p0 = m_live_p0 * Int32(self.phase0_ctas_per_tok)
        if cutlass.const_expr(not self.full_tail):
            if total_p0 == Int32(0):
                if bid == Int32(0) and tid == Int32(0):
                    st_release_gpu_u32(
                        ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                    )
            else:
                if run_phase0_cta != Int32(0):
                    y_norm_p0 = get_ptr_as_int64(y_norm, Int64(0))
                    p0_idx = Int32(0)
                    run_p0_now = Int32(1)
                    if cutlass.const_expr(static_p0_ffn):
                        p0_idx = bid - Int32(self.router_tasks_per_tg)
                        if p0_idx < Int32(0) or p0_idx >= total_p0:
                            run_p0_now = Int32(0)
                    smem_task_p0 = smem_base + Int32(self._smem_task_p0_off)
                    while run_p0_now != Int32(0):
                        if cutlass.const_expr(not static_p0_ffn):
                            if tid == Int32(0):
                                t_p0 = total_p0
                                if ld_relaxed_gpu_u32(
                                    ws_base + Int64(self._ws_off_p0_cursor)
                                ) < total_p0.to(Uint32):
                                    t_p0 = atom_add_acq_rel_gpu_i32(
                                        ws_base + Int64(self._ws_off_p0_cursor),
                                        Int32(1),
                                    )
                                st_shared_i32(smem_task_p0, t_p0)
                            cute.arch.sync_threads()
                            p0_idx = ld_shared_i32(smem_task_p0)
                        if p0_idx >= total_p0:
                            run_p0_now = Int32(0)
                        else:
                            if cutlass.const_expr(static_p0_ffn):
                                run_p0_now = Int32(0)
                            m_idx = p0_idx // Int32(self.phase0_ctas_per_tok)
                            chunk = p0_idx % Int32(self.phase0_ctas_per_tok)
                            kb = chunk * Int32(8) + warp  # 0..39
                            tok_ok = self._is_tok_valid(smem_tok_valid, m_idx)
                            sf_packed = Uint32(0)
                            m_kb_base = (
                                m_idx * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb
                            ) * Int32(4)
                            for s in cutlass.range_constexpr(4):
                                yn = Float32(0.0)
                                if tok_ok != Int32(0):
                                    yn = _ld_global_bf16_to_f32(
                                        y_norm_p0
                                        + (
                                            Int64(m_idx) * Int64(PERSISTENT_FFN_HIDDEN)
                                            + Int64(kb * Int32(128) + Int32(s * 32))
                                            + Int64(lane)
                                        )
                                        * Int64(2)
                                    )
                                amax = warp_reduce_max_f32(fabs_f32(yn))
                                sf, inv_s = pow2_ceil_ue8m0_and_inv(
                                    amax * Float32(1.0 / 448.0)
                                )
                                sf_packed = sf_packed | (sf << Uint32(s * 8))
                                q0 = cvt_f32_to_e4m3(yn * inv_s)
                                q1 = cute.arch.shuffle_sync_down(q0, offset=1)
                                q2 = cute.arch.shuffle_sync_down(q0, offset=2)
                                q3 = cute.arch.shuffle_sync_down(q0, offset=3)
                                if (lane & Int32(3)) == Int32(0):
                                    p4 = (
                                        q0
                                        | (q1 << Uint32(8))
                                        | (q2 << Uint32(16))
                                        | (q3 << Uint32(24))
                                    )
                                    if cutlass.const_expr(not self.canonical_presplit):
                                        c_dst = lane >> Int32(3)
                                        w_dst = (lane >> Int32(2)) & Int32(1)
                                        b12x_word = (
                                            (m_kb_base + c_dst) * Int32(8)
                                            + Int32(s * 2)
                                            + w_dst
                                        )
                                        st_global_u32(
                                            ws_base
                                            + Int64(self._ws_off_y_fp8_b12x)
                                            + Int64(b12x_word) * Int64(4),
                                            p4,
                                        )
                                    q_dst = (lane & Int32(15)) >> Int32(2)
                                    hi_dst = lane >> Int32(4)
                                    ptx_word = (
                                        (m_kb_base + q_dst) * Int32(8)
                                        + Int32(s * 2)
                                        + hi_dst
                                    )
                                    st_global_u32(
                                        ws_base
                                        + Int64(self._ws_off_y_fp8_ptx)
                                        + Int64(ptx_word) * Int64(4),
                                        p4,
                                    )
                            if lane == Int32(0):
                                st_global_u32(
                                    ws_base
                                    + Int64(self._ws_off_y_sf_u32)
                                    + Int64(
                                        m_idx * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb
                                    )
                                    * Int64(4),
                                    sf_packed,
                                )
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                prev_p0 = atom_add_acq_rel_gpu_i32(
                                    ws_base + Int64(self._ws_off_phase0_arrive),
                                    Int32(1),
                                )
                                if prev_p0 == total_p0 - Int32(1):
                                    st_release_gpu_u32(
                                        ws_base + Int64(self._ws_off_phase0_ready),
                                        Uint32(1),
                                    )

        # Router GEMV + Parallel Top-K + Lock-Free O(1) Coalescing
        m_live_rt = ld_shared_i32(smem_mlive)
        live_tgs_rt = (
            (Int32(1) if m_live_rt > Int32(0) else Int32(0))
            if cutlass.const_expr(self.max_tgs == 1)
            else (
                (m_live_rt + Int32(self.tg_size - 1)) // Int32(self.tg_size)
                if m_live_rt > Int32(0)
                else Int32(0)
            )
        )
        total_router = live_tgs_rt * Int32(self.router_tasks_per_tg)
        if cutlass.const_expr(self.full_tail):
            # Full-tail mode executes 64-row J_GATE (+ fused J_XNORM on r8/r16) + 1-CTA/tok J_ROUTE upstream!
            pass
        elif total_router == Int32(0):
            if bid == Int32(0) and tid == Int32(0):
                st_global_i32(ws_base + Int64(self._ws_off_fc1_split_k), Int32(1))
                st_global_i32(ws_base + Int64(self._ws_off_total_fc1_tasks), Int32(0))
                st_release_gpu_u32(ws_base + Int64(self._ws_off_route_ready), Uint32(1))
        elif is_router_cta != Int32(0):
            smem_task_rt = smem_base + Int32(self._smem_task_rt_off)
            r_active = Int32(1)
            while r_active != Int32(0):
                r_task = Int32(0)
                if cutlass.const_expr(self.use_static_router_partition):
                    r_task = bid
                    r_active = Int32(0)
                else:
                    if tid == Int32(0):
                        t_rt = atom_add_acq_rel_gpu_i32(
                            ws_base + Int64(self._ws_off_router_cursor), Int32(1)
                        )
                        st_shared_i32(smem_task_rt, t_rt)
                    cute.arch.sync_threads()
                    r_task = ld_shared_i32(smem_task_rt)
                    if r_task >= total_router:
                        r_active = Int32(0)

                if r_task < total_router and (
                    cutlass.const_expr(self.use_static_router_partition)
                    or r_active != Int32(0)
                ):
                    y_norm_base = (
                        ws_base + Int64(self._ws_off_y_norm_bf16)
                        if cutlass.const_expr(self.full_tail)
                        else get_ptr_as_int64(y_norm, Int64(0))
                    )
                    w_router_base = get_ptr_as_int64(w_router, Int64(0))
                    # L2 weight reuse across token groups (tg inner to n_tile, k_split)!
                    r_tg = (
                        Int32(0)
                        if cutlass.const_expr(self.max_tgs == 1)
                        else r_task % live_tgs_rt
                    )
                    r_rem = (
                        r_task
                        if cutlass.const_expr(self.max_tgs == 1)
                        else r_task // live_tgs_rt
                    )
                    router_n_tile = r_rem // Int32(self.router_split_k)
                    router_k_split = r_rem % Int32(self.router_split_k)
                    first_e = router_n_tile * Int32(16)
                    router_row_a = first_e + g
                    router_row_b = first_e + g + Int32(8)
                    router_chunk_base = router_k_split * Int32(
                        80 // self.router_split_k
                    ) + warp * Int32(self.steps_per_router_warp)

                    tg_first = r_tg * Int32(self.tg_size)
                    tg_cnt = cutlass.min(
                        Int32(self.tg_size), ld_shared_i32(smem_mlive) - tg_first
                    )
                    two_nt = (
                        Int32(1)
                        if (
                            cutlass.const_expr(self.tg_size == 16) and tg_cnt > Int32(8)
                        )
                        else Int32(0)
                    )
                    tok0 = tg_first + (g if g < tg_cnt else tg_cnt - Int32(1))
                    tok1_l = Int32(8) + g
                    tok1 = tg_first + (tok1_l if tok1_l < tg_cnt else tg_cnt - Int32(1))

                    acc0 = Float32(0.0)
                    acc1 = Float32(0.0)
                    acc2 = Float32(0.0)
                    acc3 = Float32(0.0)
                    bcc0 = Float32(0.0)
                    bcc1 = Float32(0.0)
                    bcc2 = Float32(0.0)
                    bcc3 = Float32(0.0)

                    if cutlass.const_expr(self.max_tgs == 1):
                        if cutlass.const_expr(self.steps_per_router_warp <= 2):
                            for step in cutlass.range_constexpr(
                                self.steps_per_router_warp
                            ):
                                k_off = (router_chunk_base + Int32(step)) * Int32(
                                    64
                                ) + q * Int32(16)
                                if cutlass.const_expr(
                                    self.use_static_router_partition and step == 0
                                ):
                                    wa0, wa1, wa2, wa3 = (
                                        pre_wa0,
                                        pre_wa1,
                                        pre_wa2,
                                        pre_wa3,
                                    )
                                    wa4, wa5, wa6, wa7 = (
                                        pre_wa4,
                                        pre_wa5,
                                        pre_wa6,
                                        pre_wa7,
                                    )
                                    wb0, wb1, wb2, wb3 = (
                                        pre_wb0,
                                        pre_wb1,
                                        pre_wb2,
                                        pre_wb3,
                                    )
                                    wb4, wb5, wb6, wb7 = (
                                        pre_wb4,
                                        pre_wb5,
                                        pre_wb6,
                                        pre_wb7,
                                    )
                                else:
                                    wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = (
                                        ld_global_ef_v8_u32_ro(
                                            w_router_base
                                            + (
                                                Int64(router_row_a)
                                                * Int64(PERSISTENT_FFN_HIDDEN)
                                                + Int64(k_off)
                                            )
                                            * Int64(2)
                                        )
                                    )
                                    wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = (
                                        ld_global_ef_v8_u32_ro(
                                            w_router_base
                                            + (
                                                Int64(router_row_b)
                                                * Int64(PERSISTENT_FFN_HIDDEN)
                                                + Int64(k_off)
                                            )
                                            * Int64(2)
                                        )
                                    )
                                x0, x1, x2, x3, x4, x5, x6, x7 = ld_global_ca_v8_u32(
                                    y_norm_base
                                    + (
                                        Int64(tok0) * Int64(PERSISTENT_FFN_HIDDEN)
                                        + Int64(k_off)
                                    )
                                    * Int64(2)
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
                                if cutlass.const_expr(self.tg_size == 16):
                                    if two_nt != Int32(0):
                                        x0, x1, x2, x3, x4, x5, x6, x7 = (
                                            ld_global_ca_v8_u32(
                                                y_norm_base
                                                + (
                                                    Int64(tok1)
                                                    * Int64(PERSISTENT_FFN_HIDDEN)
                                                    + Int64(k_off)
                                                )
                                                * Int64(2)
                                            )
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa0,
                                            wb0,
                                            wa1,
                                            wb1,
                                            x0,
                                            x1,
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa2,
                                            wb2,
                                            wa3,
                                            wb3,
                                            x2,
                                            x3,
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa4,
                                            wb4,
                                            wa5,
                                            wb5,
                                            x4,
                                            x5,
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa6,
                                            wb6,
                                            wa7,
                                            wb7,
                                            x6,
                                            x7,
                                        )
                        else:
                            # Peel step 0 (uses PDL prefetched weights when static) and loop 1..N-1
                            # with unroll=1 to keep register pressure and I-cache compact for low-SM split-K.
                            k_off0 = router_chunk_base * Int32(64) + q * Int32(16)
                            if cutlass.const_expr(self.use_static_router_partition):
                                wa0, wa1, wa2, wa3 = pre_wa0, pre_wa1, pre_wa2, pre_wa3
                                wa4, wa5, wa6, wa7 = pre_wa4, pre_wa5, pre_wa6, pre_wa7
                                wb0, wb1, wb2, wb3 = pre_wb0, pre_wb1, pre_wb2, pre_wb3
                                wb4, wb5, wb6, wb7 = pre_wb4, pre_wb5, pre_wb6, pre_wb7
                            else:
                                wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = (
                                    ld_global_ef_v8_u32_ro(
                                        w_router_base
                                        + (
                                            Int64(router_row_a)
                                            * Int64(PERSISTENT_FFN_HIDDEN)
                                            + Int64(k_off0)
                                        )
                                        * Int64(2)
                                    )
                                )
                                wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = (
                                    ld_global_ef_v8_u32_ro(
                                        w_router_base
                                        + (
                                            Int64(router_row_b)
                                            * Int64(PERSISTENT_FFN_HIDDEN)
                                            + Int64(k_off0)
                                        )
                                        * Int64(2)
                                    )
                                )
                            x0, x1, x2, x3, x4, x5, x6, x7 = ld_global_ca_v8_u32(
                                y_norm_base
                                + (
                                    Int64(tok0) * Int64(PERSISTENT_FFN_HIDDEN)
                                    + Int64(k_off0)
                                )
                                * Int64(2)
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
                            if cutlass.const_expr(self.tg_size == 16):
                                if two_nt != Int32(0):
                                    x0, x1, x2, x3, x4, x5, x6, x7 = (
                                        ld_global_ca_v8_u32(
                                            y_norm_base
                                            + (
                                                Int64(tok1)
                                                * Int64(PERSISTENT_FFN_HIDDEN)
                                                + Int64(k_off0)
                                            )
                                            * Int64(2)
                                        )
                                    )
                                    bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                        bcc0,
                                        bcc1,
                                        bcc2,
                                        bcc3,
                                        wa0,
                                        wb0,
                                        wa1,
                                        wb1,
                                        x0,
                                        x1,
                                    )
                                    bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                        bcc0,
                                        bcc1,
                                        bcc2,
                                        bcc3,
                                        wa2,
                                        wb2,
                                        wa3,
                                        wb3,
                                        x2,
                                        x3,
                                    )
                                    bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                        bcc0,
                                        bcc1,
                                        bcc2,
                                        bcc3,
                                        wa4,
                                        wb4,
                                        wa5,
                                        wb5,
                                        x4,
                                        x5,
                                    )
                                    bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                        bcc0,
                                        bcc1,
                                        bcc2,
                                        bcc3,
                                        wa6,
                                        wb6,
                                        wa7,
                                        wb7,
                                        x6,
                                        x7,
                                    )
                            for r_step in cutlass.range(
                                1, self.steps_per_router_warp, unroll=1
                            ):
                                k_off = (router_chunk_base + Int32(r_step)) * Int32(
                                    64
                                ) + q * Int32(16)
                                wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = (
                                    ld_global_ef_v8_u32_ro(
                                        w_router_base
                                        + (
                                            Int64(router_row_a)
                                            * Int64(PERSISTENT_FFN_HIDDEN)
                                            + Int64(k_off)
                                        )
                                        * Int64(2)
                                    )
                                )
                                wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = (
                                    ld_global_ef_v8_u32_ro(
                                        w_router_base
                                        + (
                                            Int64(router_row_b)
                                            * Int64(PERSISTENT_FFN_HIDDEN)
                                            + Int64(k_off)
                                        )
                                        * Int64(2)
                                    )
                                )
                                x0, x1, x2, x3, x4, x5, x6, x7 = ld_global_ca_v8_u32(
                                    y_norm_base
                                    + (
                                        Int64(tok0) * Int64(PERSISTENT_FFN_HIDDEN)
                                        + Int64(k_off)
                                    )
                                    * Int64(2)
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
                                if cutlass.const_expr(self.tg_size == 16):
                                    if two_nt != Int32(0):
                                        x0, x1, x2, x3, x4, x5, x6, x7 = (
                                            ld_global_ca_v8_u32(
                                                y_norm_base
                                                + (
                                                    Int64(tok1)
                                                    * Int64(PERSISTENT_FFN_HIDDEN)
                                                    + Int64(k_off)
                                                )
                                                * Int64(2)
                                            )
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa0,
                                            wb0,
                                            wa1,
                                            wb1,
                                            x0,
                                            x1,
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa2,
                                            wb2,
                                            wa3,
                                            wb3,
                                            x2,
                                            x3,
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa4,
                                            wb4,
                                            wa5,
                                            wb5,
                                            x4,
                                            x5,
                                        )
                                        bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                            bcc0,
                                            bcc1,
                                            bcc2,
                                            bcc3,
                                            wa6,
                                            wb6,
                                            wa7,
                                            wb7,
                                            x6,
                                            x7,
                                        )
                    else:
                        for r_step in cutlass.range(
                            self.steps_per_router_warp, unroll=1
                        ):
                            k_off = (router_chunk_base + Int32(r_step)) * Int32(
                                64
                            ) + q * Int32(16)
                            wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7 = (
                                ld_global_ca_v8_u32(
                                    w_router_base
                                    + (
                                        Int64(router_row_a)
                                        * Int64(PERSISTENT_FFN_HIDDEN)
                                        + Int64(k_off)
                                    )
                                    * Int64(2)
                                )
                            )
                            wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = (
                                ld_global_ca_v8_u32(
                                    w_router_base
                                    + (
                                        Int64(router_row_b)
                                        * Int64(PERSISTENT_FFN_HIDDEN)
                                        + Int64(k_off)
                                    )
                                    * Int64(2)
                                )
                            )
                            x0, x1, x2, x3, x4, x5, x6, x7 = ld_global_ca_v8_u32(
                                y_norm_base
                                + (
                                    Int64(tok0) * Int64(PERSISTENT_FFN_HIDDEN)
                                    + Int64(k_off)
                                )
                                * Int64(2)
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
                            if two_nt != Int32(0):
                                x0, x1, x2, x3, x4, x5, x6, x7 = ld_global_ca_v8_u32(
                                    y_norm_base
                                    + (
                                        Int64(tok1) * Int64(PERSISTENT_FFN_HIDDEN)
                                        + Int64(k_off)
                                    )
                                    * Int64(2)
                                )
                                bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                    bcc0, bcc1, bcc2, bcc3, wa0, wb0, wa1, wb1, x0, x1
                                )
                                bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                    bcc0, bcc1, bcc2, bcc3, wa2, wb2, wa3, wb3, x2, x3
                                )
                                bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                    bcc0, bcc1, bcc2, bcc3, wa4, wb4, wa5, wb5, x4, x5
                                )
                                bcc0, bcc1, bcc2, bcc3 = bf16_mma_m16n8k16_f32(
                                    bcc0, bcc1, bcc2, bcc3, wa6, wb6, wa7, wb7, x6, x7
                                )

                    w_stride = Int32(self.tg_size * 16)
                    w_base = warp * w_stride
                    st_shared_f32(
                        smem_base
                        + ((w_base + (q * Int32(2)) * Int32(16) + g) << Int32(2)),
                        acc0,
                    )
                    st_shared_f32(
                        smem_base
                        + (
                            (w_base + (q * Int32(2) + Int32(1)) * Int32(16) + g)
                            << Int32(2)
                        ),
                        acc1,
                    )
                    st_shared_f32(
                        smem_base
                        + (
                            (w_base + (q * Int32(2)) * Int32(16) + g + Int32(8))
                            << Int32(2)
                        ),
                        acc2,
                    )
                    st_shared_f32(
                        smem_base
                        + (
                            (
                                w_base
                                + (q * Int32(2) + Int32(1)) * Int32(16)
                                + g
                                + Int32(8)
                            )
                            << Int32(2)
                        ),
                        acc3,
                    )
                    if cutlass.const_expr(self.tg_size == 16):
                        if two_nt != Int32(0):
                            st_shared_f32(
                                smem_base
                                + (
                                    (w_base + (Int32(8) + q * Int32(2)) * Int32(16) + g)
                                    << Int32(2)
                                ),
                                bcc0,
                            )
                            st_shared_f32(
                                smem_base
                                + (
                                    (w_base + (Int32(9) + q * Int32(2)) * Int32(16) + g)
                                    << Int32(2)
                                ),
                                bcc1,
                            )
                            st_shared_f32(
                                smem_base
                                + (
                                    (
                                        w_base
                                        + (Int32(8) + q * Int32(2)) * Int32(16)
                                        + g
                                        + Int32(8)
                                    )
                                    << Int32(2)
                                ),
                                bcc2,
                            )
                            st_shared_f32(
                                smem_base
                                + (
                                    (
                                        w_base
                                        + (Int32(9) + q * Int32(2)) * Int32(16)
                                        + g
                                        + Int32(8)
                                    )
                                    << Int32(2)
                                ),
                                bcc3,
                            )
                    cute.arch.sync_threads()

                    total_elems = tg_cnt * Int32(16)
                    nt_tg_idx = r_tg * Int32(self.router_n_blocks) + router_n_tile
                    tile_base = (
                        nt_tg_idx
                        * Int32(self.router_split_k)
                        * Int32(self.tg_size * 16)
                    )
                    split_base = tile_base + router_k_split * Int32(self.tg_size * 16)
                    if tid < total_elems:
                        rsum = Float32(0.0)
                        for w_i in cutlass.range_constexpr(PERSISTENT_FFN_WARPS):
                            rsum = rsum + ld_shared_f32(
                                smem_base + ((Int32(w_i) * w_stride + tid) << Int32(2))
                            )
                        st_global_f32(
                            ws_base
                            + Int64(self._ws_off_router_partials)
                            + Int64(split_base + tid) * Int64(4),
                            rsum,
                        )
                    cute.arch.sync_threads()

                    if tid == Int32(0):
                        arrive_addr = (
                            ws_base
                            + Int64(self._ws_off_router_arrive)
                            + Int64(nt_tg_idx) * Int64(4)
                        )
                        prev_r = atom_add_acq_rel_gpu_i32(arrive_addr, Int32(1))
                        if prev_r == Int32(self.router_split_k - 1):
                            st_global_cg_i32(arrive_addr, Int32(0))
                            st_shared_i32(smem_flag, Int32(1))
                        else:
                            st_shared_i32(smem_flag, Int32(0))
                    cute.arch.sync_threads()

                    if ld_shared_i32(smem_flag) == Int32(1):
                        if tid < total_elems:
                            r_idx = tg_first + (tid >> Int32(4))
                            le = tid & Int32(15)
                            tot = Float32(0.0)
                            for sp in cutlass.range_constexpr(self.router_split_k):
                                tot = tot + ld_global_cg_f32(
                                    ws_base
                                    + Int64(self._ws_off_router_partials)
                                    + Int64(
                                        tile_base + Int32(sp * self.tg_size * 16) + tid
                                    )
                                    * Int64(4)
                                )
                            st_global_f32(
                                ws_base
                                + Int64(self._ws_off_router_logits)
                                + Int64(r_idx * Int32(self.num_experts) + first_e + le)
                                * Int64(4),
                                tot,
                            )
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            tg_arr_addr = (
                                ws_base
                                + Int64(self._ws_off_router_arrive)
                                + Int64(
                                    (Int32(self.router_n_blocks * self.max_tgs) + r_tg)
                                    * Int32(4)
                                )
                            )
                            prev_n = atom_add_acq_rel_gpu_i32(tg_arr_addr, Int32(1))
                            if prev_n == Int32(self.router_n_blocks - 1):
                                st_global_cg_i32(tg_arr_addr, Int32(0))
                                st_shared_i32(smem_flag, Int32(2))
                            else:
                                st_shared_i32(smem_flag, Int32(0))
                        cute.arch.sync_threads()

                    # Parallel Top-K + Lock-free O(1) Coalescing for all tokens in r_tg
                    if ld_shared_i32(smem_flag) == Int32(2):
                        cb_base = get_ptr_as_int64(correction_bias, Int64(0))
                        vcb_base = get_ptr_as_int64(vision_correction_bias, Int64(0))
                        im_base = get_ptr_as_int64(image_mask, Int64(0))
                        if tg_cnt == Int32(1):
                            # 8-warp cooperative Top-K for single-token decode (6x fewer register passes!)
                            r_tok = tg_first
                            if self._is_tok_valid(smem_tok_valid, r_tok) != Int32(0):
                                cb_row_base = cb_base
                                if has_vision_bias != Int32(0):
                                    if _ld_global_cg_u8_zext_u32(
                                        im_base + Int64(r_tok)
                                    ) != Uint32(0):
                                        cb_row_base = vcb_base
                                logits_row_base = (
                                    ws_base
                                    + Int64(self._ws_off_router_logits)
                                    + Int64(r_tok * Int32(self.num_experts)) * Int64(4)
                                )
                                epw = (
                                    self.num_experts // PERSISTENT_FFN_WARPS
                                )  # 48 or 16
                                e0 = warp * Int32(epw) + lane
                                ok0 = (
                                    Int32(1)
                                    if (
                                        cutlass.const_expr(epw >= 32)
                                        or lane < Int32(epw)
                                    )
                                    else Int32(0)
                                )
                                sel0 = Float32(-3.4028234e38)
                                sc0 = Float32(0.0)
                                if ok0 != Int32(0):
                                    x0_r = ld_global_cg_f32(
                                        logits_row_base + Int64(e0) * Int64(4)
                                    )
                                    b0_r = ld_global_nc_f32_ro(
                                        cb_row_base + Int64(e0) * Int64(4)
                                    )
                                    if cutlass.const_expr(
                                        self.score_func == "sqrtsoftplus"
                                    ):
                                        sc0 = cute.math.sqrt(
                                            fmax_f32(x0_r, Float32(0.0))
                                            + cute.math.log1p(
                                                cute.math.exp(
                                                    Float32(0.0) - fabs_f32(x0_r),
                                                    fastmath=False,
                                                ),
                                                fastmath=False,
                                            ),
                                            fastmath=False,
                                        )
                                    else:
                                        sc0 = div_rn_f32(
                                            Float32(1.0),
                                            Float32(1.0)
                                            + cute.math.exp(
                                                Float32(0.0) - x0_r, fastmath=False
                                            ),
                                        )
                                    sl0 = sc0 + b0_r
                                    if sl0 == sl0:
                                        sel0 = sl0
                                    else:
                                        ok0 = Int32(0)

                                e1 = warp * Int32(epw) + Int32(32) + lane
                                ok1 = (
                                    Int32(1)
                                    if (
                                        cutlass.const_expr(epw > 32)
                                        and lane < Int32(epw - 32)
                                    )
                                    else Int32(0)
                                )
                                sel1 = Float32(-3.4028234e38)
                                sc1 = Float32(0.0)
                                if cutlass.const_expr(epw > 32):
                                    if ok1 != Int32(0):
                                        x1_r = ld_global_cg_f32(
                                            logits_row_base + Int64(e1) * Int64(4)
                                        )
                                        b1_r = ld_global_nc_f32_ro(
                                            cb_row_base + Int64(e1) * Int64(4)
                                        )
                                        if cutlass.const_expr(
                                            self.score_func == "sqrtsoftplus"
                                        ):
                                            sc1 = cute.math.sqrt(
                                                fmax_f32(x1_r, Float32(0.0))
                                                + cute.math.log1p(
                                                    cute.math.exp(
                                                        Float32(0.0) - fabs_f32(x1_r),
                                                        fastmath=False,
                                                    ),
                                                    fastmath=False,
                                                ),
                                                fastmath=False,
                                            )
                                        else:
                                            sc1 = div_rn_f32(
                                                Float32(1.0),
                                                Float32(1.0)
                                                + cute.math.exp(
                                                    Float32(0.0) - x1_r, fastmath=False
                                                ),
                                            )
                                        sl1 = sc1 + b1_r
                                        if sl1 == sl1:
                                            sel1 = sl1
                                        else:
                                            ok1 = Int32(0)

                                w_slot_sel = Float32(-3.4028234e38)
                                w_slot_sc = Float32(0.0)
                                w_slot_id = Int32(-1)
                                for slot in cutlass.range_constexpr(self.top_k):
                                    b_sel = (
                                        sel0
                                        if ok0 != Int32(0)
                                        else Float32(-3.4028234e38)
                                    )
                                    b_id = e0 if ok0 != Int32(0) else Int32(-1)
                                    b_sc = sc0 if ok0 != Int32(0) else Float32(0.0)
                                    if cutlass.const_expr(epw > 32):
                                        if ok1 != Int32(0) and (
                                            b_id < Int32(0)
                                            or sel1 > b_sel
                                            or (sel1 == b_sel and e1 > b_id)
                                        ):
                                            b_sel = sel1
                                            b_id = e1
                                            b_sc = sc1
                                    for sh_i in cutlass.range_constexpr(5):
                                        off = 16 >> sh_i
                                        ps = cute.arch.shuffle_sync_bfly(
                                            b_sel, offset=off
                                        )
                                        pi = cute.arch.shuffle_sync_bfly(
                                            b_id, offset=off
                                        )
                                        pc = cute.arch.shuffle_sync_bfly(
                                            b_sc, offset=off
                                        )
                                        if pi >= Int32(0) and (
                                            b_id < Int32(0)
                                            or ps > b_sel
                                            or (ps == b_sel and pi > b_id)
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
                                if lane < Int32(self.top_k):
                                    c_off = (warp * Int32(self.top_k) + lane) << Int32(
                                        2
                                    )
                                    st_shared_f32(smem_base + c_off, w_slot_sel)
                                    st_shared_f32(
                                        smem_base + Int32(256) + c_off, w_slot_sc
                                    )
                                    st_shared_i32(
                                        smem_base + Int32(512) + c_off, w_slot_id
                                    )
                                cute.arch.sync_threads()

                                if warp == Int32(0):
                                    n_cands = (
                                        PERSISTENT_FFN_WARPS * self.top_k
                                    )  # 48 or 24
                                    m_ok0 = Int32(0)
                                    m_sel0 = Float32(-3.4028234e38)
                                    m_sc0 = Float32(0.0)
                                    m_id0 = Int32(-1)
                                    if cutlass.const_expr(
                                        n_cands >= 32
                                    ) or lane < Int32(n_cands):
                                        m_id0 = ld_shared_i32(
                                            smem_base + Int32(512) + (lane << Int32(2))
                                        )
                                        if m_id0 >= Int32(0):
                                            m_ok0 = Int32(1)
                                            m_sel0 = ld_shared_f32(
                                                smem_base + (lane << Int32(2))
                                            )
                                            m_sc0 = ld_shared_f32(
                                                smem_base
                                                + Int32(256)
                                                + (lane << Int32(2))
                                            )
                                    m_ok1 = Int32(0)
                                    m_sel1 = Float32(-3.4028234e38)
                                    m_sc1 = Float32(0.0)
                                    m_id1 = Int32(-1)
                                    if cutlass.const_expr(n_cands > 32):
                                        if lane < Int32(n_cands - 32):
                                            c1_off = (lane + Int32(32)) << Int32(2)
                                            m_id1 = ld_shared_i32(
                                                smem_base + Int32(512) + c1_off
                                            )
                                            if m_id1 >= Int32(0):
                                                m_ok1 = Int32(1)
                                                m_sel1 = ld_shared_f32(
                                                    smem_base + c1_off
                                                )
                                                m_sc1 = ld_shared_f32(
                                                    smem_base + Int32(256) + c1_off
                                                )

                                    slot_id = Int32(-1)
                                    slot_sc = Float32(0.0)
                                    for slot in cutlass.range_constexpr(self.top_k):
                                        b_sel = (
                                            m_sel0
                                            if m_ok0 != Int32(0)
                                            else Float32(-3.4028234e38)
                                        )
                                        b_id = m_id0 if m_ok0 != Int32(0) else Int32(-1)
                                        b_sc = (
                                            m_sc0 if m_ok0 != Int32(0) else Float32(0.0)
                                        )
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
                                            ps = cute.arch.shuffle_sync_bfly(
                                                b_sel, offset=off
                                            )
                                            pi = cute.arch.shuffle_sync_bfly(
                                                b_id, offset=off
                                            )
                                            pc = cute.arch.shuffle_sync_bfly(
                                                b_sc, offset=off
                                            )
                                            if pi >= Int32(0) and (
                                                b_id < Int32(0)
                                                or ps > b_sel
                                                or (ps == b_sel and pi > b_id)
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
                                    for s in cutlass.range_constexpr(self.top_k):
                                        sum_sc = sum_sc + cute.arch.shuffle_sync(
                                            slot_sc, offset=s
                                        )
                                    inv_sum = div_rn_f32(
                                        routed_scaling_factor,
                                        sum_sc + Float32(1e-20),
                                    )
                                    if lane < Int32(self.top_k) and slot_id >= Int32(0):
                                        p_idx = r_tok * Int32(self.top_k) + lane
                                        w_val = slot_sc * inv_sum
                                        st_global_f32(
                                            ws_base
                                            + Int64(self._ws_off_topk_w)
                                            + Int64(p_idx) * Int64(4),
                                            w_val,
                                        )
                                        pos_e = atom_add_acq_rel_gpu_i32(
                                            ws_base
                                            + Int64(self._ws_off_ecount)
                                            + Int64(slot_id) * Int64(4),
                                            Int32(1),
                                        )
                                        st_global_i32(
                                            ws_base
                                            + Int64(self._ws_off_table_routes)
                                            + Int64(
                                                slot_id * Int32(self.max_rows) + pos_e
                                            )
                                            * Int64(4),
                                            p_idx,
                                        )
                                        if (pos_e & Int32(self.span - 1)) == Int32(0):
                                            ent = atom_add_acq_rel_gpu_i32(
                                                ws_base
                                                + Int64(self._ws_off_num_groups),
                                                Int32(1),
                                            )
                                            st_global_i32(
                                                ws_base
                                                + Int64(self._ws_off_entry_expert)
                                                + Int64(ent) * Int64(4),
                                                slot_id,
                                            )
                                            st_global_i32(
                                                ws_base
                                                + Int64(self._ws_off_entry_chunk)
                                                + Int64(ent) * Int64(4),
                                                pos_e >> Int32(self.log2_span),
                                            )
                        else:
                            tok_pass = Int32(0)
                            while tok_pass < tg_cnt:
                                local_t = tok_pass + warp
                                if local_t < tg_cnt:
                                    r_tok = tg_first + local_t
                                    if self._is_tok_valid(
                                        smem_tok_valid, r_tok
                                    ) != Int32(0):
                                        cb_row_base = cb_base
                                        if has_vision_bias != Int32(0):
                                            if _ld_global_cg_u8_zext_u32(
                                                im_base + Int64(r_tok)
                                            ) != Uint32(0):
                                                cb_row_base = vcb_base

                                        sc_r = cute.make_rmem_tensor(
                                            (self.vec_iters * 4,), Float32
                                        )
                                        sel_r = cute.make_rmem_tensor(
                                            (self.vec_iters * 4,), Float32
                                        )
                                        avail_mask = Uint32(0)

                                        for vi in cutlass.range_constexpr(
                                            self.vec_iters
                                        ):
                                            e_base = (Int32(vi * 32) + lane) * Int32(4)
                                            lv0, lv1, lv2, lv3 = ld_global_cg_v4_f32(
                                                ws_base
                                                + Int64(self._ws_off_router_logits)
                                                + Int64(
                                                    r_tok * Int32(self.num_experts)
                                                    + e_base
                                                )
                                                * Int64(4)
                                            )
                                            cb0, cb1, cb2, cb3 = ld_global_nc_v4_f32(
                                                cb_row_base + Int64(e_base) * Int64(4)
                                            )
                                            lvals = (lv0, lv1, lv2, lv3)
                                            cvals = (cb0, cb1, cb2, cb3)
                                            for s in cutlass.range_constexpr(4):
                                                idx_i = vi * 4 + s
                                                x = lvals[s]
                                                if cutlass.const_expr(
                                                    self.score_func == "sqrtsoftplus"
                                                ):
                                                    sc = cute.math.sqrt(
                                                        fmax_f32(x, Float32(0.0))
                                                        + cute.math.log1p(
                                                            cute.math.exp(
                                                                Float32(0.0)
                                                                - fabs_f32(x),
                                                                fastmath=False,
                                                            ),
                                                            fastmath=False,
                                                        ),
                                                        fastmath=False,
                                                    )
                                                else:
                                                    sc = div_rn_f32(
                                                        Float32(1.0),
                                                        Float32(1.0)
                                                        + cute.math.exp(
                                                            Float32(0.0) - x,
                                                            fastmath=False,
                                                        ),
                                                    )
                                                sl = sc + cvals[s]
                                                sc_r[idx_i] = sc
                                                sel_r[idx_i] = sl
                                                if sl == sl:
                                                    avail_mask = avail_mask | Uint32(
                                                        1 << idx_i
                                                    )

                                        slot_id = Int32(-1)
                                        slot_sc = Float32(0.0)
                                        for slot in cutlass.range_constexpr(self.top_k):
                                            b_sel = Float32(-3.4028234e38)
                                            b_id = Int32(-1)
                                            b_sc = Float32(0.0)
                                            for i in cutlass.range_constexpr(
                                                self.vec_iters * 4
                                            ):
                                                if (
                                                    avail_mask & Uint32(1 << i)
                                                ) != Uint32(0):
                                                    eid = (
                                                        Int32((i >> 2) * 32) + lane
                                                    ) * Int32(4) + Int32(i & 3)
                                                    v = sel_r[i]
                                                    if (
                                                        b_id < Int32(0)
                                                        or v > b_sel
                                                        or (v == b_sel and eid > b_id)
                                                    ):
                                                        b_sel = v
                                                        b_id = eid
                                                        b_sc = sc_r[i]
                                            for sh_i in cutlass.range_constexpr(5):
                                                off = 16 >> sh_i
                                                ps = cute.arch.shuffle_sync_bfly(
                                                    b_sel, offset=off
                                                )
                                                pi = cute.arch.shuffle_sync_bfly(
                                                    b_id, offset=off
                                                )
                                                pc = cute.arch.shuffle_sync_bfly(
                                                    b_sc, offset=off
                                                )
                                                if pi >= Int32(0) and (
                                                    b_id < Int32(0)
                                                    or ps > b_sel
                                                    or (ps == b_sel and pi > b_id)
                                                ):
                                                    b_sel = ps
                                                    b_id = pi
                                                    b_sc = pc
                                            if lane == Int32(slot):
                                                slot_id = b_id
                                                slot_sc = b_sc
                                            for i in cutlass.range_constexpr(
                                                self.vec_iters * 4
                                            ):
                                                eid = (
                                                    Int32((i >> 2) * 32) + lane
                                                ) * Int32(4) + Int32(i & 3)
                                                if eid == b_id:
                                                    avail_mask = avail_mask & Uint32(
                                                        ~(1 << i) & 0xFFFFFFFF
                                                    )

                                        sum_sc = Float32(0.0)
                                        for s in cutlass.range_constexpr(self.top_k):
                                            sum_sc = sum_sc + cute.arch.shuffle_sync(
                                                slot_sc, offset=s
                                            )
                                        inv_sum = div_rn_f32(
                                            routed_scaling_factor,
                                            sum_sc + Float32(1e-20),
                                        )
                                        if lane < Int32(
                                            self.top_k
                                        ) and slot_id >= Int32(0):
                                            p_idx = r_tok * Int32(self.top_k) + lane
                                            w_val = slot_sc * inv_sum
                                            st_global_f32(
                                                ws_base
                                                + Int64(self._ws_off_topk_w)
                                                + Int64(p_idx) * Int64(4),
                                                w_val,
                                            )
                                            pos_e = atom_add_acq_rel_gpu_i32(
                                                ws_base
                                                + Int64(self._ws_off_ecount)
                                                + Int64(slot_id) * Int64(4),
                                                Int32(1),
                                            )
                                            st_global_i32(
                                                ws_base
                                                + Int64(self._ws_off_table_routes)
                                                + Int64(
                                                    slot_id * Int32(self.max_rows)
                                                    + pos_e
                                                )
                                                * Int64(4),
                                                p_idx,
                                            )
                                            if (pos_e & Int32(self.span - 1)) == Int32(
                                                0
                                            ):
                                                ent = atom_add_acq_rel_gpu_i32(
                                                    ws_base
                                                    + Int64(self._ws_off_num_groups),
                                                    Int32(1),
                                                )
                                                st_global_i32(
                                                    ws_base
                                                    + Int64(self._ws_off_entry_expert)
                                                    + Int64(ent) * Int64(4),
                                                    slot_id,
                                                )
                                                st_global_i32(
                                                    ws_base
                                                    + Int64(self._ws_off_entry_chunk)
                                                    + Int64(ent) * Int64(4),
                                                    pos_e >> Int32(self.log2_span),
                                                )
                                tok_pass = tok_pass + Int32(PERSISTENT_FFN_WARPS)
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            prev_rtg = atom_add_acq_rel_gpu_i32(
                                ws_base + Int64(self._ws_off_route_tgs_done), Int32(1)
                            )
                            ml_done = ld_shared_i32(smem_mlive)
                            ltgs_done = (
                                Int32(1)
                                if cutlass.const_expr(self.max_tgs == 1)
                                else (ml_done + Int32(self.tg_size - 1))
                                // Int32(self.tg_size)
                            )
                            if prev_rtg == ltgs_done - Int32(1):
                                ng_val = ld_global_cg_i32(
                                    ws_base + Int64(self._ws_off_num_groups)
                                )
                                # Wave-aligned dynamic r1_parts:
                                # full_tail uses 1-slot hacc red4 -> full wave policy on r8, r16, AND r96
                                # (unlocks sk=2 for ng in [32..47] on r8 -> M=6 -13 us!).
                                sk_val = Int32(1)
                                if cutlass.const_expr(self.use_low_sm_fc1_split_k):
                                    # Low-SM wave-aligned split-K: split only while
                                    # base tiles underfill grid_ctas, bounded by
                                    # fc1_partials slot capacity.
                                    base_fc1 = ng_val * Int32(self.inter_half_tiles)
                                    cap_fc1 = Int32(
                                        min(
                                            (self.grid_ctas * 5) // 4,
                                            self._max_fc1_partial_slots,
                                        )
                                    )
                                    if base_fc1 > Int32(0) and base_fc1 < Int32(
                                        self.grid_ctas
                                    ):
                                        if base_fc1 * Int32(10) <= cap_fc1:
                                            sk_val = Int32(10)
                                        elif base_fc1 * Int32(5) <= cap_fc1:
                                            sk_val = Int32(5)
                                        elif base_fc1 * Int32(4) <= cap_fc1:
                                            sk_val = Int32(4)
                                        elif base_fc1 * Int32(2) <= cap_fc1:
                                            sk_val = Int32(2)
                                elif cutlass.const_expr(
                                    self.max_rows == 8 and not self.full_tail
                                ):
                                    if ng_val <= Int32(3):
                                        sk_val = Int32(10)
                                    elif ng_val <= Int32(6):
                                        sk_val = Int32(5)
                                    elif ng_val <= Int32(12):
                                        sk_val = Int32(4)
                                    elif ng_val <= Int32(22):
                                        sk_val = Int32(2)
                                else:
                                    if cutlass.const_expr(
                                        self.num_experts != 384
                                    ) and ng_val <= Int32(7):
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
                                    else:
                                        sk_val = Int32(1)
                                st_global_i32(
                                    ws_base + Int64(self._ws_off_fc1_split_k), sk_val
                                )
                                st_global_i32(
                                    ws_base + Int64(self._ws_off_total_fc1_tasks),
                                    ng_val * Int32(self.inter_half_tiles) * sk_val,
                                )
                                st_release_gpu_u32(
                                    ws_base + Int64(self._ws_off_route_ready), Uint32(1)
                                )

        # Wait for Phase 0 quantization before Early SH1.
        # On full_tail r8/r16 with disjoint lock-free SH1 CTAs, only the dedicated SH1 CTAs
        # wait on phase0_ready; all other CTAs skip straight to route_ready (strictly after phase0_ready!).
        sh_tasks_per_tg = self.inter_half_tiles * self.sh_gu_split_k
        disjoint_sh1_full = (
            self.full_tail
            and self.max_tgs == 1
            and self.grid_ctas
            >= self.gate_tasks_per_tg + sh_tasks_per_tg + self.max_rows + 2
        )
        disjoint_sh1_ffn = (
            self.use_static_router_partition
            and (not self.use_low_sm_fc1_split_k)
            and (self.grid_ctas - self.router_tasks_per_tg) >= sh_tasks_per_tg
        )
        disjoint_sh1 = disjoint_sh1_full or disjoint_sh1_ffn
        sh1_bid_base = (
            self.gate_tasks_per_tg if self.full_tail else self.router_tasks_per_tg
        )
        if cutlass.const_expr(
            (not self.full_tail) or (self.max_tgs == 1 and (not disjoint_sh1_full))
        ):
            if tid == Int32(0):
                spin_wait_ge_u32(ws_base + Int64(self._ws_off_phase0_ready), Uint32(1))
            cute.arch.sync_threads()

        # =====================================================================
        # PHASE 1B: Early Shared Expert MXFP8 Gate/Up + SwiGLU + MXFP8 (SH1)
        # Overlapped concurrently with Router GEMV & J_ROUTE!
        # =====================================================================
        m_live_sh = ld_shared_i32(smem_mlive)
        live_tgs_sh = (
            (Int32(1) if m_live_sh > Int32(0) else Int32(0))
            if cutlass.const_expr(self.max_tgs == 1)
            else (
                (m_live_sh + Int32(self.tg_size - 1)) // Int32(self.tg_size)
                if m_live_sh > Int32(0)
                else Int32(0)
            )
        )
        total_sh_gu = live_tgs_sh * Int32(sh_tasks_per_tg)
        if total_sh_gu == Int32(0):
            if bid == Int32(0) and tid == Int32(0):
                st_release_gpu_u32(ws_base + Int64(self._ws_off_sh_gu_ready), Uint32(1))
        else:
            sh_gu_vals_base = get_ptr_as_int64(sh_gu_vals, Int64(0))
            sh_gu_sfa_base = get_ptr_as_int64(sh_gu_scale_mma, Int64(0))
            sh_t = Int32(0)
            sh_active = Int32(1)
            if cutlass.const_expr(disjoint_sh1):
                sh_t = bid - Int32(sh1_bid_base)
                if sh_t < Int32(0) or sh_t >= total_sh_gu:
                    sh_active = Int32(0)
                elif cutlass.const_expr(self.full_tail):
                    if tid == Int32(0):
                        spin_wait_ge_u32(
                            ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                        )
                    cute.arch.sync_threads()
            smem_task_sh1 = smem_base + Int32(self._smem_task_sh1_off)
            while sh_active != Int32(0):
                if cutlass.const_expr(not disjoint_sh1):
                    if tid == Int32(0):
                        t_sh = total_sh_gu
                        if ld_relaxed_gpu_u32(
                            ws_base + Int64(self._ws_off_sh_gu_cursor)
                        ) < total_sh_gu.to(Uint32):
                            t_sh = atom_add_acq_rel_gpu_i32(
                                ws_base + Int64(self._ws_off_sh_gu_cursor), Int32(1)
                            )
                        st_shared_i32(smem_task_sh1, t_sh)
                    cute.arch.sync_threads()
                    sh_t = ld_shared_i32(smem_task_sh1)
                if sh_t >= total_sh_gu:
                    sh_active = Int32(0)
                else:
                    if cutlass.const_expr(disjoint_sh1):
                        sh_active = Int32(0)
                    # L2 weight reuse across token groups (tg inner to half_tile, k_split)
                    sh_tg = (
                        Int32(0)
                        if cutlass.const_expr(self.max_tgs == 1)
                        else sh_t % live_tgs_sh
                    )
                    sh_rem = (
                        sh_t
                        if cutlass.const_expr(self.max_tgs == 1)
                        else sh_t // live_tgs_sh
                    )
                    half_tile = sh_rem // Int32(self.sh_gu_split_k)
                    k_split = sh_rem % Int32(self.sh_gu_split_k)

                    tg_first = sh_tg * Int32(self.tg_size)
                    tg_cnt = cutlass.min(Int32(self.tg_size), m_live_sh - tg_first)
                    two_nt = (
                        Int32(1)
                        if (
                            cutlass.const_expr(self.tg_size == 16) and tg_cnt > Int32(8)
                        )
                        else Int32(0)
                    )

                    proj = warp >> Int32(2)  # 0=Gate, 1=Up
                    local_w = warp & Int32(3)
                    row_base = (
                        proj * Int32(self.intermediate)
                        + half_tile * Int32(64)
                        + local_w * Int32(16)
                    )
                    row_a = row_base + g
                    row_b = row_a + Int32(8)
                    sf_row = row_base + g + (lane & Int32(1)) * Int32(8)
                    sf_m_tile = sf_row >> Int32(7)
                    sf_r4 = (sf_row >> Int32(5)) & Int32(3)
                    sf_r32 = sf_row & Int32(31)

                    act_tok0 = tg_first + (g if g < tg_cnt else tg_cnt - Int32(1))
                    tok1_l = Int32(8) + g
                    act_tok1 = tg_first + (
                        tok1_l if tok1_l < tg_cnt else tg_cnt - Int32(1)
                    )

                    k_per_split_sh = (
                        PERSISTENT_FFN_HIDDEN_K128 // self.sh_gu_split_k
                    )  # 5 (full_tail) or 10 (ffn_only)
                    kb_start = k_split * Int32(k_per_split_sh)
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    e0 = Float32(0.0)
                    e1 = Float32(0.0)
                    e2 = Float32(0.0)
                    e3 = Float32(0.0)

                    if tg_cnt > Int32(0):
                        ra_base = (
                            sh_gu_vals_base
                            + Int64(row_a) * Int64(PERSISTENT_FFN_HIDDEN)
                            + Int64(kb_start * Int32(128) + q * Int32(4))
                        )
                        y_ptx_base0 = (
                            ws_base
                            + Int64(self._ws_off_y_fp8_ptx)
                            + Int64(
                                (
                                    (
                                        act_tok0 * Int32(PERSISTENT_FFN_HIDDEN_K128)
                                        + kb_start
                                    )
                                    * Int32(4)
                                    + q
                                )
                                * Int32(8)
                            )
                            * Int64(4)
                        )
                        y_sf_base0 = (
                            ws_base
                            + Int64(self._ws_off_y_sf_u32)
                            + Int64(
                                act_tok0 * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb_start
                            )
                            * Int64(4)
                        )
                        y_ptx_base1 = (
                            ws_base
                            + Int64(self._ws_off_y_fp8_ptx)
                            + Int64(
                                (
                                    (
                                        act_tok1 * Int32(PERSISTENT_FFN_HIDDEN_K128)
                                        + kb_start
                                    )
                                    * Int32(4)
                                    + q
                                )
                                * Int32(8)
                            )
                            * Int64(4)
                        )
                        y_sf_base1 = (
                            ws_base
                            + Int64(self._ws_off_y_sf_u32)
                            + Int64(
                                act_tok1 * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb_start
                            )
                            * Int64(4)
                        )
                        sfa_base = sh_gu_sfa_base + Int64(
                            (
                                (
                                    sf_m_tile * Int32(PERSISTENT_FFN_HIDDEN_K128)
                                    + kb_start
                                )
                                * Int32(32)
                                + sf_r32
                            )
                            * Int32(4)
                            + sf_r4
                        ) * Int64(4)

                        _ld_sh_w = (
                            _ld_global_ca_u32
                            if cutlass.const_expr(self.max_tgs > 1)
                            else ld_global_cs_u32_ro
                        )
                        for kb_off in cutlass.range(k_per_split_sh, unroll=1):
                            b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                                y_ptx_base0 + Int64(kb_off) * Int64(32 * 4)
                            )
                            sfb0 = _ld_global_ca_u32(
                                y_sf_base0 + Int64(kb_off) * Int64(4)
                            )
                            sfa = _ld_sh_w(sfa_base + Int64(kb_off) * Int64(128 * 4))
                            ra_k = ra_base + Int64(kb_off) * Int64(128)
                            rb_k = ra_k + Int64(8 * PERSISTENT_FFN_HIDDEN)
                            b_pairs0 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))

                            if cutlass.const_expr(self.tg_size == 16):
                                if two_nt != Int32(0):
                                    c0, c1, c2, c3, c4, c5, c6, c7 = (
                                        ld_global_ca_v8_u32(
                                            y_ptx_base1 + Int64(kb_off) * Int64(32 * 4)
                                        )
                                    )
                                    sfb1 = _ld_global_ca_u32(
                                        y_sf_base1 + Int64(kb_off) * Int64(4)
                                    )
                                    b_pairs1 = ((c0, c1), (c2, c3), (c4, c5), (c6, c7))
                                    for s in cutlass.range_constexpr(4):
                                        a0 = _ld_sh_w(ra_k + Int64(s * 32))
                                        a1 = _ld_sh_w(rb_k + Int64(s * 32))
                                        a2 = _ld_sh_w(ra_k + Int64(s * 32 + 16))
                                        a3 = _ld_sh_w(rb_k + Int64(s * 32 + 16))
                                        d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                                            d0,
                                            d1,
                                            d2,
                                            d3,
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            b_pairs0[s][0],
                                            b_pairs0[s][1],
                                            sfa,
                                            sfb0,
                                            s,
                                            s,
                                        )
                                        e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                                            e0,
                                            e1,
                                            e2,
                                            e3,
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            b_pairs1[s][0],
                                            b_pairs1[s][1],
                                            sfa,
                                            sfb1,
                                            s,
                                            s,
                                        )
                                else:
                                    for s in cutlass.range_constexpr(4):
                                        a0 = _ld_sh_w(ra_k + Int64(s * 32))
                                        a1 = _ld_sh_w(rb_k + Int64(s * 32))
                                        a2 = _ld_sh_w(ra_k + Int64(s * 32 + 16))
                                        a3 = _ld_sh_w(rb_k + Int64(s * 32 + 16))
                                        d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                                            d0,
                                            d1,
                                            d2,
                                            d3,
                                            a0,
                                            a1,
                                            a2,
                                            a3,
                                            b_pairs0[s][0],
                                            b_pairs0[s][1],
                                            sfa,
                                            sfb0,
                                            s,
                                            s,
                                        )
                            else:
                                for s in cutlass.range_constexpr(4):
                                    a0 = _ld_sh_w(ra_k + Int64(s * 32))
                                    a1 = _ld_sh_w(rb_k + Int64(s * 32))
                                    a2 = _ld_sh_w(ra_k + Int64(s * 32 + 16))
                                    a3 = _ld_sh_w(rb_k + Int64(s * 32 + 16))
                                    d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                                        d0,
                                        d1,
                                        d2,
                                        d3,
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        b_pairs0[s][0],
                                        b_pairs0[s][1],
                                        sfa,
                                        sfb0,
                                        s,
                                        s,
                                    )

                    sh_tile_id = sh_tg * Int32(self.inter_half_tiles) + half_tile
                    if cutlass.const_expr(self.full_tail):
                        # 1-slot coalesced 128-bit red.global.add.v4.f32 (supports sh_gu_split_k=8 in 1/4 workspace!)
                        dst_p_base = (
                            ws_base
                            + Int64(self._ws_off_sh_gu_partials)
                            + Int64(
                                (sh_tile_id * Int32(2) + proj)
                                * Int32(self.tg_size * 64)
                            )
                            * Int64(4)
                        )
                        v0, v1, v2, v3 = _transpose_mma_16x8(d0, d1, d2, d3, lane)
                        tok_l = ((lane & Int32(3)) << Int32(1)) + (
                            (lane >> Int32(2)) & Int32(1)
                        )
                        row_q = (local_w << Int32(4)) + (
                            ((lane >> Int32(4)) << Int32(2))
                            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                        )
                        if tok_l < tg_cnt:
                            red_global_add_v4_f32(
                                dst_p_base
                                + Int64(tok_l * Int32(64) + row_q) * Int64(4),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
                        if cutlass.const_expr(self.tg_size == 16):
                            if two_nt != Int32(0):
                                u0, u1, u2, u3 = _transpose_mma_16x8(
                                    e0, e1, e2, e3, lane
                                )
                                tok_l1 = Int32(8) + tok_l
                                if tok_l1 < tg_cnt:
                                    red_global_add_v4_f32(
                                        dst_p_base
                                        + Int64(tok_l1 * Int32(64) + row_q) * Int64(4),
                                        u0,
                                        u1,
                                        u2,
                                        u3,
                                    )
                    else:
                        dst_p_base = (
                            ws_base
                            + Int64(self._ws_off_sh_gu_partials)
                            + Int64(
                                (
                                    (sh_tile_id * Int32(self.sh_gu_split_k) + k_split)
                                    * Int32(2)
                                    + proj
                                )
                                * Int32(self.tg_size * 64)
                            )
                            * Int64(4)
                        )
                        v0, v1, v2, v3 = _transpose_mma_16x8(d0, d1, d2, d3, lane)
                        tok_l = ((lane & Int32(3)) << Int32(1)) + (
                            (lane >> Int32(2)) & Int32(1)
                        )
                        row_q = (local_w << Int32(4)) + (
                            ((lane >> Int32(4)) << Int32(2))
                            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                        )
                        if tok_l < tg_cnt:
                            st_global_v4_f32(
                                dst_p_base
                                + Int64(tok_l * Int32(64) + row_q) * Int64(4),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
                        if cutlass.const_expr(self.tg_size == 16):
                            if two_nt != Int32(0):
                                u0, u1, u2, u3 = _transpose_mma_16x8(
                                    e0, e1, e2, e3, lane
                                )
                                tok_l1 = Int32(8) + tok_l
                                if tok_l1 < tg_cnt:
                                    st_global_v4_f32(
                                        dst_p_base
                                        + Int64(tok_l1 * Int32(64) + row_q) * Int64(4),
                                        u0,
                                        u1,
                                        u2,
                                        u3,
                                    )
                    cute.arch.sync_threads()

                    if tid == Int32(0):
                        sh_arr_addr = (
                            ws_base
                            + Int64(self._ws_off_sh_gu_arrive)
                            + Int64(sh_tile_id) * Int64(4)
                        )
                        prev_sh = atom_add_acq_rel_gpu_i32(sh_arr_addr, Int32(1))
                        if prev_sh == Int32(self.sh_gu_split_k - 1):
                            st_global_cg_i32(sh_arr_addr, Int32(0))
                            st_shared_i32(smem_flag, Int32(1))
                        else:
                            st_shared_i32(smem_flag, Int32(0))
                    cute.arch.sync_threads()

                    if ld_shared_i32(smem_flag) == Int32(1):
                        # Vectorized split-K reduction into SMEM union (<= 2 * 16 * 16 = 512 float4s)
                        m16 = tg_cnt << Int32(4)
                        total_v4 = tg_cnt << Int32(5)
                        v_idx = tid
                        while v_idx < total_v4:
                            p_i = Int32(0)
                            rem = v_idx
                            if rem >= m16:
                                p_i = Int32(1)
                                rem = rem - m16
                            m_i = rem >> Int32(4)
                            c4 = rem & Int32(15)
                            elem_bytes = (
                                (p_i * Int32(self.tg_size) + m_i) * Int32(16) + c4
                            ) << Int32(4)
                            if cutlass.const_expr(self.full_tail):
                                sh_ptr = (
                                    ws_base
                                    + Int64(self._ws_off_sh_gu_partials)
                                    + Int64(
                                        (sh_tile_id * Int32(2) + p_i)
                                        * Int32(self.tg_size * 64)
                                        + m_i * Int32(64)
                                        + (c4 << Int32(2))
                                    )
                                    * Int64(4)
                                )
                                s0, s1, s2, s3 = ld_global_cg_v4_f32(sh_ptr)
                                st_global_cg_v4_f32(
                                    sh_ptr,
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                st_shared_v4_f32(smem_base + elem_bytes, s0, s1, s2, s3)
                            else:
                                sh_split_base = (
                                    ws_base
                                    + Int64(self._ws_off_sh_gu_partials)
                                    + Int64(
                                        (
                                            sh_tile_id
                                            * Int32(self.sh_gu_split_k)
                                            * Int32(2)
                                            + p_i
                                        )
                                        * Int32(self.tg_size * 64)
                                        + m_i * Int32(64)
                                        + (c4 << Int32(2))
                                    )
                                    * Int64(4)
                                )
                                s0 = Float32(0.0)
                                s1 = Float32(0.0)
                                s2 = Float32(0.0)
                                s3 = Float32(0.0)
                                for sp in cutlass.range_constexpr(self.sh_gu_split_k):
                                    sv0, sv1, sv2, sv3 = ld_global_cg_v4_f32(
                                        sh_split_base
                                        + Int64(sp * 2 * self.tg_size * 64 * 4)
                                    )
                                    s0 = s0 + sv0
                                    s1 = s1 + sv1
                                    s2 = s2 + sv2
                                    s3 = s3 + sv3
                                st_shared_v4_f32(smem_base + elem_bytes, s0, s1, s2, s3)
                            v_idx = v_idx + Int32(PERSISTENT_FFN_THREADS)
                        cute.arch.sync_threads()

                        row_pass = Int32(0)
                        while row_pass < tg_cnt:
                            local_r = row_pass + warp
                            if local_r < tg_cnt:
                                glob_tok = tg_first + local_r
                                _swiglu_and_quant_64(
                                    smem_base + ((local_r * Int32(64)) << Int32(2)),
                                    smem_base
                                    + (
                                        ((Int32(self.tg_size) + local_r) * Int32(64))
                                        << Int32(2)
                                    ),
                                    ws_base
                                    + Int64(self._ws_off_sh_inter_fp8_ptx)
                                    + Int64(glob_tok * Int32(self.inter_k128_ceil * 32))
                                    * Int64(4),
                                    ws_base
                                    + Int64(self._ws_off_sh_inter_sf)
                                    + Int64(glob_tok * Int32(_INTER_SF_ROW_STRIDE)),
                                    half_tile,
                                    lane,
                                    swiglu_limit,
                                    b12x_order=False,
                                    fast_rcp=self.full_tail,
                                )
                            row_pass = row_pass + Int32(PERSISTENT_FFN_WARPS)
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            done_sh = atom_add_acq_rel_gpu_i32(
                                ws_base + Int64(self._ws_off_sh_gu_tiles_done),
                                Int32(1),
                            )
                            if done_sh == live_tgs_sh * Int32(
                                self.inter_half_tiles
                            ) - Int32(1):
                                st_release_gpu_u32(
                                    ws_base + Int64(self._ws_off_sh_gu_ready), Uint32(1)
                                )

        # Wait for Router Top-K + Coalescing (SH1 continues concurrently with FC1;
        # SH2 runs in Phase 3A immediately before/overlapped with FC2, eliminating
        # the sh_gu_ready + SH2 serial bubble ahead of FC1!)
        if tid == Int32(0):
            spin_wait_ge_u32(ws_base + Int64(self._ws_off_route_ready), Uint32(1))
        cute.arch.sync_threads()

        sk = _ld_global_ca_i32(ws_base + Int64(self._ws_off_fc1_split_k))
        total_fc1 = _ld_global_ca_i32(ws_base + Int64(self._ws_off_total_fc1_tasks))

        # =====================================================================
        # PHASE 2: Unified Work-Stealing Routed FC1 (in-place w13_rp + w13_sfb)
        # Dynamic wave-aligned sk: sk == 1 runs SMEM-direct SwiGLU (0 atomics!)
        # Wave 0 uses lock-free bid dispatch (zero 376-CTA cursor contention!).
        # =====================================================================
        smem_task_fc1 = smem_base + Int32(self._smem_task_fc1_off)
        t_cur = bid
        fc1_iter = Int32(0)
        fc1_active = Int32(1) if total_fc1 > Int32(0) else Int32(0)
        while fc1_active != Int32(0):
            if cutlass.const_expr(self.full_tail):
                if fc1_iter != Int32(0):
                    if tid == Int32(0):
                        t_fc1 = Int32(self.grid_ctas) + atom_add_acq_rel_gpu_i32(
                            ws_base + Int64(self._ws_off_fc1_cursor), Int32(1)
                        )
                        st_shared_i32(smem_task_fc1, t_fc1)
                    cute.arch.sync_threads()
                    t_cur = ld_shared_i32(smem_task_fc1)
                fc1_iter = Int32(1)
            else:
                if tid == Int32(0):
                    t_fc1 = atom_add_acq_rel_gpu_i32(
                        ws_base + Int64(self._ws_off_fc1_cursor), Int32(1)
                    )
                    st_shared_i32(smem_task_fc1, t_fc1)
                cute.arch.sync_threads()
                t_cur = ld_shared_i32(smem_task_fc1)
            if t_cur >= total_fc1:
                fc1_active = Int32(0)
            else:
                w13_rp_base = get_ptr_as_int64(w13_rp, Int64(0))
                w13_sfb_base = get_ptr_as_int64(w13_sfb, Int64(0))
                tasks_per_g = Int32(self.inter_half_tiles) * sk
                g_idx = t_cur // tasks_per_g
                rem = t_cur % tasks_per_g
                half_tile = rem // sk
                k_split = rem % sk

                expert = _ld_global_ca_i32(
                    ws_base + Int64(self._ws_off_entry_expert) + Int64(g_idx) * Int64(4)
                )
                chunk_e = _ld_global_ca_i32(
                    ws_base + Int64(self._ws_off_entry_chunk) + Int64(g_idx) * Int64(4)
                )
                tot_e = _ld_global_ca_i32(
                    ws_base + Int64(self._ws_off_ecount) + Int64(expert) * Int64(4)
                )
                chunk_off_e = chunk_e << Int32(self.log2_span)
                cnt = cutlass.min(Int32(self.span), tot_e - chunk_off_e)
                routes_base = (
                    ws_base
                    + Int64(self._ws_off_table_routes)
                    + Int64(expert * Int32(self.max_rows) + chunk_off_e) * Int64(4)
                )

                physical_tile = half_tile >> Int32(1)
                packed_half = half_tile & Int32(1)
                k_half = warp >> Int32(2)
                proj = (warp >> Int32(1)) & Int32(1)  # 0=UP(w3), 1=GATE(w1)
                n32_off = warp & Int32(1)

                two_tile = (
                    Int32(1)
                    if (cutlass.const_expr(self.span == 16) and cnt > Int32(8))
                    else Int32(0)
                )
                tt = k_half if two_tile != Int32(0) else Int32(0)
                idx_in_ent = tt * Int32(8) + g
                if idx_in_ent >= cnt:
                    idx_in_ent = cnt - Int32(1)
                route_id_g = _ld_global_ca_i32(
                    routes_base + Int64(idx_in_ent) * Int64(4)
                )
                act_tok = route_id_g // Int32(self.top_k)

                k_per_split = Int32(PERSISTENT_FFN_HIDDEN_K128) // sk
                kb_begin = k_split * k_per_split
                kb_end = kb_begin + k_per_split

                a00 = Float32(0.0)
                a01 = Float32(0.0)
                a02 = Float32(0.0)
                a03 = Float32(0.0)
                a10 = Float32(0.0)
                a11 = Float32(0.0)
                a12 = Float32(0.0)
                a13 = Float32(0.0)

                if cutlass.const_expr(self.n64_repack):
                    n_rows = Int32(64) if physical_tile == Int32(4) else Int32(128)
                    n32_per_tile = n_rows >> Int32(5)
                    n32 = packed_half * Int32(2) + n32_off
                    n8_0 = n32 * Int32(4) + (lane & Int32(1))
                    n8_1 = n8_0 + Int32(2)
                    w_base_tile = (
                        Int64(expert)
                        * Int64(self.intermediate * PERSISTENT_FFN_HIDDEN_K32 * 8)
                        + Int64(proj)
                        * Int64(self.intermediate * PERSISTENT_FFN_HIDDEN_K32 * 4)
                        + Int64(physical_tile)
                        * Int64(128 * PERSISTENT_FFN_HIDDEN_K32 * 4)
                    )
                    w_kb_stride_bytes = Int64(n32_per_tile * Int32(128)) * Int64(4)
                    w_base_bytes = (
                        w13_rp_base
                        + w_base_tile * Int64(4)
                        + Int64(n32 * Int32(128) + lane * Int32(4)) * Int64(4)
                    )
                    sf_base_tile = (
                        Int64(expert)
                        * Int64(self.intermediate * PERSISTENT_FFN_HIDDEN_K32 // 2)
                        + Int64(proj)
                        * Int64(self.intermediate * PERSISTENT_FFN_HIDDEN_K32 // 4)
                        + Int64(physical_tile)
                        * Int64(128 * PERSISTENT_FFN_HIDDEN_K32 // 4)
                    )
                    sfa0_base_bytes = w13_sfb_base + (
                        sf_base_tile + Int64(n8_0 * Int32(8) + g)
                    ) * Int64(4)
                    sf_kb_stride_bytes = Int64(n_rows) * Int64(4)
                else:
                    g_ht = proj * Int32(self.inter_half_tiles) + half_tile
                    nt_256 = g_ht >> Int32(2)
                    n32_in_256 = (g_ht & Int32(3)) * Int32(2) + n32_off
                    n8_0_in_256 = n32_in_256 * Int32(4) + (lane & Int32(1))
                    tile_256_idx = Int64(expert) * Int64(
                        self.fc1_n256_tiles_total
                    ) + Int64(nt_256)
                    w_kb_stride_bytes = Int64(4096)
                    w_base_bytes = (
                        w13_rp_base
                        + tile_256_idx * Int64(PERSISTENT_FFN_HIDDEN_K128 * 4096 * 4)
                        + Int64(n32_in_256 * Int32(128) + lane * Int32(4)) * Int64(4)
                    )
                    sfa0_base_bytes = (
                        w13_sfb_base
                        + tile_256_idx * Int64(PERSISTENT_FFN_HIDDEN_K128 * 256 * 4)
                        + Int64(n8_0_in_256 * Int32(8) + g) * Int64(4)
                    )
                    sf_kb_stride_bytes = Int64(256 * 4)

                sub_start = Int32(0) if two_tile != Int32(0) else k_half
                sub_end = Int32(2) if two_tile != Int32(0) else (k_half + Int32(1))

                if cutlass.const_expr(self.csf_inline):
                    csf_half_offset = packed_half * Int32(64)
                    csf_r0 = (
                        csf_half_offset
                        + (n32_off * Int32(4) + (lane & Int32(1))) * Int32(8)
                        + g
                    )
                    l2_policy_fc1 = create_l2_evict_first_policy()

                    if cutlass.const_expr(self.full_tail):
                        # All-8-warp bulk double-buffered CSF staging in smem_base:
                        # - r8 (max_rows==8): 4-kb/stage (4 KiB, 1 slot/warp) -> fast stage-0 warmup at M=1 (2 barriers at sk=5!)
                        # - r16/r96 (max_rows>8): 8-kb/stage (8 KiB, 2 slots/warp) -> 4x fewer barriers (20->5 at sk=1)!
                        csf_blk = 4 if self.max_rows == 8 else 8
                        csf_stage_sh = 3 if csf_blk == 4 else 4
                        csf_proj_sh = 2 if csf_blk == 4 else 3
                        st_proj = warp >> Int32(2)
                        st_k4 = warp & Int32(3)
                        st_b_smem = (
                            smem_csf_bounds_p0
                            if st_proj == Int32(0)
                            else smem_csf_bounds_p1
                        )
                        st_k0 = kb_begin + st_k4
                        st_k1 = st_k0 + Int32(4)
                        if st_k0 < kb_end:
                            self.csf_w13_reader.stage_compact_1bit_codes(
                                w13_sfb.iterator,
                                expert,
                                smem_base
                                + (
                                    ((st_proj << Int32(csf_proj_sh)) + st_k4)
                                    << Int32(8)
                                ),
                                lane,
                                (st_proj, physical_tile, st_k0),
                                half_idx=packed_half,
                                l2_policy=l2_policy_fc1,
                            )
                        if cutlass.const_expr(csf_blk == 8):
                            if st_k1 < kb_end:
                                self.csf_w13_reader.stage_compact_1bit_codes(
                                    w13_sfb.iterator,
                                    expert,
                                    smem_base
                                    + (
                                        (
                                            (st_proj << Int32(csf_proj_sh))
                                            + st_k4
                                            + Int32(4)
                                        )
                                        << Int32(8)
                                    ),
                                    lane,
                                    (st_proj, physical_tile, st_k1),
                                    half_idx=packed_half,
                                    l2_policy=l2_policy_fc1,
                                )
                        self.csf_w13_reader.prefetch_column_bounds_smem(
                            w13_sfb.iterator,
                            expert * Int32(2),
                            physical_tile,
                            smem_csf_bounds_p0,
                            tid,
                            num_threads=64,
                            sync_warp_after=False,
                        )
                        if tid >= Int32(64):
                            self.csf_w13_reader.prefetch_column_bounds_smem(
                                w13_sfb.iterator,
                                expert * Int32(2) + Int32(1),
                                physical_tile,
                                smem_csf_bounds_p1,
                                tid - Int32(64),
                                num_threads=64,
                                sync_warp_after=False,
                            )
                        csf_bases_packed = self.csf_w13_reader.load_lane_bases_packed(
                            w13_sfb.iterator,
                            expert * Int32(2) + proj,
                            physical_tile,
                            csf_r0,
                            row_stride=16,
                            n_fragments=2,
                        )
                        cute.arch.sync_threads()
                        if st_k0 < kb_end:
                            self.csf_w13_reader.stage_compact_1bit_exceptions(
                                w13_sfb.iterator,
                                smem_base
                                + (
                                    ((st_proj << Int32(csf_proj_sh)) + st_k4)
                                    << Int32(8)
                                ),
                                lane,
                                st_k0,
                                bounds_smem=st_b_smem,
                                l2_policy=l2_policy_fc1,
                            )
                        if cutlass.const_expr(csf_blk == 8):
                            if st_k1 < kb_end:
                                self.csf_w13_reader.stage_compact_1bit_exceptions(
                                    w13_sfb.iterator,
                                    smem_base
                                    + (
                                        (
                                            (st_proj << Int32(csf_proj_sh))
                                            + st_k4
                                            + Int32(4)
                                        )
                                        << Int32(8)
                                    ),
                                    lane,
                                    st_k1,
                                    bounds_smem=st_b_smem,
                                    l2_policy=l2_policy_fc1,
                                )
                        cute.arch.cp_async_commit_group()

                        my_bounds_smem = (
                            smem_csf_bounds_p0
                            if proj == Int32(0)
                            else smem_csf_bounds_p1
                        )
                        sfa_words = cute.make_rmem_tensor((2,), Uint32)
                        kb_step_csf = Int32(1) if two_tile != Int32(0) else Int32(2)
                        kb_off_init = Int32(0) if two_tile != Int32(0) else k_half

                        kb_base = kb_begin
                        stage = Int32(0)
                        while kb_base < kb_end:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_threads()

                            next_kb_base = kb_base + Int32(csf_blk)
                            if next_kb_base < kb_end:
                                next_stage = stage ^ Int32(1)
                                nk0 = next_kb_base + st_k4
                                nk1 = nk0 + Int32(4)
                                if nk0 < kb_end:
                                    self.csf_w13_reader.stage_compact_1bit(
                                        w13_sfb.iterator,
                                        expert,
                                        smem_base
                                        + (
                                            (
                                                (next_stage << Int32(csf_stage_sh))
                                                + (st_proj << Int32(csf_proj_sh))
                                                + st_k4
                                            )
                                            << Int32(8)
                                        ),
                                        lane,
                                        (st_proj, physical_tile, nk0),
                                        bounds_smem=st_b_smem,
                                        half_idx=packed_half,
                                        l2_policy=l2_policy_fc1,
                                    )
                                if cutlass.const_expr(csf_blk == 8):
                                    if nk1 < kb_end:
                                        self.csf_w13_reader.stage_compact_1bit(
                                            w13_sfb.iterator,
                                            expert,
                                            smem_base
                                            + (
                                                (
                                                    (next_stage << Int32(csf_stage_sh))
                                                    + (st_proj << Int32(csf_proj_sh))
                                                    + st_k4
                                                    + Int32(4)
                                                )
                                                << Int32(8)
                                            ),
                                            lane,
                                            (st_proj, physical_tile, nk1),
                                            bounds_smem=st_b_smem,
                                            half_idx=packed_half,
                                            l2_policy=l2_policy_fc1,
                                        )
                                cute.arch.cp_async_commit_group()

                            kb_chunk_end = cutlass.min(kb_base + Int32(csf_blk), kb_end)
                            kb_off = kb_off_init
                            while kb_base + kb_off < kb_chunk_end:
                                kb = kb_base + kb_off
                                my_slot = smem_base + (
                                    (
                                        (stage << Int32(csf_stage_sh))
                                        + (proj << Int32(csf_proj_sh))
                                        + kb_off
                                    )
                                    << Int32(8)
                                )
                                y_kb_idx = (
                                    act_tok * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb
                                )
                                b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                                    ws_base
                                    + Int64(
                                        self._ws_off_y_fp8_ptx
                                        if cutlass.const_expr(self.canonical_presplit)
                                        else self._ws_off_y_fp8_b12x
                                    )
                                    + Int64((y_kb_idx * Int32(4) + q) * Int32(8))
                                    * Int64(4)
                                )
                                sfb = _ld_global_ca_u32(
                                    ws_base
                                    + Int64(self._ws_off_y_sf_u32)
                                    + Int64(y_kb_idx) * Int64(4)
                                )
                                w_k_ptr = (
                                    w_base_bytes
                                    + Int64(kb * Int32(4)) * w_kb_stride_bytes
                                )
                                bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(w_k_ptr)
                                self.csf_w13_reader.decode_compact_1bit_words(
                                    w13_sfb.iterator,
                                    my_slot,
                                    my_bounds_smem,
                                    kb,
                                    csf_bases_packed,
                                    csf_r0,
                                    sfa_words,
                                    row_stride=16,
                                    n_fragments=2,
                                    half_offset=csf_half_offset,
                                    hoist_bounds=(self.ctas_per_sm == 1),
                                )
                                sfa0 = sfa_words[0]
                                sfa1 = sfa_words[1]

                                b_pairs = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                                for s in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(s > 0):
                                        bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                            w_k_ptr + Int64(s) * w_kb_stride_bytes
                                        )
                                    w0, w2 = self._unpack_e2m1x8(bw0)
                                    w1, w3 = self._unpack_e2m1x8(bw1)
                                    a00, a01, a02, a03 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a00,
                                            a01,
                                            a02,
                                            a03,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs[s][0],
                                            b_pairs[s][1],
                                            sfa0,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                    w0, w2 = self._unpack_e2m1x8(bw2)
                                    w1, w3 = self._unpack_e2m1x8(bw3)
                                    a10, a11, a12, a13 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a10,
                                            a11,
                                            a12,
                                            a13,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs[s][0],
                                            b_pairs[s][1],
                                            sfa1,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                kb_off = kb_off + kb_step_csf
                            kb_base = next_kb_base
                            stage = stage ^ Int32(1)
                        # Sync only when sk == 1 (SMEM-direct SwiGLU reuses smem_base; sk > 1 writes hacc directly!)
                        if sk == Int32(1):
                            cute.arch.sync_threads()
                    else:
                        # ffn_only bulk 8-kb double-buffered CSF staging in smem_base [0..8192)
                        # (5 barriers per K=5120 tile while keeping 2 CTAs/SM inside the
                        # 48 KiB SMEM carve-out) + software-pipelined s+1 FP4 weight streaming.
                        smem_fc1_csf = smem_base + Int32(self._smem_fc1_csf_slots_off)
                        st_proj = warp >> Int32(2)
                        st_k4 = warp & Int32(3)
                        st_b_smem = (
                            smem_csf_bounds_p0
                            if st_proj == Int32(0)
                            else smem_csf_bounds_p1
                        )
                        st_k0 = kb_begin + st_k4
                        st_k1 = st_k0 + Int32(4)
                        if st_k0 < kb_end:
                            self.csf_w13_reader.stage_compact_1bit_codes(
                                w13_sfb.iterator,
                                expert,
                                smem_fc1_csf
                                + (((st_proj << Int32(3)) + st_k4) << Int32(8)),
                                lane,
                                (st_proj, physical_tile, st_k0),
                                half_idx=packed_half,
                                l2_policy=l2_policy_fc1,
                            )
                        if st_k1 < kb_end:
                            self.csf_w13_reader.stage_compact_1bit_codes(
                                w13_sfb.iterator,
                                expert,
                                smem_fc1_csf
                                + (
                                    ((st_proj << Int32(3)) + st_k4 + Int32(4))
                                    << Int32(8)
                                ),
                                lane,
                                (st_proj, physical_tile, st_k1),
                                half_idx=packed_half,
                                l2_policy=l2_policy_fc1,
                            )
                        self.csf_w13_reader.prefetch_column_bounds_smem(
                            w13_sfb.iterator,
                            expert * Int32(2),
                            physical_tile,
                            smem_csf_bounds_p0,
                            tid,
                            num_threads=64,
                            sync_warp_after=False,
                        )
                        if tid >= Int32(64):
                            self.csf_w13_reader.prefetch_column_bounds_smem(
                                w13_sfb.iterator,
                                expert * Int32(2) + Int32(1),
                                physical_tile,
                                smem_csf_bounds_p1,
                                tid - Int32(64),
                                num_threads=64,
                                sync_warp_after=False,
                            )
                        csf_bases_packed = self.csf_w13_reader.load_lane_bases_packed(
                            w13_sfb.iterator,
                            expert * Int32(2) + proj,
                            physical_tile,
                            csf_r0,
                            row_stride=16,
                            n_fragments=2,
                        )
                        cute.arch.sync_threads()
                        if st_k0 < kb_end:
                            self.csf_w13_reader.stage_compact_1bit_exceptions(
                                w13_sfb.iterator,
                                smem_fc1_csf
                                + (((st_proj << Int32(3)) + st_k4) << Int32(8)),
                                lane,
                                st_k0,
                                bounds_smem=st_b_smem,
                                l2_policy=l2_policy_fc1,
                            )
                        if st_k1 < kb_end:
                            self.csf_w13_reader.stage_compact_1bit_exceptions(
                                w13_sfb.iterator,
                                smem_fc1_csf
                                + (
                                    ((st_proj << Int32(3)) + st_k4 + Int32(4))
                                    << Int32(8)
                                ),
                                lane,
                                st_k1,
                                bounds_smem=st_b_smem,
                                l2_policy=l2_policy_fc1,
                            )
                        cute.arch.cp_async_commit_group()

                        my_bounds_smem = (
                            smem_csf_bounds_p0
                            if proj == Int32(0)
                            else smem_csf_bounds_p1
                        )
                        sfa_words = cute.make_rmem_tensor((2,), Uint32)
                        kb_step_csf = Int32(1) if two_tile != Int32(0) else Int32(2)
                        kb_base = kb_begin
                        stage = Int32(0)
                        while kb_base < kb_end:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_threads()

                            next_kb_base = kb_base + Int32(8)
                            if next_kb_base < kb_end:
                                next_stage = stage ^ Int32(1)
                                nk0 = next_kb_base + st_k4
                                nk1 = nk0 + Int32(4)
                                if nk0 < kb_end:
                                    self.csf_w13_reader.stage_compact_1bit(
                                        w13_sfb.iterator,
                                        expert,
                                        smem_fc1_csf
                                        + (
                                            (
                                                (next_stage << Int32(4))
                                                + (st_proj << Int32(3))
                                                + st_k4
                                            )
                                            << Int32(8)
                                        ),
                                        lane,
                                        (st_proj, physical_tile, nk0),
                                        bounds_smem=st_b_smem,
                                        half_idx=packed_half,
                                        l2_policy=l2_policy_fc1,
                                    )
                                if nk1 < kb_end:
                                    self.csf_w13_reader.stage_compact_1bit(
                                        w13_sfb.iterator,
                                        expert,
                                        smem_fc1_csf
                                        + (
                                            (
                                                (next_stage << Int32(4))
                                                + (st_proj << Int32(3))
                                                + st_k4
                                                + Int32(4)
                                            )
                                            << Int32(8)
                                        ),
                                        lane,
                                        (st_proj, physical_tile, nk1),
                                        bounds_smem=st_b_smem,
                                        half_idx=packed_half,
                                        l2_policy=l2_policy_fc1,
                                    )
                                cute.arch.cp_async_commit_group()

                            kb_chunk_end = cutlass.min(kb_base + Int32(8), kb_end)
                            kb_off = Int32(0) if two_tile != Int32(0) else k_half
                            while kb_base + kb_off < kb_chunk_end:
                                kb = kb_base + kb_off
                                my_slot = smem_fc1_csf + (
                                    ((stage << Int32(4)) + (proj << Int32(3)) + kb_off)
                                    << Int32(8)
                                )
                                y_kb_idx = (
                                    act_tok * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb
                                )
                                b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                                    ws_base
                                    + Int64(
                                        self._ws_off_y_fp8_ptx
                                        if cutlass.const_expr(self.canonical_presplit)
                                        else self._ws_off_y_fp8_b12x
                                    )
                                    + Int64((y_kb_idx * Int32(4) + q) * Int32(8))
                                    * Int64(4)
                                )
                                sfb = _ld_global_ca_u32(
                                    ws_base
                                    + Int64(self._ws_off_y_sf_u32)
                                    + Int64(y_kb_idx) * Int64(4)
                                )
                                w_k_ptr = (
                                    w_base_bytes
                                    + Int64(kb * Int32(4)) * w_kb_stride_bytes
                                )
                                bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(w_k_ptr)
                                self.csf_w13_reader.decode_compact_1bit_words(
                                    w13_sfb.iterator,
                                    my_slot,
                                    my_bounds_smem,
                                    kb,
                                    csf_bases_packed,
                                    csf_r0,
                                    sfa_words,
                                    row_stride=16,
                                    n_fragments=2,
                                    half_offset=csf_half_offset,
                                    hoist_bounds=(self.ctas_per_sm == 1),
                                )
                                sfa0 = sfa_words[0]
                                sfa1 = sfa_words[1]

                                b_pairs = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                                for s in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(s < 3):
                                        nbw0, nbw1, nbw2, nbw3 = ld_global_cs_v4_u32_ro(
                                            w_k_ptr + Int64(s + 1) * w_kb_stride_bytes
                                        )
                                    w0, w2 = self._unpack_e2m1x8(bw0)
                                    w1, w3 = self._unpack_e2m1x8(bw1)
                                    a00, a01, a02, a03 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a00,
                                            a01,
                                            a02,
                                            a03,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs[s][0],
                                            b_pairs[s][1],
                                            sfa0,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                    w0, w2 = self._unpack_e2m1x8(bw2)
                                    w1, w3 = self._unpack_e2m1x8(bw3)
                                    a10, a11, a12, a13 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a10,
                                            a11,
                                            a12,
                                            a13,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs[s][0],
                                            b_pairs[s][1],
                                            sfa1,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                    if cutlass.const_expr(s < 3):
                                        bw0, bw1, bw2, bw3 = nbw0, nbw1, nbw2, nbw3
                                kb_off = kb_off + kb_step_csf
                            kb_base = next_kb_base
                            stage = stage ^ Int32(1)
                        # Sync unconditionally: both sk == 1 and sk > 1 write the
                        # ffn_only FC1 epilogue into smem_base.
                        cute.arch.sync_threads()
                else:
                    kb_step = Int32(1) if two_tile != Int32(0) else Int32(2)
                    kb = kb_begin + (Int32(0) if two_tile != Int32(0) else k_half)
                    while kb < kb_end:
                        y_kb_idx = act_tok * Int32(PERSISTENT_FFN_HIDDEN_K128) + kb
                        sfb = _ld_global_ca_u32(
                            ws_base
                            + Int64(self._ws_off_y_sf_u32)
                            + Int64(y_kb_idx) * Int64(4)
                        )
                        sfa_k_ptr = sfa0_base_bytes + Int64(kb) * sf_kb_stride_bytes
                        sfa0 = ld_global_cs_u32_ro(sfa_k_ptr)
                        sfa1 = ld_global_cs_u32_ro(sfa_k_ptr + Int64(64))
                        w_k_ptr = (
                            w_base_bytes + Int64(kb * Int32(4)) * w_kb_stride_bytes
                        )
                        b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                            ws_base
                            + Int64(
                                self._ws_off_y_fp8_ptx
                                if cutlass.const_expr(self.canonical_presplit)
                                else self._ws_off_y_fp8_b12x
                            )
                            + Int64((y_kb_idx * Int32(4) + q) * Int32(8)) * Int64(4)
                        )
                        bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(w_k_ptr)
                        b_pairs = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                        for s in cutlass.range_constexpr(4):
                            if cutlass.const_expr(s < 3):
                                nbw0, nbw1, nbw2, nbw3 = ld_global_cs_v4_u32_ro(
                                    w_k_ptr + Int64(s + 1) * w_kb_stride_bytes
                                )
                            w0, w2 = self._unpack_e2m1x8(bw0)
                            w1, w3 = self._unpack_e2m1x8(bw1)
                            a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                a00,
                                a01,
                                a02,
                                a03,
                                w0,
                                w1,
                                w2,
                                w3,
                                b_pairs[s][0],
                                b_pairs[s][1],
                                sfa0,
                                sfb,
                                s,
                                s,
                            )
                            w0, w2 = self._unpack_e2m1x8(bw2)
                            w1, w3 = self._unpack_e2m1x8(bw3)
                            a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                a10,
                                a11,
                                a12,
                                a13,
                                w0,
                                w1,
                                w2,
                                w3,
                                b_pairs[s][0],
                                b_pairs[s][1],
                                sfa1,
                                sfb,
                                s,
                                s,
                            )
                            if cutlass.const_expr(s < 3):
                                bw0, bw1, bw2, bw3 = nbw0, nbw1, nbw2, nbw3
                        kb = kb + kb_step

                # Canonical smem proj: 0 = GATE (b12x proj=1), 1 = UP (b12x proj=0)
                canon_proj = Int32(1) - proj
                if cutlass.const_expr(self.full_tail) and sk > Int32(1):
                    # Direct-register red.global.add.v4.f32 into FP32 hacc + direct-register
                    # finish_r1 SwiGLU/quant (ZERO SMEM k_half roundtrip, ZERO SMEM hacc reload,
                    # cuts epilogue barriers from 7 -> 3 on M=1, M=6, and Draft!).
                    tile_id = g_idx * Int32(self.inter_half_tiles) + half_tile
                    dst_p = (
                        ws_base
                        + Int64(self._ws_off_fc1_partials)
                        + Int64(tile_id) * Int64(2 * self.span * 64 * 4)
                    )
                    v0, v1, v2, v3 = _transpose_mma_16x8(a00, a01, a02, a03, lane)
                    u0, u1, u2, u3 = _transpose_mma_16x8(a10, a11, a12, a13, lane)
                    ent_idx = (
                        (tt << Int32(3))
                        + ((lane & Int32(3)) << Int32(1))
                        + ((lane >> Int32(2)) & Int32(1))
                    )
                    if ent_idx < cnt:
                        row_q = (
                            (n32_off << Int32(5))
                            + ((lane >> Int32(4)) << Int32(2))
                            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                        )
                        dst_h = dst_p + Int64(
                            (canon_proj * Int32(self.span) + ent_idx) * Int32(64)
                            + row_q
                        ) * Int64(4)
                        red_global_add_v4_f32(dst_h, v0, v1, v2, v3)
                        red_global_add_v4_f32(dst_h + Int64(64), u0, u1, u2, u3)
                    cute.arch.sync_threads()

                    if tid == Int32(0):
                        fc1_arr_addr = (
                            ws_base
                            + Int64(self._ws_off_fc1_tile_arrive)
                            + Int64(tile_id) * Int64(4)
                        )
                        prev_fc1 = atom_add_acq_rel_gpu_i32(fc1_arr_addr, Int32(1))
                        if prev_fc1 == sk - Int32(1):
                            st_global_cg_i32(fc1_arr_addr, Int32(0))
                            st_shared_i32(smem_flag, Int32(1))
                        else:
                            st_shared_i32(smem_flag, Int32(0))
                    cute.arch.sync_threads()

                    if ld_shared_i32(smem_flag) == Int32(1):
                        total_items = cnt << Int32(1)
                        item = warp
                        while item < total_items:
                            row_i = item >> Int32(1)
                            sub_i = item & Int32(1)
                            pair = _ld_global_ca_i32(
                                routes_base + Int64(row_i) * Int64(4)
                            )
                            _swiglu_and_quant_32_gmem_clear(
                                dst_p + Int64(row_i * Int32(64)) * Int64(4),
                                dst_p
                                + Int64((Int32(self.span) + row_i) * Int32(64))
                                * Int64(4),
                                ws_base
                                + Int64(self._ws_off_inter_fp8_b12x)
                                + Int64(pair * Int32(self.inter_k128_ceil * 32))
                                * Int64(4),
                                ws_base
                                + Int64(self._ws_off_inter_sf)
                                + Int64(pair * Int32(_INTER_SF_ROW_STRIDE)),
                                half_tile,
                                sub_i,
                                lane,
                                swiglu_limit,
                                b12x_order=(not self.canonical_presplit),
                            )
                            item = item + Int32(PERSISTENT_FFN_WARPS)
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            nt_addr = (
                                ws_base
                                + Int64(self._ws_off_expert_nt_done)
                                + Int64(g_idx) * Int64(4)
                            )
                            prev_nt = atom_add_acq_rel_gpu_i32(nt_addr, Int32(1))
                            if prev_nt == Int32(self.inter_half_tiles - 1):
                                st_global_cg_i32(nt_addr, Int32(0))
                                st_release_gpu_u32(
                                    ws_base
                                    + Int64(self._ws_off_entry_fc1_ready)
                                    + Int64(g_idx) * Int64(4),
                                    Uint32(1),
                                )
                                atom_add_acq_rel_gpu_i32(
                                    ws_base + Int64(self._ws_off_fc1_all_done),
                                    Int32(1),
                                )
                else:
                    v0, v1, v2, v3 = _transpose_mma_16x8(a00, a01, a02, a03, lane)
                    u0, u1, u2, u3 = _transpose_mma_16x8(a10, a11, a12, a13, lane)
                    ent_idx = (
                        (tt << Int32(3))
                        + ((lane & Int32(3)) << Int32(1))
                        + ((lane >> Int32(2)) & Int32(1))
                    )
                    row_q = (
                        (n32_off << Int32(5))
                        + ((lane >> Int32(4)) << Int32(2))
                        + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                    )
                    s_off = smem_base + (
                        ((canon_proj * Int32(self.span) + ent_idx) * Int32(64) + row_q)
                        << Int32(2)
                    )
                    if two_tile != Int32(0):
                        if ent_idx < cnt:
                            st_shared_v4_f32(s_off, v0, v1, v2, v3)
                            st_shared_v4_f32(s_off + Int32(64), u0, u1, u2, u3)
                        cute.arch.sync_threads()
                    else:
                        if k_half == Int32(0):
                            if ent_idx < cnt:
                                st_shared_v4_f32(s_off, v0, v1, v2, v3)
                                st_shared_v4_f32(s_off + Int32(64), u0, u1, u2, u3)
                        cute.arch.sync_threads()
                        if k_half == Int32(1):
                            if ent_idx < cnt:
                                sv0, sv1, sv2, sv3 = ld_shared_v4_f32(s_off)
                                su0, su1, su2, su3 = ld_shared_v4_f32(s_off + Int32(64))
                                st_shared_v4_f32(
                                    s_off, sv0 + v0, sv1 + v1, sv2 + v2, sv3 + v3
                                )
                                st_shared_v4_f32(
                                    s_off + Int32(64),
                                    su0 + u0,
                                    su1 + u1,
                                    su2 + u2,
                                    su3 + u3,
                                )
                        cute.arch.sync_threads()

                    # sk == 1 skips global fc1_partials completely -> SMEM-direct SwiGLU!
                    run_swiglu = Int32(1) if sk == Int32(1) else Int32(0)
                    if cutlass.const_expr(not self.full_tail):
                        if sk > Int32(1):
                            tile_id = g_idx * Int32(self.inter_half_tiles) + half_tile
                            cnt16 = cnt << Int32(4)
                            total_v4 = cnt << Int32(5)
                            p_slot = tile_id * sk + k_split
                            dst_p = (
                                ws_base
                                + Int64(self._ws_off_fc1_partials)
                                + Int64(p_slot) * Int64(2 * self.span * 64 * 4)
                            )
                            v_idx = tid
                            while v_idx < total_v4:
                                p_i = Int32(0)
                                rem_i = v_idx
                                if rem_i >= cnt16:
                                    p_i = Int32(1)
                                    rem_i = rem_i - cnt16
                                r_m = rem_i >> Int32(4)
                                c4 = rem_i & Int32(15)
                                elem_bytes = (
                                    (p_i * Int32(self.span) + r_m) * Int32(16) + c4
                                ) << Int32(4)
                                v0, v1, v2, v3 = ld_shared_v4_f32(
                                    smem_base + elem_bytes
                                )
                                st_global_v4_f32(
                                    dst_p + Int64(elem_bytes), v0, v1, v2, v3
                                )
                                v_idx = v_idx + Int32(PERSISTENT_FFN_THREADS)
                            cute.arch.sync_threads()

                            if tid == Int32(0):
                                fc1_arr_addr = (
                                    ws_base
                                    + Int64(self._ws_off_fc1_tile_arrive)
                                    + Int64(tile_id) * Int64(4)
                                )
                                prev_fc1 = atom_add_acq_rel_gpu_i32(
                                    fc1_arr_addr, Int32(1)
                                )
                                if prev_fc1 == sk - Int32(1):
                                    st_global_cg_i32(fc1_arr_addr, Int32(0))
                                    st_shared_i32(smem_flag, Int32(1))
                                else:
                                    st_shared_i32(smem_flag, Int32(0))
                            cute.arch.sync_threads()

                            if ld_shared_i32(smem_flag) == Int32(1):
                                v_idx = tid
                                while v_idx < total_v4:
                                    p_i = Int32(0)
                                    rem_i = v_idx
                                    if rem_i >= cnt16:
                                        p_i = Int32(1)
                                        rem_i = rem_i - cnt16
                                    r_m = rem_i >> Int32(4)
                                    c4 = rem_i & Int32(15)
                                    elem_bytes = (
                                        (p_i * Int32(self.span) + r_m) * Int32(16) + c4
                                    ) << Int32(4)
                                    slot_ptr = (
                                        ws_base
                                        + Int64(self._ws_off_fc1_partials)
                                        + Int64(tile_id * sk)
                                        * Int64(2 * self.span * 64 * 4)
                                        + Int64(elem_bytes)
                                    )
                                    s0 = Float32(0.0)
                                    s1 = Float32(0.0)
                                    s2 = Float32(0.0)
                                    s3 = Float32(0.0)
                                    sp = Int32(0)
                                    while sp < sk:
                                        fv0, fv1, fv2, fv3 = ld_global_cg_v4_f32(
                                            slot_ptr
                                        )
                                        s0 = s0 + fv0
                                        s1 = s1 + fv1
                                        s2 = s2 + fv2
                                        s3 = s3 + fv3
                                        slot_ptr = slot_ptr + Int64(
                                            2 * self.span * 64 * 4
                                        )
                                        sp = sp + Int32(1)
                                    st_shared_v4_f32(
                                        smem_base + elem_bytes, s0, s1, s2, s3
                                    )
                                    v_idx = v_idx + Int32(PERSISTENT_FFN_THREADS)
                                cute.arch.sync_threads()
                                run_swiglu = Int32(1)

                    if run_swiglu != Int32(0):
                        r_pass = Int32(0)
                        while r_pass < cnt:
                            row_i = r_pass + warp
                            if row_i < cnt:
                                pair = _ld_global_ca_i32(
                                    routes_base + Int64(row_i) * Int64(4)
                                )
                                _swiglu_and_quant_64(
                                    smem_base + ((row_i * Int32(64)) << Int32(2)),
                                    smem_base
                                    + (
                                        ((Int32(self.span) + row_i) * Int32(64))
                                        << Int32(2)
                                    ),
                                    ws_base
                                    + Int64(self._ws_off_inter_fp8_b12x)
                                    + Int64(pair * Int32(self.inter_k128_ceil * 32))
                                    * Int64(4),
                                    ws_base
                                    + Int64(self._ws_off_inter_sf)
                                    + Int64(pair * Int32(_INTER_SF_ROW_STRIDE)),
                                    half_tile,
                                    lane,
                                    swiglu_limit,
                                    b12x_order=(not self.canonical_presplit),
                                    fast_rcp=self.full_tail,
                                )
                            r_pass = r_pass + Int32(PERSISTENT_FFN_WARPS)
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            nt_addr = (
                                ws_base
                                + Int64(self._ws_off_expert_nt_done)
                                + Int64(g_idx) * Int64(4)
                            )
                            prev_nt = atom_add_acq_rel_gpu_i32(nt_addr, Int32(1))
                            if prev_nt == Int32(self.inter_half_tiles - 1):
                                st_global_cg_i32(nt_addr, Int32(0))
                                st_release_gpu_u32(
                                    ws_base
                                    + Int64(self._ws_off_entry_fc1_ready)
                                    + Int64(g_idx) * Int64(4),
                                    Uint32(1),
                                )
                                atom_add_acq_rel_gpu_i32(
                                    ws_base + Int64(self._ws_off_fc1_all_done),
                                    Int32(1),
                                )
                if cutlass.const_expr(self.full_tail):
                    if total_fc1 <= Int32(self.grid_ctas):
                        fc1_active = Int32(0)

        # =====================================================================
        # PHASE 3: Chunk-Pipelined Routed FC2 -> J_XF (Push-v2 AR + Post-mHC)
        # =====================================================================
        if cutlass.const_expr(self.full_tail):
            tid = read_tid_x_barrier()
            warp = cute.arch.make_warp_uniform(tid >> Int32(5))
            lane = tid & Int32(31)
            g = lane >> Int32(2)
            q = lane & Int32(3)
        ng = _ld_global_ca_i32(ws_base + Int64(self._ws_off_num_groups))
        m_live_fc2 = ld_shared_i32(smem_mlive)
        live_tgs_fc2 = (
            (Int32(1) if m_live_fc2 > Int32(0) else Int32(0))
            if cutlass.const_expr(self.max_tgs == 1)
            else (
                (m_live_fc2 + Int32(self.tg_size - 1)) // Int32(self.tg_size)
                if m_live_fc2 > Int32(0)
                else Int32(0)
            )
        )
        # =====================================================================
        # PHASE 3A: Shared Expert Down (SH2) — overlaps directly with FC2!
        # Only CTAs claiming an SH2 tile check sh_gu_ready (already done by FC1
        # completion); all remaining CTAs fall straight through to FC2!
        # =====================================================================
        total_sh_dn = (
            Int32(0)
            if m_live_fc2 == Int32(0)
            else live_tgs_fc2 * Int32(PERSISTENT_FFN_FC2_OUT_TILES)
        )
        total_fc2 = (
            ng * Int32(PERSISTENT_FFN_FC2_OUT_TILES)
            if ng > Int32(0)
            else Int32(PUSH_V2_CHUNKS)
        )
        # Single-wave lock-free SH2+FC2 overlap ONLY when FC1 is <= 1 wave AND SH2+FC2 fit in 1 wave
        # (e.g. M=1: 0 cursor atomics, SH2 & FC2 run 100% in parallel!).
        # When FC1 > 1 wave (M>=2), dynamic cursors let early-exiting FC1 CTAs pipeline chunk 0..39 immediately!
        lockfree_p3 = (
            Int32(1)
            if (
                cutlass.const_expr(self.full_tail and self.max_rows == 8)
                and total_fc1 <= Int32(self.grid_ctas)
                and (total_sh_dn + total_fc2) <= Int32(self.grid_ctas)
            )
            else Int32(0)
        )
        if total_sh_dn > Int32(0):
            sh_dn_vals_base = get_ptr_as_int64(sh_dn_vals, Int64(0))
            sh_dn_sfa_base = get_ptr_as_int64(sh_dn_scale_mma, Int64(0))
            if lockfree_p3 != Int32(0):
                if bid < total_sh_dn:
                    if tid == Int32(0):
                        spin_wait_ge_u32(
                            ws_base + Int64(self._ws_off_sh_gu_ready), Uint32(1)
                        )
                    cute.arch.sync_threads()
                    self._run_shared_down_tile(
                        ws_base,
                        sh_dn_vals_base,
                        sh_dn_sfa_base,
                        sh_dn_k_stride,
                        smem_base,
                        tid,
                        warp,
                        lane,
                        g,
                        q,
                        Int32(0),
                        bid,
                        m_live_fc2,
                        live_tgs_fc2,
                        steer_scale,
                        steer_dir,
                    )
            else:
                smem_task_sh2 = smem_base + Int32(self._smem_task_sh2_off)
                sh_gu_waited = Int32(0)
                sh2_active = Int32(1)
                while sh2_active != Int32(0):
                    if tid == Int32(0):
                        t_sd = total_sh_dn
                        if ld_relaxed_gpu_u32(
                            ws_base + Int64(self._ws_off_sh_dn_cursor)
                        ) < total_sh_dn.to(Uint32):
                            t_sd = atom_add_acq_rel_gpu_i32(
                                ws_base + Int64(self._ws_off_sh_dn_cursor), Int32(1)
                            )
                        st_shared_i32(smem_task_sh2, t_sd)
                    cute.arch.sync_threads()
                    sd_t = ld_shared_i32(smem_task_sh2)
                    if sd_t >= total_sh_dn:
                        sh2_active = Int32(0)
                    else:
                        if sh_gu_waited == Int32(0):
                            if tid == Int32(0):
                                spin_wait_ge_u32(
                                    ws_base + Int64(self._ws_off_sh_gu_ready),
                                    Uint32(1),
                                )
                            cute.arch.sync_threads()
                            sh_gu_waited = Int32(1)
                        if cutlass.const_expr(self.max_tgs == 1):
                            sd_tg = Int32(0)
                            sd_ot = sd_t
                        else:
                            # L2 weight reuse of sh_dn across token groups (tg inner to ot!)
                            sd_tg = sd_t % live_tgs_fc2
                            sd_ot = sd_t // live_tgs_fc2
                        self._run_shared_down_tile(
                            ws_base,
                            sh_dn_vals_base,
                            sh_dn_sfa_base,
                            sh_dn_k_stride,
                            smem_base,
                            tid,
                            warp,
                            lane,
                            g,
                            q,
                            sd_tg,
                            sd_ot,
                            m_live_fc2,
                            live_tgs_fc2,
                            steer_scale,
                            steer_dir,
                        )

        # Chunk-major FC2 overlaps J_XF Push-v2 AllReduce for completed chunks with FC2!
        # Break LICM live ranges from SH2 (especially N=576 unrolled tail) before FC2,
        # and encode lock-free single-iter directly in fc2_active (2=lock-free, 1=cursor, 0=done).
        tid = read_tid_x_barrier()
        warp = cute.arch.make_warp_uniform(tid >> Int32(5))
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        q = lane & Int32(3)
        t_c2 = Int32(0)
        t_c2_end = Int32(0)
        fc1_all_ready = Int32(0)
        fc2_active = Int32(1)
        smem_task_fc2 = smem_base + Int32(self._smem_task_fc2_off)
        smem_batch_end = smem_base + Int32(self._smem_batch_end_off)
        smem_fc1_ready = smem_base + Int32(self._smem_fc1_ready_off)
        if lockfree_p3 != Int32(0):
            t_c2 = bid - total_sh_dn
            if t_c2 < Int32(0) or t_c2 >= total_fc2:
                fc2_active = Int32(0)
            else:
                t_c2_end = t_c2 + Int32(1)
                fc2_active = Int32(2)
        while fc2_active != Int32(0):
            if fc2_active == Int32(2):
                if ng > Int32(0):
                    if tid == Int32(0):
                        g_w_fc2 = t_c2 % ng
                        spin_wait_ge_u32(
                            ws_base
                            + Int64(self._ws_off_entry_fc1_ready)
                            + Int64(g_w_fc2) * Int64(4),
                            Uint32(1),
                        )
                    cute.arch.sync_threads()
                fc2_active = Int32(0)
            else:
                if t_c2 >= t_c2_end:
                    if tid == Int32(0):
                        cur_est = ld_relaxed_gpu_u32(
                            ws_base + Int64(self._ws_off_fc2_cursor)
                        ).to(Int32)
                        t_b0 = total_fc2
                        t_b1 = total_fc2
                        all_rdy = Int32(1)
                        if cur_est < total_fc2:
                            b_sz = Int32(1)
                            if cutlass.const_expr(not self.full_tail):
                                rem_fc2 = total_fc2 - cur_est
                                if ng > Int32(0) and rem_fc2 > Int32(
                                    self.grid_ctas * 2
                                ):
                                    b_sz = (
                                        Int32(4)
                                        if rem_fc2 > Int32(self.grid_ctas * 4)
                                        else Int32(2)
                                    )
                            t_b0 = atom_add_acq_rel_gpu_i32(
                                ws_base + Int64(self._ws_off_fc2_cursor), b_sz
                            )
                            t_b1 = cutlass.min(t_b0 + b_sz, total_fc2)
                            all_rdy = fc1_all_ready
                            if (
                                all_rdy == Int32(0)
                                and t_b0 < total_fc2
                                and ng > Int32(0)
                            ):
                                if ld_acquire_gpu_u32(
                                    ws_base + Int64(self._ws_off_fc1_all_done)
                                ) >= ng.to(Uint32):
                                    all_rdy = Int32(1)
                                else:
                                    g_w_fc2 = t_b0 % ng
                                    spin_wait_ge_u32(
                                        ws_base
                                        + Int64(self._ws_off_entry_fc1_ready)
                                        + Int64(g_w_fc2) * Int64(4),
                                        Uint32(1),
                                    )
                        st_shared_i32(smem_task_fc2, t_b0)
                        st_shared_i32(smem_batch_end, t_b1)
                        st_shared_i32(smem_fc1_ready, all_rdy)
                    cute.arch.sync_threads()
                    t_c2 = ld_shared_i32(smem_task_fc2)
                    t_c2_end = ld_shared_i32(smem_batch_end)
                    fc1_all_ready = ld_shared_i32(smem_fc1_ready)
                else:
                    if ng > Int32(0) and fc1_all_ready == Int32(0):
                        if tid == Int32(0):
                            g_w_fc2 = t_c2 % ng
                            spin_wait_ge_u32(
                                ws_base
                                + Int64(self._ws_off_entry_fc1_ready)
                                + Int64(g_w_fc2) * Int64(4),
                                Uint32(1),
                            )
                        cute.arch.sync_threads()
            if t_c2 >= total_fc2:
                fc2_active = Int32(0)
            else:
                ot = t_c2 if ng == Int32(0) else (t_c2 // ng)
                run_xf = Int32(1)
                if ng == Int32(0):
                    # Sync before the next FC2 batch overwrites smem_task_fc2.
                    cute.arch.sync_threads()
                else:
                    w2_rp_base = get_ptr_as_int64(w2_rp, Int64(0))
                    w2_sfb_base = get_ptr_as_int64(w2_sfb, Int64(0))
                    g_idx = t_c2 % ng

                    expert = _ld_global_ca_i32(
                        ws_base
                        + Int64(self._ws_off_entry_expert)
                        + Int64(g_idx) * Int64(4)
                    )
                    chunk_e = _ld_global_ca_i32(
                        ws_base
                        + Int64(self._ws_off_entry_chunk)
                        + Int64(g_idx) * Int64(4)
                    )
                    tot_e = _ld_global_ca_i32(
                        ws_base + Int64(self._ws_off_ecount) + Int64(expert) * Int64(4)
                    )
                    chunk_off_e = chunk_e << Int32(self.log2_span)
                    cnt = cutlass.min(Int32(self.span), tot_e - chunk_off_e)
                    routes_base = (
                        ws_base
                        + Int64(self._ws_off_table_routes)
                        + Int64(expert * Int32(self.max_rows) + chunk_off_e) * Int64(4)
                    )

                    k_half = warp >> Int32(2)
                    n32 = warp & Int32(3)
                    two_tile = (
                        Int32(1)
                        if (cutlass.const_expr(self.span == 16) and cnt > Int32(8))
                        else Int32(0)
                    )
                    tt = k_half if two_tile != Int32(0) else Int32(0)
                    idx_in_ent = tt * Int32(8) + g
                    if idx_in_ent >= cnt:
                        idx_in_ent = cnt - Int32(1)
                    pair_g = _ld_global_ca_i32(
                        routes_base + Int64(idx_in_ent) * Int64(4)
                    )

                    n8_0 = n32 * Int32(4) + (lane & Int32(1))
                    n8_1 = n8_0 + Int32(2)
                    sfa0_idx = n8_0 * Int32(8) + g
                    sfa1_idx = n8_1 * Int32(8) + g

                    inter_fp8_base = (
                        ws_base
                        + Int64(self._ws_off_inter_fp8_b12x)
                        + Int64(
                            pair_g * Int32(self.inter_k128_ceil * 32) + q * Int32(8)
                        )
                        * Int64(4)
                    )
                    inter_sf_base = (
                        ws_base
                        + Int64(self._ws_off_inter_sf)
                        + Int64(pair_g * Int32(_INTER_SF_ROW_STRIDE))
                    )

                    if cutlass.const_expr(self.n64_repack):
                        w2_tile_ptr = w2_rp_base + (
                            Int64(expert)
                            * Int64(PERSISTENT_FFN_HIDDEN * self.inter_k32 * 4)
                            + Int64(ot) * Int64(128 * self.inter_k32 * 4)
                            + Int64(n32 * Int32(128) + lane * Int32(4))
                        ) * Int64(4)
                        sf2_tile_ptr = (
                            w2_sfb_base
                            + Int64(expert)
                            * Int64(PERSISTENT_FFN_HIDDEN * self.inter_k32 // 4)
                            * Int64(4)
                            + Int64(ot) * Int64(128 * self.inter_k32)
                        )
                    else:
                        ot_256 = ot >> Int32(1)
                        ot_half_my = ot & Int32(1)
                        n32_in_256 = (ot_half_my << Int32(2)) + n32
                        n8_0_256 = (n32_in_256 << Int32(2)) + (lane & Int32(1))
                        n8_1_256 = n8_0_256 + Int32(2)
                        tile256_idx = Int64(expert) * Int64(
                            self.fc2_n256_tiles
                        ) + Int64(ot_256)
                        w2_tile_ptr = (
                            w2_rp_base
                            + tile256_idx * Int64(self.inter_k128_ceil * 4096 * 4)
                            + Int64(n32_in_256 * Int32(128) + lane * Int32(4))
                            * Int64(4)
                        )
                        sf2_tile_ptr = w2_sfb_base + tile256_idx * Int64(
                            self.inter_k128_ceil * 256 * 4
                        )
                        sfa0_idx = n8_0_256 * Int32(8) + g
                        sfa1_idx = n8_1_256 * Int32(8) + g

                    pre_sfb = Uint32(0)
                    pre_bw0 = Uint32(0)
                    pre_bw1 = Uint32(0)
                    pre_bw2 = Uint32(0)
                    pre_bw3 = Uint32(0)
                    pre_b0 = Uint32(0)
                    pre_b1 = Uint32(0)
                    pre_b2 = Uint32(0)
                    pre_b3 = Uint32(0)
                    pre_b4 = Uint32(0)
                    pre_b5 = Uint32(0)
                    pre_b6 = Uint32(0)
                    pre_b7 = Uint32(0)

                    csf_fc2_r0 = Int32(0)
                    csf_fc2_bases = Uint32(0)
                    csf_fc2_sfa = cute.make_rmem_tensor((2,), Uint32)
                    if cutlass.const_expr(self.csf_inline):
                        csf_fc2_r0 = n8_0 * Int32(8) + g
                        l2_policy_fc2 = create_l2_evict_first_policy()
                        if warp < Int32(self.inter_k128_ceil):
                            self.csf_down_reader.stage_compact_1bit_codes(
                                w2_sfb.iterator,
                                expert,
                                smem_csf_slots + (warp << Int32(8)),
                                lane,
                                (Int32(0), ot, warp),
                                l2_policy=l2_policy_fc2,
                            )
                        if cutlass.const_expr(self.inter_k128_ceil > 8):
                            k128_hi = warp + Int32(8)
                            if k128_hi < Int32(self.inter_k128_ceil):
                                self.csf_down_reader.stage_compact_1bit_codes(
                                    w2_sfb.iterator,
                                    expert,
                                    smem_csf_slots + (k128_hi << Int32(8)),
                                    lane,
                                    (Int32(0), ot, k128_hi),
                                    l2_policy=l2_policy_fc2,
                                )
                        self.csf_down_reader.prefetch_column_bounds_smem(
                            w2_sfb.iterator,
                            expert,
                            ot,
                            smem_csf_bounds_p0,
                            tid,
                            num_threads=32,
                            sync_warp_after=False,
                        )
                        csf_fc2_bases = self.csf_down_reader.load_lane_bases_packed(
                            w2_sfb.iterator,
                            expert,
                            ot,
                            csf_fc2_r0,
                            row_stride=16,
                            n_fragments=2,
                        )
                        cute.arch.sync_threads()
                        if warp < Int32(self.inter_k128_ceil):
                            self.csf_down_reader.stage_compact_1bit_exceptions(
                                w2_sfb.iterator,
                                smem_csf_slots + (warp << Int32(8)),
                                lane,
                                warp,
                                bounds_smem=smem_csf_bounds_p0,
                                l2_policy=l2_policy_fc2,
                            )
                        if cutlass.const_expr(self.inter_k128_ceil > 8):
                            k128_hi = warp + Int32(8)
                            if k128_hi < Int32(self.inter_k128_ceil):
                                self.csf_down_reader.stage_compact_1bit_exceptions(
                                    w2_sfb.iterator,
                                    smem_csf_slots + (k128_hi << Int32(8)),
                                    lane,
                                    k128_hi,
                                    bounds_smem=smem_csf_bounds_p0,
                                    l2_policy=l2_policy_fc2,
                                )
                        cute.arch.cp_async_commit_group()
                        if cutlass.const_expr(not self.n64_repack):
                            if two_tile == Int32(0):
                                # Overlap slice-0 HBM w2_rp + inter_fp8 loads with CSF cp.async.
                                sl0_pre = (
                                    Int32(0)
                                    if k_half == Int32(0)
                                    else Int32(self.inter_k128_h0)
                                )
                                pre_sfb = _ld_global_ca_u32(
                                    inter_sf_base + Int64(sl0_pre) * Int64(4)
                                )
                                pre_bw0, pre_bw1, pre_bw2, pre_bw3 = (
                                    ld_global_cs_v4_u32_ro(
                                        w2_tile_ptr + Int64(sl0_pre) * Int64(4096 * 4)
                                    )
                                )
                                (
                                    pre_b0,
                                    pre_b1,
                                    pre_b2,
                                    pre_b3,
                                    pre_b4,
                                    pre_b5,
                                    pre_b6,
                                    pre_b7,
                                ) = ld_global_ca_v8_u32(
                                    inter_fp8_base + Int64(sl0_pre) * Int64(32 * 4)
                                )
                        else:
                            # n64_repack: overlap slice-0 w2_rp + inter_fp8 loads with CSF cp.async.
                            if two_tile != Int32(0) or k_half == Int32(0):
                                pre_sfb = _ld_global_ca_u32(inter_sf_base)
                                pre_bw0, pre_bw1, pre_bw2, pre_bw3 = (
                                    ld_global_cs_v4_u32_ro(w2_tile_ptr)
                                )
                                (
                                    pre_b0,
                                    pre_b1,
                                    pre_b2,
                                    pre_b3,
                                    pre_b4,
                                    pre_b5,
                                    pre_b6,
                                    pre_b7,
                                ) = ld_global_ca_v8_u32(inter_fp8_base)
                            else:
                                pre_sfb = _ld_global_ca_u32(
                                    inter_sf_base + Int64(2 * 4)
                                )
                                pre_bw0, pre_bw1, pre_bw2, pre_bw3 = (
                                    ld_global_cs_v4_u32_ro(
                                        w2_tile_ptr + Int64((2 * 2048 + 512) * 4)
                                    )
                                )
                                (
                                    pre_b0,
                                    pre_b1,
                                    pre_b2,
                                    pre_b3,
                                    pre_b4,
                                    pre_b5,
                                    pre_b6,
                                    pre_b7,
                                ) = ld_global_ca_v8_u32(
                                    inter_fp8_base + Int64(2 * 32 * 4)
                                )
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_threads()

                    a00 = Float32(0.0)
                    a01 = Float32(0.0)
                    a02 = Float32(0.0)
                    a03 = Float32(0.0)
                    a10 = Float32(0.0)
                    a11 = Float32(0.0)
                    a12 = Float32(0.0)
                    a13 = Float32(0.0)

                    if cutlass.const_expr(not self.n64_repack):
                        if cutlass.const_expr(self.csf_inline):
                            if two_tile == Int32(0):
                                if cutlass.const_expr(
                                    self.inter_k128_h0 == self.inter_k128_h1
                                ):
                                    for sl_off in cutlass.range_constexpr(
                                        self.inter_k128_h0
                                    ):
                                        k128_sl = k_half * Int32(
                                            self.inter_k128_h0
                                        ) + Int32(sl_off)
                                        w_sl_ptr = w2_tile_ptr + Int64(k128_sl) * Int64(
                                            4096 * 4
                                        )
                                        if cutlass.const_expr(sl_off == 0):
                                            sfb = pre_sfb
                                            bw0, bw1, bw2, bw3 = (
                                                pre_bw0,
                                                pre_bw1,
                                                pre_bw2,
                                                pre_bw3,
                                            )
                                            b0, b1, b2, b3, b4, b5, b6, b7 = (
                                                pre_b0,
                                                pre_b1,
                                                pre_b2,
                                                pre_b3,
                                                pre_b4,
                                                pre_b5,
                                                pre_b6,
                                                pre_b7,
                                            )
                                        else:
                                            sfb = _ld_global_ca_u32(
                                                inter_sf_base
                                                + Int64(k128_sl) * Int64(4)
                                            )
                                            bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                                w_sl_ptr
                                            )
                                            b0, b1, b2, b3, b4, b5, b6, b7 = (
                                                ld_global_ca_v8_u32(
                                                    inter_fp8_base
                                                    + Int64(k128_sl) * Int64(32 * 4)
                                                )
                                            )
                                        self.csf_down_reader.decode_compact_1bit_words(
                                            w2_sfb.iterator,
                                            smem_csf_slots + (k128_sl << Int32(8)),
                                            smem_csf_bounds_p0,
                                            k128_sl,
                                            csf_fc2_bases,
                                            csf_fc2_r0,
                                            csf_fc2_sfa,
                                            row_stride=16,
                                            n_fragments=2,
                                            hoist_bounds=(self.ctas_per_sm == 1),
                                        )
                                        sfa0 = csf_fc2_sfa[0]
                                        sfa1 = csf_fc2_sfa[1]
                                        b_pairs_fc2 = (
                                            (b0, b1),
                                            (b2, b3),
                                            (b4, b5),
                                            (b6, b7),
                                        )
                                        for s in cutlass.range_constexpr(4):
                                            if cutlass.const_expr(s > 0):
                                                bw0, bw1, bw2, bw3 = (
                                                    ld_global_cs_v4_u32_ro(
                                                        w_sl_ptr + Int64(s * 1024 * 4)
                                                    )
                                                )
                                            w0, w2 = self._unpack_e2m1x8(bw0)
                                            w1, w3 = self._unpack_e2m1x8(bw1)
                                            a00, a01, a02, a03 = (
                                                mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                                    a00,
                                                    a01,
                                                    a02,
                                                    a03,
                                                    w0,
                                                    w1,
                                                    w2,
                                                    w3,
                                                    b_pairs_fc2[s][0],
                                                    b_pairs_fc2[s][1],
                                                    sfa0,
                                                    sfb,
                                                    s,
                                                    s,
                                                )
                                            )
                                            w0, w2 = self._unpack_e2m1x8(bw2)
                                            w1, w3 = self._unpack_e2m1x8(bw3)
                                            a10, a11, a12, a13 = (
                                                mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                                    a10,
                                                    a11,
                                                    a12,
                                                    a13,
                                                    w0,
                                                    w1,
                                                    w2,
                                                    w3,
                                                    b_pairs_fc2[s][0],
                                                    b_pairs_fc2[s][1],
                                                    sfa1,
                                                    sfb,
                                                    s,
                                                    s,
                                                )
                                            )
                                else:
                                    sl_start_c = (
                                        Int32(0)
                                        if k_half == Int32(0)
                                        else Int32(self.inter_k128_h0)
                                    )
                                    sl_end_c = (
                                        Int32(self.inter_k128_h0)
                                        if k_half == Int32(0)
                                        else Int32(self.inter_k128_ceil)
                                    )
                                    k128_sl = sl_start_c
                                    while k128_sl < sl_end_c:
                                        w_sl_ptr = w2_tile_ptr + Int64(k128_sl) * Int64(
                                            4096 * 4
                                        )
                                        sfb = pre_sfb
                                        bw0, bw1, bw2, bw3 = (
                                            pre_bw0,
                                            pre_bw1,
                                            pre_bw2,
                                            pre_bw3,
                                        )
                                        b0, b1, b2, b3, b4, b5, b6, b7 = (
                                            pre_b0,
                                            pre_b1,
                                            pre_b2,
                                            pre_b3,
                                            pre_b4,
                                            pre_b5,
                                            pre_b6,
                                            pre_b7,
                                        )
                                        if k128_sl != sl_start_c:
                                            sfb = _ld_global_ca_u32(
                                                inter_sf_base
                                                + Int64(k128_sl) * Int64(4)
                                            )
                                            bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                                w_sl_ptr
                                            )
                                            b0, b1, b2, b3, b4, b5, b6, b7 = (
                                                ld_global_ca_v8_u32(
                                                    inter_fp8_base
                                                    + Int64(k128_sl) * Int64(32 * 4)
                                                )
                                            )
                                        self.csf_down_reader.decode_compact_1bit_words(
                                            w2_sfb.iterator,
                                            smem_csf_slots + (k128_sl << Int32(8)),
                                            smem_csf_bounds_p0,
                                            k128_sl,
                                            csf_fc2_bases,
                                            csf_fc2_r0,
                                            csf_fc2_sfa,
                                            row_stride=16,
                                            n_fragments=2,
                                            hoist_bounds=(self.ctas_per_sm == 1),
                                        )
                                        sfa0 = csf_fc2_sfa[0]
                                        sfa1 = csf_fc2_sfa[1]
                                        b_pairs_fc2 = (
                                            (b0, b1),
                                            (b2, b3),
                                            (b4, b5),
                                            (b6, b7),
                                        )
                                        for s in cutlass.range_constexpr(4):
                                            if cutlass.const_expr(s > 0):
                                                bw0, bw1, bw2, bw3 = (
                                                    ld_global_cs_v4_u32_ro(
                                                        w_sl_ptr + Int64(s * 1024 * 4)
                                                    )
                                                )
                                            w0, w2 = self._unpack_e2m1x8(bw0)
                                            w1, w3 = self._unpack_e2m1x8(bw1)
                                            a00, a01, a02, a03 = (
                                                mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                                    a00,
                                                    a01,
                                                    a02,
                                                    a03,
                                                    w0,
                                                    w1,
                                                    w2,
                                                    w3,
                                                    b_pairs_fc2[s][0],
                                                    b_pairs_fc2[s][1],
                                                    sfa0,
                                                    sfb,
                                                    s,
                                                    s,
                                                )
                                            )
                                            w0, w2 = self._unpack_e2m1x8(bw2)
                                            w1, w3 = self._unpack_e2m1x8(bw3)
                                            a10, a11, a12, a13 = (
                                                mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                                    a10,
                                                    a11,
                                                    a12,
                                                    a13,
                                                    w0,
                                                    w1,
                                                    w2,
                                                    w3,
                                                    b_pairs_fc2[s][0],
                                                    b_pairs_fc2[s][1],
                                                    sfa1,
                                                    sfb,
                                                    s,
                                                    s,
                                                )
                                            )
                                        k128_sl = k128_sl + Int32(1)
                            else:
                                k128_sl = Int32(0)
                                while k128_sl < Int32(self.inter_k128_ceil):
                                    sfb = _ld_global_ca_u32(
                                        inter_sf_base + Int64(k128_sl) * Int64(4)
                                    )
                                    w_sl_ptr = w2_tile_ptr + Int64(k128_sl) * Int64(
                                        4096 * 4
                                    )
                                    b_sl_ptr = inter_fp8_base + Int64(k128_sl) * Int64(
                                        32 * 4
                                    )
                                    bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                        w_sl_ptr
                                    )
                                    b0, b1, b2, b3, b4, b5, b6, b7 = (
                                        ld_global_ca_v8_u32(b_sl_ptr)
                                    )
                                    self.csf_down_reader.decode_compact_1bit_words(
                                        w2_sfb.iterator,
                                        smem_csf_slots + (k128_sl << Int32(8)),
                                        smem_csf_bounds_p0,
                                        k128_sl,
                                        csf_fc2_bases,
                                        csf_fc2_r0,
                                        csf_fc2_sfa,
                                        row_stride=16,
                                        n_fragments=2,
                                        hoist_bounds=(self.ctas_per_sm == 1),
                                    )
                                    sfa0 = csf_fc2_sfa[0]
                                    sfa1 = csf_fc2_sfa[1]
                                    b_pairs_fc2 = (
                                        (b0, b1),
                                        (b2, b3),
                                        (b4, b5),
                                        (b6, b7),
                                    )
                                    for s in cutlass.range_constexpr(4):
                                        if cutlass.const_expr(s > 0):
                                            bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                                w_sl_ptr + Int64(s * 1024 * 4)
                                            )
                                        w0, w2 = self._unpack_e2m1x8(bw0)
                                        w1, w3 = self._unpack_e2m1x8(bw1)
                                        a00, a01, a02, a03 = (
                                            mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                                a00,
                                                a01,
                                                a02,
                                                a03,
                                                w0,
                                                w1,
                                                w2,
                                                w3,
                                                b_pairs_fc2[s][0],
                                                b_pairs_fc2[s][1],
                                                sfa0,
                                                sfb,
                                                s,
                                                s,
                                            )
                                        )
                                        w0, w2 = self._unpack_e2m1x8(bw2)
                                        w1, w3 = self._unpack_e2m1x8(bw3)
                                        a10, a11, a12, a13 = (
                                            mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                                a10,
                                                a11,
                                                a12,
                                                a13,
                                                w0,
                                                w1,
                                                w2,
                                                w3,
                                                b_pairs_fc2[s][0],
                                                b_pairs_fc2[s][1],
                                                sfa1,
                                                sfb,
                                                s,
                                                s,
                                            )
                                        )
                                    k128_sl = k128_sl + Int32(1)
                        else:
                            sl_start = (
                                Int32(0)
                                if (two_tile != Int32(0) or k_half == Int32(0))
                                else Int32(self.inter_k128_h0)
                            )
                            sl_end = (
                                Int32(self.inter_k128_ceil)
                                if (two_tile != Int32(0) or k_half != Int32(0))
                                else Int32(self.inter_k128_h0)
                            )
                            k128_sl = sl_start
                            while k128_sl < sl_end:
                                sfb = _ld_global_ca_u32(
                                    inter_sf_base + Int64(k128_sl) * Int64(4)
                                )
                                w_sl_ptr = w2_tile_ptr + Int64(k128_sl) * Int64(
                                    4096 * 4
                                )
                                b_sl_ptr = inter_fp8_base + Int64(k128_sl) * Int64(
                                    32 * 4
                                )
                                bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(w_sl_ptr)
                                b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                                    b_sl_ptr
                                )
                                if cutlass.const_expr(self.csf_inline):
                                    self.csf_down_reader.decode_compact_1bit_words(
                                        w2_sfb.iterator,
                                        smem_csf_slots + (k128_sl << Int32(8)),
                                        smem_csf_bounds_p0,
                                        k128_sl,
                                        csf_fc2_bases,
                                        csf_fc2_r0,
                                        csf_fc2_sfa,
                                        row_stride=16,
                                        n_fragments=2,
                                        hoist_bounds=(self.ctas_per_sm == 1),
                                    )
                                    sfa0 = csf_fc2_sfa[0]
                                    sfa1 = csf_fc2_sfa[1]
                                else:
                                    sf_ptr = sf2_tile_ptr + Int64(k128_sl) * Int64(
                                        256 * 4
                                    )
                                    sfa0 = ld_global_cs_u32_ro(
                                        sf_ptr + Int64(sfa0_idx) * Int64(4)
                                    )
                                    sfa1 = ld_global_cs_u32_ro(
                                        sf_ptr + Int64(sfa1_idx) * Int64(4)
                                    )
                                b_pairs_fc2 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                                for s in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(s > 0):
                                        bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                            w_sl_ptr + Int64(s * 1024 * 4)
                                        )
                                    w0, w2 = self._unpack_e2m1x8(bw0)
                                    w1, w3 = self._unpack_e2m1x8(bw1)
                                    a00, a01, a02, a03 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a00,
                                            a01,
                                            a02,
                                            a03,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs_fc2[s][0],
                                            b_pairs_fc2[s][1],
                                            sfa0,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                    w0, w2 = self._unpack_e2m1x8(bw2)
                                    w1, w3 = self._unpack_e2m1x8(bw3)
                                    a10, a11, a12, a13 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a10,
                                            a11,
                                            a12,
                                            a13,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs_fc2[s][0],
                                            b_pairs_fc2[s][1],
                                            sfa1,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                k128_sl = k128_sl + Int32(1)
                    else:
                        # N=576: 18 K32 slices (0..3 full 4 K32s + slice 4 tail 2 K32s)
                        if two_tile != Int32(0) or k_half == Int32(0):
                            sl_end_h0 = Int32(4) if two_tile != Int32(0) else Int32(2)
                            k128_sl = Int32(0)
                            while k128_sl < sl_end_h0:
                                if cutlass.const_expr(self.csf_inline):
                                    b0, b1, b2, b3, b4, b5, b6, b7 = (
                                        pre_b0,
                                        pre_b1,
                                        pre_b2,
                                        pre_b3,
                                        pre_b4,
                                        pre_b5,
                                        pre_b6,
                                        pre_b7,
                                    )
                                    sfb = pre_sfb
                                    if k128_sl != Int32(0):
                                        b0, b1, b2, b3, b4, b5, b6, b7 = (
                                            ld_global_ca_v8_u32(
                                                inter_fp8_base
                                                + Int64(k128_sl) * Int64(32 * 4)
                                            )
                                        )
                                        sfb = _ld_global_ca_u32(
                                            inter_sf_base + Int64(k128_sl) * Int64(4)
                                        )
                                else:
                                    b0, b1, b2, b3, b4, b5, b6, b7 = (
                                        ld_global_ca_v8_u32(
                                            inter_fp8_base
                                            + Int64(k128_sl) * Int64(32 * 4)
                                        )
                                    )
                                    sfb = _ld_global_ca_u32(
                                        inter_sf_base + Int64(k128_sl) * Int64(4)
                                    )
                                w_sl_ptr = w2_tile_ptr + Int64(k128_sl) * Int64(
                                    2048 * 4
                                )
                                if cutlass.const_expr(self.csf_inline):
                                    bw0, bw1, bw2, bw3 = (
                                        pre_bw0,
                                        pre_bw1,
                                        pre_bw2,
                                        pre_bw3,
                                    )
                                    if k128_sl != Int32(0):
                                        bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                            w_sl_ptr
                                        )
                                else:
                                    bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                        w_sl_ptr
                                    )
                                if cutlass.const_expr(self.csf_inline):
                                    self.csf_down_reader.decode_compact_1bit_words(
                                        w2_sfb.iterator,
                                        smem_csf_slots + (k128_sl << Int32(8)),
                                        smem_csf_bounds_p0,
                                        k128_sl,
                                        csf_fc2_bases,
                                        csf_fc2_r0,
                                        csf_fc2_sfa,
                                        row_stride=16,
                                        n_fragments=2,
                                        hoist_bounds=(self.ctas_per_sm == 1),
                                    )
                                    sfa0 = csf_fc2_sfa[0]
                                    sfa1 = csf_fc2_sfa[1]
                                else:
                                    sf_ptr = sf2_tile_ptr + Int64(k128_sl) * Int64(512)
                                    sfa0 = ld_global_cs_u32_ro(
                                        sf_ptr + Int64(sfa0_idx) * Int64(4)
                                    )
                                    sfa1 = ld_global_cs_u32_ro(
                                        sf_ptr + Int64(sfa1_idx) * Int64(4)
                                    )
                                b_pairs = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                                for s in cutlass.range_constexpr(4):
                                    if cutlass.const_expr(s < 3):
                                        nbw0, nbw1, nbw2, nbw3 = ld_global_cs_v4_u32_ro(
                                            w_sl_ptr + Int64((s + 1) * 512 * 4)
                                        )
                                    w0, w2 = self._unpack_e2m1x8(bw0)
                                    w1, w3 = self._unpack_e2m1x8(bw1)
                                    a00, a01, a02, a03 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a00,
                                            a01,
                                            a02,
                                            a03,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs[s][0],
                                            b_pairs[s][1],
                                            sfa0,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                    w0, w2 = self._unpack_e2m1x8(bw2)
                                    w1, w3 = self._unpack_e2m1x8(bw3)
                                    a10, a11, a12, a13 = (
                                        mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                            a10,
                                            a11,
                                            a12,
                                            a13,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            b_pairs[s][0],
                                            b_pairs[s][1],
                                            sfa1,
                                            sfb,
                                            s,
                                            s,
                                        )
                                    )
                                    if cutlass.const_expr(s < 3):
                                        bw0, bw1, bw2, bw3 = nbw0, nbw1, nbw2, nbw3
                                k128_sl = k128_sl + Int32(1)
                            if two_tile == Int32(0):
                                b0, b1 = _ld_global_ca_v2_u32(
                                    inter_fp8_base + Int64(2 * 32 * 4)
                                )
                                sfb = _ld_global_ca_u32(inter_sf_base + Int64(2 * 4))
                                bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                    w2_tile_ptr + Int64(2 * 2048 * 4)
                                )
                                if cutlass.const_expr(self.csf_inline):
                                    self.csf_down_reader.decode_compact_1bit_words(
                                        w2_sfb.iterator,
                                        smem_csf_slots + Int32(2 * 256),
                                        smem_csf_bounds_p0,
                                        Int32(2),
                                        csf_fc2_bases,
                                        csf_fc2_r0,
                                        csf_fc2_sfa,
                                        row_stride=16,
                                        n_fragments=2,
                                        hoist_bounds=(self.ctas_per_sm == 1),
                                    )
                                    sfa0 = csf_fc2_sfa[0]
                                    sfa1 = csf_fc2_sfa[1]
                                else:
                                    sf_ptr = sf2_tile_ptr + Int64(2 * 512)
                                    sfa0 = ld_global_cs_u32_ro(
                                        sf_ptr + Int64(sfa0_idx) * Int64(4)
                                    )
                                    sfa1 = ld_global_cs_u32_ro(
                                        sf_ptr + Int64(sfa1_idx) * Int64(4)
                                    )
                                w0, w2 = self._unpack_e2m1x8(bw0)
                                w1, w3 = self._unpack_e2m1x8(bw1)
                                a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    a00,
                                    a01,
                                    a02,
                                    a03,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    b0,
                                    b1,
                                    sfa0,
                                    sfb,
                                    0,
                                    0,
                                )
                                w0, w2 = self._unpack_e2m1x8(bw2)
                                w1, w3 = self._unpack_e2m1x8(bw3)
                                a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    a10,
                                    a11,
                                    a12,
                                    a13,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    b0,
                                    b1,
                                    sfa1,
                                    sfb,
                                    0,
                                    0,
                                )
                        if two_tile == Int32(0) and k_half == Int32(1):
                            if cutlass.const_expr(self.csf_inline):
                                b0, b1, b2, b3, b4, b5, b6, b7 = (
                                    pre_b0,
                                    pre_b1,
                                    pre_b2,
                                    pre_b3,
                                    pre_b4,
                                    pre_b5,
                                    pre_b6,
                                    pre_b7,
                                )
                                sfb = pre_sfb
                            else:
                                b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                                    inter_fp8_base + Int64(2 * 32 * 4)
                                )
                                sfb = _ld_global_ca_u32(inter_sf_base + Int64(2 * 4))
                            if cutlass.const_expr(self.csf_inline):
                                self.csf_down_reader.decode_compact_1bit_words(
                                    w2_sfb.iterator,
                                    smem_csf_slots + Int32(2 * 256),
                                    smem_csf_bounds_p0,
                                    Int32(2),
                                    csf_fc2_bases,
                                    csf_fc2_r0,
                                    csf_fc2_sfa,
                                    row_stride=16,
                                    n_fragments=2,
                                    hoist_bounds=(self.ctas_per_sm == 1),
                                )
                                sfa0 = csf_fc2_sfa[0]
                                sfa1 = csf_fc2_sfa[1]
                            else:
                                sf_ptr = sf2_tile_ptr + Int64(2 * 512)
                                sfa0 = ld_global_cs_u32_ro(
                                    sf_ptr + Int64(sfa0_idx) * Int64(4)
                                )
                                sfa1 = ld_global_cs_u32_ro(
                                    sf_ptr + Int64(sfa1_idx) * Int64(4)
                                )
                            w_sl_ptr = w2_tile_ptr + Int64(2 * 2048 * 4)
                            if cutlass.const_expr(self.csf_inline):
                                bw0, bw1, bw2, bw3 = pre_bw0, pre_bw1, pre_bw2, pre_bw3
                            else:
                                bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(
                                    w_sl_ptr + Int64(1 * 512 * 4)
                                )
                            b_pairs2 = ((b2, b3), (b4, b5), (b6, b7))
                            for idx_s in cutlass.range_constexpr(3):
                                s = idx_s + 1
                                if cutlass.const_expr(idx_s < 2):
                                    nbw0, nbw1, nbw2, nbw3 = ld_global_cs_v4_u32_ro(
                                        w_sl_ptr + Int64((s + 1) * 512 * 4)
                                    )
                                w0, w2 = self._unpack_e2m1x8(bw0)
                                w1, w3 = self._unpack_e2m1x8(bw1)
                                a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    a00,
                                    a01,
                                    a02,
                                    a03,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    b_pairs2[idx_s][0],
                                    b_pairs2[idx_s][1],
                                    sfa0,
                                    sfb,
                                    s,
                                    s,
                                )
                                w0, w2 = self._unpack_e2m1x8(bw2)
                                w1, w3 = self._unpack_e2m1x8(bw3)
                                a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    a10,
                                    a11,
                                    a12,
                                    a13,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    b_pairs2[idx_s][0],
                                    b_pairs2[idx_s][1],
                                    sfa1,
                                    sfb,
                                    s,
                                    s,
                                )
                                if cutlass.const_expr(idx_s < 2):
                                    bw0, bw1, bw2, bw3 = nbw0, nbw1, nbw2, nbw3
                            b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                                inter_fp8_base + Int64(3 * 32 * 4)
                            )
                            sfb = _ld_global_ca_u32(inter_sf_base + Int64(3 * 4))
                            w_sl_ptr = w2_tile_ptr + Int64(3 * 2048 * 4)
                            bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(w_sl_ptr)
                            if cutlass.const_expr(self.csf_inline):
                                self.csf_down_reader.decode_compact_1bit_words(
                                    w2_sfb.iterator,
                                    smem_csf_slots + Int32(3 * 256),
                                    smem_csf_bounds_p0,
                                    Int32(3),
                                    csf_fc2_bases,
                                    csf_fc2_r0,
                                    csf_fc2_sfa,
                                    row_stride=16,
                                    n_fragments=2,
                                    hoist_bounds=(self.ctas_per_sm == 1),
                                )
                                sfa0 = csf_fc2_sfa[0]
                                sfa1 = csf_fc2_sfa[1]
                            else:
                                sf_ptr = sf2_tile_ptr + Int64(3 * 512)
                                sfa0 = ld_global_cs_u32_ro(
                                    sf_ptr + Int64(sfa0_idx) * Int64(4)
                                )
                                sfa1 = ld_global_cs_u32_ro(
                                    sf_ptr + Int64(sfa1_idx) * Int64(4)
                                )
                            b_pairs3 = ((b0, b1), (b2, b3), (b4, b5), (b6, b7))
                            for s in cutlass.range_constexpr(4):
                                if cutlass.const_expr(s < 3):
                                    nbw0, nbw1, nbw2, nbw3 = ld_global_cs_v4_u32_ro(
                                        w_sl_ptr + Int64((s + 1) * 512 * 4)
                                    )
                                w0, w2 = self._unpack_e2m1x8(bw0)
                                w1, w3 = self._unpack_e2m1x8(bw1)
                                a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    a00,
                                    a01,
                                    a02,
                                    a03,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    b_pairs3[s][0],
                                    b_pairs3[s][1],
                                    sfa0,
                                    sfb,
                                    s,
                                    s,
                                )
                                w0, w2 = self._unpack_e2m1x8(bw2)
                                w1, w3 = self._unpack_e2m1x8(bw3)
                                a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                    a10,
                                    a11,
                                    a12,
                                    a13,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    b_pairs3[s][0],
                                    b_pairs3[s][1],
                                    sfa1,
                                    sfb,
                                    s,
                                    s,
                                )
                                if cutlass.const_expr(s < 3):
                                    bw0, bw1, bw2, bw3 = nbw0, nbw1, nbw2, nbw3
                        if two_tile != Int32(0) or k_half == Int32(1):
                            # k128_sl == 4, s in 0..1 (2-byte tail scales)
                            b0, b1, b2, b3 = ld_global_ca_v4_u32(
                                inter_fp8_base + Int64(4 * 32 * 4)
                            )
                            sfb = _ld_global_ca_u32(inter_sf_base + Int64(4 * 4))
                            w_sl_ptr = w2_tile_ptr + Int64(4 * 2048 * 4)
                            bw0, bw1, bw2, bw3 = ld_global_cs_v4_u32_ro(w_sl_ptr)
                            nbw0, nbw1, nbw2, nbw3 = ld_global_cs_v4_u32_ro(
                                w_sl_ptr + Int64(512 * 4)
                            )
                            if cutlass.const_expr(self.csf_inline):
                                self.csf_down_reader.decode_compact_1bit_words(
                                    w2_sfb.iterator,
                                    smem_csf_slots + Int32(4 * 256),
                                    smem_csf_bounds_p0,
                                    Int32(4),
                                    csf_fc2_bases,
                                    csf_fc2_r0,
                                    csf_fc2_sfa,
                                    row_stride=16,
                                    n_fragments=2,
                                    hoist_bounds=(self.ctas_per_sm == 1),
                                )
                                sfa0 = csf_fc2_sfa[0]
                                sfa1 = csf_fc2_sfa[1]
                            else:
                                sf_ptr = sf2_tile_ptr + Int64(4 * 512)
                                sfa0 = _ld_global_cs_u16_zext_u32_ro(
                                    sf_ptr + Int64(sfa0_idx) * Int64(2)
                                )
                                sfa1 = _ld_global_cs_u16_zext_u32_ro(
                                    sf_ptr + Int64(sfa1_idx) * Int64(2)
                                )
                            w0, w2 = self._unpack_e2m1x8(bw0)
                            w1, w3 = self._unpack_e2m1x8(bw1)
                            a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                a00,
                                a01,
                                a02,
                                a03,
                                w0,
                                w1,
                                w2,
                                w3,
                                b0,
                                b1,
                                sfa0,
                                sfb,
                                0,
                                0,
                            )
                            w0, w2 = self._unpack_e2m1x8(bw2)
                            w1, w3 = self._unpack_e2m1x8(bw3)
                            a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                a10,
                                a11,
                                a12,
                                a13,
                                w0,
                                w1,
                                w2,
                                w3,
                                b0,
                                b1,
                                sfa1,
                                sfb,
                                0,
                                0,
                            )
                            w0, w2 = self._unpack_e2m1x8(nbw0)
                            w1, w3 = self._unpack_e2m1x8(nbw1)
                            a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                a00,
                                a01,
                                a02,
                                a03,
                                w0,
                                w1,
                                w2,
                                w3,
                                b2,
                                b3,
                                sfa0,
                                sfb,
                                1,
                                1,
                            )
                            w0, w2 = self._unpack_e2m1x8(nbw2)
                            w1, w3 = self._unpack_e2m1x8(nbw3)
                            a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e2m1_e4m3(
                                a10,
                                a11,
                                a12,
                                a13,
                                w0,
                                w1,
                                w2,
                                w3,
                                b2,
                                b3,
                                sfa1,
                                sfb,
                                1,
                                1,
                            )

                    if cutlass.const_expr(self.full_tail):
                        # Reduce k_half in smem_base (zero bank conflicts, 2x fewer global red4 atomics
                        # and 0 intra-CTA yracc collisions!) when two_tile == 0; direct red4 on two_tile != 0.
                        v0, v1, v2, v3 = _transpose_mma_16x8(a00, a01, a02, a03, lane)
                        u0, u1, u2, u3 = _transpose_mma_16x8(a10, a11, a12, a13, lane)
                        ent_idx = (
                            (tt << Int32(3))
                            + ((lane & Int32(3)) << Int32(1))
                            + ((lane >> Int32(2)) & Int32(1))
                        )
                        if (
                            cutlass.const_expr(self.max_rows == 8)
                            and two_tile == Int32(0)
                            and m_live_fc2 <= Int32(2)
                        ):
                            smem_kh_off = smem_base + (
                                ((n32 << Int32(5)) + lane) << Int32(5)
                            )
                            if k_half == Int32(0):
                                st_shared_v4_f32(smem_kh_off, v0, v1, v2, v3)
                                st_shared_v4_f32(
                                    smem_kh_off + Int32(16), u0, u1, u2, u3
                                )
                            cute.arch.sync_threads()
                            if k_half == Int32(1) and ent_idx < cnt:
                                sv0, sv1, sv2, sv3 = ld_shared_v4_f32(smem_kh_off)
                                su0, su1, su2, su3 = ld_shared_v4_f32(
                                    smem_kh_off + Int32(16)
                                )
                                p_r = _ld_global_ca_i32(
                                    routes_base + Int64(ent_idx) * Int64(4)
                                )
                                w_f = _ld_global_ca_f32(
                                    ws_base
                                    + Int64(self._ws_off_topk_w)
                                    + Int64(p_r) * Int64(4)
                                )
                                tok_r = p_r // Int32(self.top_k)
                                row_q = (
                                    (n32 << Int32(5))
                                    + ((lane >> Int32(4)) << Int32(2))
                                    + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                                )
                                dst_yr = (
                                    ws_base
                                    + Int64(self._ws_off_route_out)
                                    + Int64(
                                        tok_r * Int32(PERSISTENT_FFN_HIDDEN)
                                        + (ot << Int32(7))
                                        + row_q
                                    )
                                    * Int64(4)
                                )
                                red_global_add_v4_f32(
                                    dst_yr,
                                    (v0 + sv0) * w_f,
                                    (v1 + sv1) * w_f,
                                    (v2 + sv2) * w_f,
                                    (v3 + sv3) * w_f,
                                )
                                red_global_add_v4_f32(
                                    dst_yr + Int64(64),
                                    (u0 + su0) * w_f,
                                    (u1 + su1) * w_f,
                                    (u2 + su2) * w_f,
                                    (u3 + su3) * w_f,
                                )
                            cute.arch.sync_threads()
                        else:
                            if ent_idx < cnt:
                                p_r = _ld_global_ca_i32(
                                    routes_base + Int64(ent_idx) * Int64(4)
                                )
                                w_f = _ld_global_ca_f32(
                                    ws_base
                                    + Int64(self._ws_off_topk_w)
                                    + Int64(p_r) * Int64(4)
                                )
                                tok_r = p_r // Int32(self.top_k)
                                row_q = (
                                    (n32 << Int32(5))
                                    + ((lane >> Int32(4)) << Int32(2))
                                    + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                                )
                                dst_yr = (
                                    ws_base
                                    + Int64(self._ws_off_route_out)
                                    + Int64(
                                        tok_r * Int32(PERSISTENT_FFN_HIDDEN)
                                        + (ot << Int32(7))
                                        + row_q
                                    )
                                    * Int64(4)
                                )
                                red_global_add_v4_f32(
                                    dst_yr, v0 * w_f, v1 * w_f, v2 * w_f, v3 * w_f
                                )
                                red_global_add_v4_f32(
                                    dst_yr + Int64(64),
                                    u0 * w_f,
                                    u1 * w_f,
                                    u2 * w_f,
                                    u3 * w_f,
                                )
                            cute.arch.sync_threads()
                    else:
                        v0, v1, v2, v3 = _transpose_mma_16x8(a00, a01, a02, a03, lane)
                        u0, u1, u2, u3 = _transpose_mma_16x8(a10, a11, a12, a13, lane)
                        ent_idx = (
                            (tt << Int32(3))
                            + ((lane & Int32(3)) << Int32(1))
                            + ((lane >> Int32(2)) & Int32(1))
                        )
                        row_q = (
                            (n32 << Int32(5))
                            + ((lane >> Int32(4)) << Int32(2))
                            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                        )
                        if two_tile != Int32(0):
                            if ent_idx < cnt:
                                p_r = _ld_global_ca_i32(
                                    routes_base + Int64(ent_idx) * Int64(4)
                                )
                                w_f = _ld_global_ca_f32(
                                    ws_base
                                    + Int64(self._ws_off_topk_w)
                                    + Int64(p_r) * Int64(4)
                                )
                                dst_r = (
                                    ws_base
                                    + Int64(self._ws_off_route_out)
                                    + Int64(
                                        p_r * Int32(PERSISTENT_FFN_HIDDEN)
                                        + (ot << Int32(7))
                                        + row_q
                                    )
                                    * Int64(2)
                                )
                                st_global_v2_u32(
                                    dst_r,
                                    pack_bf16x2_rn(v0 * w_f, v1 * w_f),
                                    pack_bf16x2_rn(v2 * w_f, v3 * w_f),
                                )
                                st_global_v2_u32(
                                    dst_r + Int64(32),
                                    pack_bf16x2_rn(u0 * w_f, u1 * w_f),
                                    pack_bf16x2_rn(u2 * w_f, u3 * w_f),
                                )
                            cute.arch.sync_threads()
                        else:
                            smem_kh_off = smem_base + (
                                ((n32 << Int32(5)) + lane) << Int32(5)
                            )
                            if k_half == Int32(0):
                                st_shared_v4_f32(smem_kh_off, v0, v1, v2, v3)
                                st_shared_v4_f32(
                                    smem_kh_off + Int32(16), u0, u1, u2, u3
                                )
                            cute.arch.sync_threads()
                            if k_half == Int32(1) and ent_idx < cnt:
                                sv0, sv1, sv2, sv3 = ld_shared_v4_f32(smem_kh_off)
                                su0, su1, su2, su3 = ld_shared_v4_f32(
                                    smem_kh_off + Int32(16)
                                )
                                p_r = _ld_global_ca_i32(
                                    routes_base + Int64(ent_idx) * Int64(4)
                                )
                                w_f = _ld_global_ca_f32(
                                    ws_base
                                    + Int64(self._ws_off_topk_w)
                                    + Int64(p_r) * Int64(4)
                                )
                                dst_r = (
                                    ws_base
                                    + Int64(self._ws_off_route_out)
                                    + Int64(
                                        p_r * Int32(PERSISTENT_FFN_HIDDEN)
                                        + (ot << Int32(7))
                                        + row_q
                                    )
                                    * Int64(2)
                                )
                                st_global_v2_u32(
                                    dst_r,
                                    pack_bf16x2_rn((sv0 + v0) * w_f, (sv1 + v1) * w_f),
                                    pack_bf16x2_rn((sv2 + v2) * w_f, (sv3 + v3) * w_f),
                                )
                                st_global_v2_u32(
                                    dst_r + Int64(32),
                                    pack_bf16x2_rn((su0 + u0) * w_f, (su1 + u1) * w_f),
                                    pack_bf16x2_rn((su2 + u2) * w_f, (su3 + u3) * w_f),
                                )
                            cute.arch.sync_threads()

                    # Chunk-pipelined J_XF trigger: last R2 arrival for chunk ot immediately runs J_XF(ot)!
                    if tid == Int32(0):
                        prev_c = atom_add_acq_rel_gpu_i32(
                            ws_base
                            + Int64(self._ws_off_r2_chunk_done)
                            + Int64(ot) * Int64(4),
                            Int32(1),
                        )
                        if prev_c == ng - Int32(1):
                            if live_tgs_fc2 > Int32(0):
                                spin_wait_ge_u32(
                                    ws_base
                                    + Int64(self._ws_off_sh2_chunk_done)
                                    + Int64(ot) * Int64(4),
                                    live_tgs_fc2.to(Uint32),
                                )
                            st_shared_i32(smem_flag, Int32(1))
                        else:
                            st_shared_i32(smem_flag, Int32(0))
                    cute.arch.sync_threads()
                    run_xf = ld_shared_i32(smem_flag)

                if run_xf == Int32(1):
                    self._run_xf_chunk(
                        ot,
                        m_tokens,
                        m_live_fc2,
                        tid,
                        rank,
                        smem_epoch,
                        ws_base,
                        combined_out,
                        smem_base,
                        smem_tok_valid,
                        peer_ptrs,
                        pm_resid1,
                        pm_ffn_post,
                        pm_ffn_comb,
                        pm_ffn_pre,
                        pm_next_resid,
                        pm_next_norm_out,
                        steer_dir,
                    )
                t_c2 = t_c2 + Int32(1)

        # =====================================================================
        # PHASE 5 (optional): Fused Post-FFN RMSNorm + MXFP8 Quant (`J_PN`)
        # Dynamic pn_cursor work-stealing: the first total_pn CTAs to finish
        # Phase 3 claim J_PN chunks without stalling on static bid 0..total_pn-1;
        # surplus CTAs skip the global atomic via a read-only fast-path check.
        # =====================================================================
        if cutlass.const_expr(self.fuse_post_mhc):
            pn_tiles = (
                Int32(1)
                if cutlass.const_expr(self.max_rows <= 16)
                else ((m_tokens + Int32(15)) >> Int32(4))
            )
            total_pn = Int32(PUSH_V2_CHUNKS) * pn_tiles
            tid_pn = read_tid_x_barrier()
            pn_idx = self._claim_pn_task(tid_pn, ws_base, smem_task0, total_pn)
            if pn_idx < total_pn:
                if tid_pn == Int32(0):
                    spin_wait_ge_u32(
                        ws_base + Int64(self._ws_off_xf_all_done),
                        Uint32(PUSH_V2_CHUNKS),
                    )
                cute.arch.sync_threads()
                pm_next_norm_base = get_ptr_as_int64(pm_next_norm, Int64(0))
                pm_next_norm_out_base = get_ptr_as_int64(pm_next_norm_out, Int64(0))
                pm_next_a_vals_base = get_ptr_as_int64(pm_next_a_vals, Int64(0))
                pm_next_a_smma_base = get_ptr_as_int64(pm_next_a_smma, Int64(0))
                while pn_idx < total_pn:
                    pn_k = pn_idx % Int32(PUSH_V2_CHUNKS)
                    pn_t = pn_idx // Int32(PUSH_V2_CHUNKS)
                    tok_s = pn_t << Int32(4)
                    tok_e = cutlass.min(m_tokens, tok_s + Int32(16))
                    run_post_norm_chunk(
                        pn_k,
                        tok_s,
                        tok_e,
                        tid_pn,
                        PERSISTENT_FFN_THREADS,
                        ws_base + Int64(self._ws_off_ysq),
                        pm_next_norm_base,
                        pm_next_norm_out_base,
                        pm_next_a_vals_base,
                        pm_next_a_smma_base,
                        pm_norm_eps,
                        pm_min_amax,
                        pm_norm_is_bf16,
                        pm_emit_mxfp8,
                        pm_mma_tile_m_stride,
                    )
                    if total_pn <= Int32(self.grid_ctas):
                        pn_idx = total_pn
                    else:
                        pn_idx = self._claim_pn_task(
                            tid_pn, ws_base, smem_task0, total_pn
                        )

    @cute.jit
    def _claim_pn_task(
        self,
        tid_pn: Int32,
        ws_base: Int64,
        smem_task0: Int32,
        total_pn: Int32,
    ) -> Int32:
        cute.arch.sync_threads()
        if tid_pn == Int32(0):
            pn_next = total_pn
            if ld_relaxed_gpu_u32(
                ws_base + Int64(self._ws_off_pn_cursor)
            ) < total_pn.to(Uint32):
                pn_next = atom_add_acq_rel_gpu_i32(
                    ws_base + Int64(self._ws_off_pn_cursor), Int32(1)
                )
            st_shared_i32(smem_task0, pn_next)
        cute.arch.sync_threads()
        return ld_shared_i32(smem_task0)

    @cute.jit
    def _final_cta_reset(
        self,
        tid: Int32,
        ws_base: Int64,
        smem_flag: Int32,
        smem_epoch_w0: Int32,
        smem_epoch_w1: Int32,
        peer_ptrs: cute.Pointer,
        rank: Int32,
        *,
        ctrl_reset_words: cutlass.Constexpr,
    ):
        # =====================================================================
        # Final CTA Self-Reset + Epoch Advance + Early PDL Launch Dependents
        # =====================================================================
        cute.arch.sync_threads()
        if tid == Int32(0):
            # atom.acq_rel.gpu releases all CTA output stores prior to sync_threads()
            # at GPU scope as cta_done_count elects the final CTA.
            prev_cta = atom_add_acq_rel_gpu_i32(
                ws_base + Int64(self._ws_off_cta_done_count), Int32(1)
            )
            st_shared_i32(
                smem_flag,
                Int32(1) if prev_cta == Int32(self.grid_ctas - 1) else Int32(0),
            )
        cute.arch.sync_threads()
        # Every CTA has completed and released all output stores; fire PDL BEFORE
        # the final CTA's internal workspace reset so the dependent grid's
        # prologue overlaps workspace counter/table zeroing. Non-last CTAs exit
        # immediately.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if ld_shared_i32(smem_flag) == Int32(1):
            # Read num_groups BEFORE zeroing _ws_off_ctrl!
            ng_clean = _ld_global_ca_i32(ws_base + Int64(self._ws_off_num_groups))
            cute.arch.sync_threads()
            # Parallel 256-thread reset of all workspace counters and per-expert tables
            if tid < Int32(ctrl_reset_words):
                st_global_cg_i32(
                    ws_base + Int64(self._ws_off_ctrl) + Int64(tid) * Int64(4),
                    Int32(0),
                )
            if tid < Int32(PUSH_V2_CHUNKS):
                st_global_cg_i32(
                    ws_base + Int64(self._ws_off_r2_chunk_done) + Int64(tid) * Int64(4),
                    Int32(0),
                )
                st_global_cg_i32(
                    ws_base
                    + Int64(self._ws_off_sh2_chunk_done)
                    + Int64(tid) * Int64(4),
                    Int32(0),
                )
                if cutlass.const_expr(self.full_tail):
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_wob_chunk_done)
                        + Int64(tid) * Int64(4),
                        Int32(0),
                    )
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_xa_chunk_done)
                        + Int64(tid) * Int64(4),
                        Int32(0),
                    )
            if cutlass.const_expr(self.full_tail):
                if tid < Int32(self._woa_group_ready_words):
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_woa_group_ready)
                        + Int64(tid) * Int64(4),
                        Int32(0),
                    )
                if tid < Int32(self.max_rows):
                    st_global_cg_i32(
                        ws_base + Int64(self._ws_off_rs) + Int64(tid) * Int64(4),
                        Int32(0),
                    )
                if tid < Int32(self.max_tgs):
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_router_arrive)
                        + Int64(Int32(self.max_tgs) + tid) * Int64(4),
                        Int32(0),
                    )
            ei = tid
            while ei < ng_clean:
                eid_r = _ld_global_ca_i32(
                    ws_base + Int64(self._ws_off_entry_expert) + Int64(ei) * Int64(4)
                )
                st_global_cg_i32(
                    ws_base + Int64(self._ws_off_ecount) + Int64(eid_r) * Int64(4),
                    Int32(0),
                )
                st_global_cg_i32(
                    ws_base
                    + Int64(self._ws_off_entry_fc1_ready)
                    + Int64(ei) * Int64(4),
                    Int32(0),
                )
                ei = ei + Int32(PERSISTENT_FFN_THREADS)
            cute.arch.sync_threads()
            if tid == Int32(0):
                if cutlass.const_expr(self.world_size > 1):
                    pp_base = get_ptr_as_int64(peer_ptrs, Int64(0))
                    pb0, pb1, pb2, pb3 = load_peer_bases(pp_base)
                    self_inbox_base = select_peer_base(
                        rank, pb0, pb1, pb2, pb3, world_size=self.world_size
                    )
                    if cutlass.const_expr(self.full_tail):
                        ep0_next = ld_shared_i32(smem_epoch_w0).to(Uint32) + Uint32(1)
                        st_global_cg_u32(
                            self_inbox_base
                            + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W0_OFF),
                            ep0_next,
                        )
                    ep1_next = ld_shared_i32(smem_epoch_w1).to(Uint32) + Uint32(1)
                    st_global_cg_u32(
                        self_inbox_base
                        + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W1_OFF),
                        ep1_next,
                    )
                else:
                    ep_next = ld_shared_i32(smem_epoch_w1).to(Uint32) + Uint32(1)
                    st_global_cg_u32(ws_base + Int64(self._ws_off_epoch), ep_next)
                cute.arch.fence_acq_rel_gpu()


# -----------------------------------------------------------------------------
# Compiled Program Cache & High-Level Launcher
# -----------------------------------------------------------------------------


@program_cache
def _compile_w4a8_persistent_ffn_cached(
    device_index: int,
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    max_rows: int,
    ctas_per_sm: int,
    sm_count: int,
    use_pdl: bool,
    score_func: str,
    csf_inline: bool,
    world_size: int,
    fuse_post_mhc: bool,
    two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
    inbox_max_rows: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    steer_enabled: bool = False,
):
    resolved_inbox_rows = max_rows if inbox_max_rows is None else int(inbox_max_rows)
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    kernel = W4A8PersistentFFNMegakernel(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        intermediate=intermediate,
        max_rows=max_rows,
        ctas_per_sm=ctas_per_sm,
        sm_count=sm_count,
        use_pdl=use_pdl,
        score_func=score_func,
        csf_inline=csf_inline,
        world_size=world_size,
        fuse_post_mhc=fuse_post_mhc,
        two_shot_w1_min=two_shot_w1_min,
        inbox_max_rows=resolved_inbox_rows,
        weight_pack=resolved_pack,
        steer_enabled=steer_enabled,
    )
    key = (
        int(num_experts),
        int(top_k),
        int(hidden),
        int(intermediate),
        int(max_rows),
        int(ctas_per_sm),
        int(sm_count),
        bool(use_pdl),
        str(score_func),
        bool(csf_inline),
        bool(csf_inline and CSF_INLINE_SUPPORTS_BRANCHLESS),
        int(world_size),
        bool(fuse_post_mhc),
        int(two_shot_w1_min),
        int(resolved_inbox_rows),
        str(resolved_pack),
        bool(steer_enabled),
    )

    def dummy(align: int = 16):
        return make_ptr(Uint8, 128, cute.AddressSpace.gmem, assumed_align=align)

    with torch.cuda.device(device_index):
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=(device_index, *key)
        )
        compiled = b12x_compile(
            kernel,
            dummy(16),  # y_norm
            dummy(16),  # w_router
            dummy(16),  # correction_bias
            dummy(16),  # vision_correction_bias
            dummy(1),  # image_mask
            dummy(4),  # num_valid_tokens
            dummy(8),  # positions
            dummy(16),  # w13_rp
            dummy(16),  # w13_sfb
            dummy(16),  # w2_rp
            dummy(16),  # w2_sfb
            dummy(16),  # sh_gu_vals
            dummy(16),  # sh_gu_scale_mma
            dummy(16),  # sh_dn_vals
            dummy(16),  # sh_dn_scale_mma
            dummy(16),  # ws
            dummy(16),  # combined_out
            dummy(8),  # peer_ptrs
            dummy(16),  # pm_resid1
            dummy(16),  # pm_ffn_post
            dummy(16),  # pm_ffn_comb
            dummy(16),  # pm_ffn_pre
            dummy(16),  # pm_next_norm
            dummy(16),  # pm_next_resid
            dummy(16),  # pm_next_norm_out
            dummy(16),  # pm_next_a_vals
            dummy(16),  # pm_next_a_smma
            dummy(4),  # steer_scale
            dummy(4),  # steer_alpha
            dummy(16),  # steer_dir
            Int32(1),  # m_tokens
            Int32(0),  # has_vision_bias
            Int32(0),  # has_valid_tokens
            Int32(0),  # positions_mode
            Int32(intermediate),  # sh_dn_k_stride
            Int32(0),  # rank
            Int32(1),  # pm_norm_is_bf16
            Int32(0),  # pm_emit_mxfp8
            Int32(0),  # pm_mma_tile_m_stride
            Float32(1.0),  # routed_scaling_factor
            Float32(10.0),  # swiglu_limit
            Float32(1e-6),  # pm_norm_eps
            Float32(0.0),  # pm_min_amax
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.w4a8.persistent_ffn", 43, key),
        )
        # Eagerly materialize device CUDA module on this rank's context so concurrent
        # multi-GPU Push-v2 launches never trigger lazy cuModuleLoadData context syncs.
        if world_size > 1:
            materialize_default_executor(compiled)
    return attach_compiled_meta(
        compiled,
        "w4a8_persistent_ffn",
        {
            "device_index": int(device_index),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "hidden": int(hidden),
            "intermediate": int(intermediate),
            "max_rows": int(max_rows),
            "ctas_per_sm": int(ctas_per_sm),
            "sm_count": int(sm_count),
            "use_pdl": bool(use_pdl),
            "score_func": str(score_func),
            "csf_inline": bool(csf_inline),
            "world_size": int(world_size),
            "fuse_post_mhc": bool(fuse_post_mhc),
            "two_shot_w1_min": int(two_shot_w1_min),
            "inbox_max_rows": int(resolved_inbox_rows),
            "weight_pack": str(resolved_pack),
            "steer_enabled": bool(steer_enabled),
        },
    )


def compile_w4a8_persistent_ffn(
    device: torch.device | int,
    *,
    num_experts: int,
    top_k: int,
    hidden: int = PERSISTENT_FFN_HIDDEN,
    intermediate: int = PERSISTENT_FFN_INTER,
    max_rows: int = 8,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    score_func: str = "sqrtsoftplus",
    csf_inline: bool = False,
    world_size: int = 1,
    fuse_post_mhc: bool = False,
    two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
    inbox_max_rows: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    steer_enabled: bool = False,
):
    """Compile (or fetch cached) native CuTe DSL persistent FFN megakernel."""
    device_index = resolve_cuda_device_index(device)
    resolved_sms = (
        get_active_sm_count(device_index)
        if sm_count is None
        else resolve_persistent_sm_count(sm_count)
    )
    resolved_inbox_rows = int(max_rows if inbox_max_rows is None else inbox_max_rows)
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    return _compile_w4a8_persistent_ffn_cached(
        device_index,
        int(num_experts),
        int(top_k),
        int(hidden),
        int(intermediate),
        int(max_rows),
        int(ctas_per_sm),
        resolved_sms,
        bool(use_pdl),
        str(score_func),
        bool(csf_inline),
        int(world_size),
        bool(fuse_post_mhc),
        int(two_shot_w1_min),
        resolved_inbox_rows,
        resolved_pack,
        bool(steer_enabled),
    )


def launch_w4a8_persistent_ffn(
    *,
    y_norm: torch.Tensor,
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb: torch.Tensor,
    w2_rp: torch.Tensor,
    w2_sfb: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    workspace: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    swiglu_limit: float = 10.0,
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    intermediate: int | None = None,
    max_rows: int | None = None,
    sh_dn_k_stride: int | None = None,
    ctas_per_sm: int | None = None,
    sm_count: int | None = None,
    use_pdl: bool = True,
    score_func: str = "sqrtsoftplus",
    csf_inline: bool = False,
    allreduce_peer_ptrs: Sequence[int] | torch.Tensor | None = None,
    allreduce_rank: int = 0,
    allreduce_world_size: int = 1,
    post_mhc: dict[str, Any] | None = None,
    two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
    inbox_max_rows: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    steer_scale: torch.Tensor | None = None,
    steer_alpha: torch.Tensor | None = None,
    steer_dir: torch.Tensor | None = None,
    steer_enabled: bool | None = None,
    compiled: Any | None = None,
) -> torch.Tensor:
    """Launch the native CuTe DSL persistent FFN megakernel (M = 1..96)."""
    if y_norm.ndim != 2 or y_norm.dtype != torch.bfloat16 or not y_norm.is_contiguous():
        raise ValueError("y_norm must be contiguous BF16 [M, 5120]")
    m_tokens = int(y_norm.shape[0])
    hidden = int(y_norm.shape[1])
    if not (1 <= m_tokens <= PERSISTENT_FFN_MAX_ROWS):
        raise ValueError(
            f"y_norm batch size must be in 1..{PERSISTENT_FFN_MAX_ROWS}, got {m_tokens}"
        )
    if hidden != PERSISTENT_FFN_HIDDEN:
        raise ValueError(f"hidden must be {PERSISTENT_FFN_HIDDEN}, got {hidden}")
    if (
        out.shape != y_norm.shape
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous BF16 matching y_norm shape")
    resolved_inter = (
        int(sh_gu_vals.shape[0]) // 2 if intermediate is None else int(intermediate)
    )
    if resolved_inter not in PERSISTENT_FFN_SUPPORTED_INTERS:
        raise ValueError(
            f"intermediate must be in {PERSISTENT_FFN_SUPPORTED_INTERS}, "
            f"got {resolved_inter}"
        )
    if int(sh_gu_vals.shape[0]) != 2 * resolved_inter:
        raise ValueError(
            f"sh_gu_vals rows ({int(sh_gu_vals.shape[0])}) must equal "
            f"2 * intermediate ({2 * resolved_inter})"
        )
    resolved_max_rows = (
        _resolve_regime_max_rows(m_tokens) if max_rows is None else int(max_rows)
    )
    if m_tokens > resolved_max_rows:
        raise ValueError(
            f"m_tokens={m_tokens} exceeds selected regime max_rows={resolved_max_rows}"
        )
    req_ws = persistent_ffn_workspace_nbytes(resolved_inter, resolved_max_rows)
    if workspace.numel() * workspace.element_size() < req_ws:
        raise ValueError(
            f"workspace must be at least {req_ws} bytes for "
            f"intermediate={resolved_inter}, max_rows={resolved_max_rows}"
        )
    allreduce_rank, world_size = validate_rank_and_world_size(
        allreduce_rank,
        allreduce_world_size,
        supported_world_sizes=PUSH_V2_SUPPORTED_WORLD_SIZES,
        rank_name="allreduce_rank",
        world_size_name="allreduce_world_size",
    )
    if world_size > 1 and allreduce_peer_ptrs is None:
        raise ValueError(
            "allreduce_peer_ptrs is required when allreduce_world_size > 1"
        )
    num_experts = int(w_router.shape[0])
    resolved_k_stride = validate_sh_dn_k_stride(
        resolved_inter, sh_dn_vals, sh_dn_k_stride
    )

    has_vcb = (vision_correction_bias is not None) and (image_mask is not None)
    vcb_tensor = vision_correction_bias if has_vcb else correction_bias
    im_tensor = image_mask if has_vcb else workspace
    has_valid = num_valid_tokens is not None
    nv_tensor = num_valid_tokens if has_valid else workspace

    positions_mode, pos_tensor = validate_positions_tensor(
        positions, m_tokens, workspace
    )
    (
        resolved_steer_enabled,
        steer_scale_t,
        steer_alpha_t,
        steer_dir_t,
        _steer_gain_delta_unused,
    ) = validate_steering_inputs(
        steer_enabled=steer_enabled,
        steer_scale=steer_scale,
        steer_alpha=steer_alpha,
        steer_dir=steer_dir,
        require_gain_delta=False,
        require_cuda=True,
        m_tokens=m_tokens,
        dummy=workspace,
    )

    fuse_post = post_mhc is not None
    if fuse_post:
        required_pm_keys = (
            "resid1",
            "ffn_post",
            "ffn_comb",
            "ffn_pre",
            "next_norm",
            "next_resid",
            "next_norm_out",
        )
        missing_pm = [k for k in required_pm_keys if post_mhc.get(k) is None]
        if missing_pm:
            raise ValueError(f"post_mhc requires non-None tensors: {missing_pm}")
        pm_resid1 = post_mhc["resid1"]
        pm_ffn_post = post_mhc["ffn_post"]
        pm_ffn_comb = post_mhc["ffn_comb"]
        pm_ffn_pre = post_mhc["ffn_pre"]
        pm_next_norm = post_mhc["next_norm"]
        pm_next_resid = post_mhc["next_resid"]
        pm_next_norm_out = post_mhc["next_norm_out"]
        pm_next_a_vals = post_mhc.get("next_a_vals")
        pm_next_a_smma = post_mhc.get("next_a_smma")
        if (pm_next_a_vals is None) != (pm_next_a_smma is None):
            raise ValueError(
                "post_mhc['next_a_vals'] and post_mhc['next_a_smma'] must either "
                "both be provided or both be None"
            )
        pm_emit_mx = (pm_next_a_vals is not None) and (pm_next_a_smma is not None)
        if not pm_emit_mx:
            pm_next_a_vals = workspace
            pm_next_a_smma = workspace
        pm_norm_is_bf16 = 1 if pm_next_norm.dtype == torch.bfloat16 else 0
        pm_mma_tile_m_stride = int(
            post_mhc.get(
                "mma_tile_m_stride",
                (PERSISTENT_FFN_HIDDEN // 128) * 512,
            )
        )
        pm_norm_eps = float(post_mhc.get("norm_eps", 1e-6))
        pm_min_amax = float(post_mhc.get("next_min_amax", 0.0))
    else:
        pm_resid1 = workspace
        pm_ffn_post = workspace
        pm_ffn_comb = workspace
        pm_ffn_pre = workspace
        pm_next_norm = workspace
        pm_next_resid = workspace
        pm_next_norm_out = workspace
        pm_next_a_vals = workspace
        pm_next_a_smma = workspace
        pm_norm_is_bf16 = 1
        pm_emit_mx = False
        pm_mma_tile_m_stride = 0
        pm_norm_eps = 1e-6
        pm_min_amax = 0.0

    device = y_norm.device
    device_index = resolve_cuda_device_index(device)
    resolved_sms: int | None = (
        None if sm_count is None else resolve_persistent_sm_count(sm_count)
    )
    if ctas_per_sm is not None:
        resolved_cps = int(ctas_per_sm)
    elif (
        csf_inline
        or resolved_max_rows > 8
        or world_size > 1
        or (num_experts == 384 and m_tokens == 8)
    ):
        resolved_cps = 2
    else:
        if resolved_sms is None:
            resolved_sms = get_active_sm_count(device_index)
        resolved_cps = 2 if resolved_sms < static_router_min_grid(num_experts) else 1
    peer_ptrs_tensor = (
        pack_peer_ptrs_tensor(allreduce_peer_ptrs, device, world_size=world_size)
        if world_size > 1
        else workspace
    )

    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    if compiled is None:
        compiled = compile_w4a8_persistent_ffn(
            device_index,
            num_experts=num_experts,
            top_k=int(top_k),
            hidden=hidden,
            intermediate=resolved_inter,
            max_rows=resolved_max_rows,
            ctas_per_sm=resolved_cps,
            sm_count=resolved_sms,
            use_pdl=use_pdl,
            score_func=score_func,
            csf_inline=csf_inline,
            world_size=world_size,
            fuse_post_mhc=fuse_post,
            two_shot_w1_min=two_shot_w1_min,
            inbox_max_rows=inbox_max_rows,
            weight_pack=resolved_pack,
            steer_enabled=resolved_steer_enabled,
        )
    else:
        expected_meta = {
            "device_index": int(device_index),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "hidden": int(hidden),
            "intermediate": int(resolved_inter),
            "max_rows": int(resolved_max_rows),
            "ctas_per_sm": int(resolved_cps),
            "use_pdl": bool(use_pdl),
            "score_func": str(score_func),
            "csf_inline": bool(csf_inline),
            "world_size": int(world_size),
            "fuse_post_mhc": bool(fuse_post),
            "two_shot_w1_min": int(two_shot_w1_min),
            "weight_pack": str(resolved_pack),
            "steer_enabled": bool(resolved_steer_enabled),
        }
        if sm_count is not None:
            expected_meta["sm_count"] = resolved_sms
        if inbox_max_rows is not None:
            expected_meta["inbox_max_rows"] = int(inbox_max_rows)
        validate_compiled_meta(compiled, "w4a8_persistent_ffn", expected_meta)

    def ptr(tensor: torch.Tensor, align: int = 16):
        return make_ptr(
            Uint8, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    with torch.cuda.device(device_index):
        stream = current_cuda_stream()
        require_persistent_min_compute_sms(
            compiled,
            "w4a8_persistent_ffn",
            device=device,
            stream=stream,
            sm_count=sm_count,
            owner="W4A8PersistentFFNMegakernel",
        )
        run_compiled(
            compiled,
            (
                ptr(y_norm, 16),
                ptr(w_router, 16),
                ptr(correction_bias, 16),
                ptr(vcb_tensor, 16),
                ptr(im_tensor, 1),
                ptr(nv_tensor, 4),
                ptr(pos_tensor, 8),
                ptr(w13_rp, 16),
                ptr(w13_sfb, 16),
                ptr(w2_rp, 16),
                ptr(w2_sfb, 16),
                ptr(sh_gu_vals, 16),
                ptr(sh_gu_scale_mma, 16),
                ptr(sh_dn_vals, 16),
                ptr(sh_dn_scale_mma, 16),
                ptr(workspace, 16),
                ptr(out, 16),
                ptr(peer_ptrs_tensor, 8),
                ptr(pm_resid1, 16),
                ptr(pm_ffn_post, 16),
                ptr(pm_ffn_comb, 16),
                ptr(pm_ffn_pre, 16),
                ptr(pm_next_norm, 16),
                ptr(pm_next_resid, 16),
                ptr(pm_next_norm_out, 16),
                ptr(pm_next_a_vals, 16),
                ptr(pm_next_a_smma, 16),
                ptr(steer_scale_t, 4),
                ptr(steer_alpha_t, 4),
                ptr(steer_dir_t, 16),
                Int32(m_tokens),
                Int32(1 if has_vcb else 0),
                Int32(1 if has_valid else 0),
                Int32(positions_mode),
                Int32(resolved_k_stride),
                Int32(int(allreduce_rank)),
                Int32(pm_norm_is_bf16),
                Int32(1 if pm_emit_mx else 0),
                Int32(pm_mma_tile_m_stride),
                Float32(float(routed_scaling_factor)),
                Float32(float(swiglu_limit)),
                Float32(pm_norm_eps),
                Float32(pm_min_amax),
                stream,
            ),
        )
    return out


__all__ = [
    "PERSISTENT_FFN_HIDDEN",
    "PERSISTENT_FFN_INTER",
    "PERSISTENT_FFN_MAX_ROWS",
    "PERSISTENT_FFN_SUPPORTED_INTERS",
    "PERSISTENT_FFN_SUPPORTED_MAX_ROWS",
    "PERSISTENT_FFN_WORKSPACE_BYTES",
    "W4A8PersistentFFNMegakernel",
    "compile_w4a8_persistent_ffn",
    "launch_w4a8_persistent_ffn",
    "persistent_ffn_workspace_layout",
    "persistent_ffn_workspace_nbytes",
    "push_v2_inbox_nbytes",
]
