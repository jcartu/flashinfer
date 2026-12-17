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

"""Modular SM120 CuTe DSL Persistent Layer Megakernels for TrellisMX P8 (Wave 3).

Splits the transformer decoder layer tail cleanly around P8's 4-rate procedural-NPK
routed MoE FC1/FC2 kernels (zero raw `.cu` files, zero register-spill risk to P8,
zero local stack spill, <= 128 regs/thread at 2 CTAs/SM):

1. ``TrellisMXPreFFNMegakernel`` (1 persistent launch, M = 1..96, world_size in {1, 2, 3, 4}):
   - Full-tail mode (``mode="full_tail"``):
     ``invRoPE + grouped FP16-MMA wo_a + MXFP8 QMMA wo_b + Push-v2 Attention AR (J_XA)
     + Post-Attn mHC (J_OWNA) + FFN mHC/Sinkhorn-20 (J_MIX) + Pre-FFN RMSNorm (J_XNORM)``
   - Fused P8 input preparation:
     ``H512 -> signed suh -> H128 -> P8-permuted MXFP8`` (1-plane OR 2-plane RP2)
     written directly into P8's ``packed_a`` and ``scale_flat`` scratch buffers!
   - Fused Router GEMM + Exact Top-K writing ``topk_ids [M, K]`` (int32) and
     ``topk_weights [M, K]`` (fp32) directly to caller tensors!
   - Fused Early MXFP8 Shared Expert (``sh1 + SwiGLU + sh2 -> shared_out [M, 5120]`` BF16)
     overlapped concurrently inside the same persistent grid!
   - Emits SM120 PDL ``griddepcontrol_launch_dependents()`` for direct chaining into P8 FC1.

2. P8 Routed FC1 + FC2 (unchanged 4-rate NPK kernels via ``P8NativeTPMoE.run_routed_fc1_fc2``).

3. ``TrellisMXPostFFNMegakernel`` (1 persistent launch, M = 1..96, world_size in {1, 2, 3, 4}):
   - Waits via SM120 PDL ``griddepcontrol_wait()`` on P8 FC2.
   - Runs fused ``P8CoupledTopKSum`` (supporting both FP32 post-H128/svh routes AND
     FP16 pre-H128/svh routes -> ``H128 -> svh -> H512``) + ``shared_out``.
   - Streams completed 128-col chunks directly into zero-fence ``Push-v2 MLP PCIe AllReduce (J_XF)``
     (canonical rank summation order 0..world_size-1 for bit-exact multi-GPU parity).
   - Optionally runs fused ``Post-FFN mHC + Next-Layer Pre-Attn RMSNorm + MXFP8 quant (J_PN)``.

Supports:
  - ``world_size=1`` (``oa=8192`` or ``mode="ffn_only"``, ``inter in {768, 1152, 2304}``)
  - ``world_size=2`` (2.35 bpw: ``oa=4096, inter=1152``)
  - ``world_size=3`` (3.00 bpw: ``oa=3072, inter=768``)
  - ``world_size=4`` (``oa=2048, inter=576``)
  - Target (``num_experts=384, top_k=6``) and DSpark Draft (``num_experts=128, top_k=3``)
"""

from __future__ import annotations

import functools
from types import MappingProxyType
from typing import Any, Dict, Mapping, Sequence, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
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
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import align_up, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u8,
    st_global_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.p8.kernels.p8_coupled_topk import (
    _p8_ld_global_bf16x4_to_f32x4,
    _p8_ld_global_cs_v2_u32,
    _p8_ld_global_cs_v4_f32,
    _p8_ld_global_nc_f16x4_to_f32x4,
    _p8_ld_shared_v4_f32,
    _p8_mul_rn_f32,
    _p8_st_global_v2_u32,
    _p8_unpack_f16x4_to_f32x4,
)
from b12x.moe._shared.p8.kernels.route_hoist_dynamic import (
    _p8_h512_mix_reference_order,
    _p8_had128_quad_reference_order,
    _p8_had128_quad_unnormalized,
    _p8_ld_global_nc_bf16x4_to_f16_f32x4,
)

from .persistent_layer._attn_tail import (
    run_gate_tile_full_tail,
    run_mix_tile,
    run_owna_slice,
    run_woa_tile,
    run_wob_tile,
    run_xa_chunk,
    run_xnorm_and_quant_task,
)
from .persistent_layer._intrinsics import (
    atom_add_acq_rel_gpu_i32,
    bf_round_f32,
    cp_async16_hint_u32,
    cp_async16_u32,
    cp_async_commit,
    cp_async_wait_all,
    cp_async_wait_group_1,
    evict_first_policy_pure,
    fast_rcp_f32,
    fast_sqrt_nonneg_f32,
    ld_global_ca_u32,
    ld_global_ca_v4_u32,
    ld_global_ca_v8_u32,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_i64,
    ld_global_cg_v4_f32,
    ld_global_cg_v4_u32,
    ld_global_cs_u32_ro,
    ld_global_nc_f32_ro,
    ld_global_nc_u8_zext_u32_ro,
    ld_global_nc_v4_f32_ro as ld_global_nc_v4_f32,
    ld_relaxed_gpu_u32,
    ldmatrix_x4_u32,
    mma_mxf8_mxf8_m16n8k32_imm,
    pack8_nonzero,
    pack_bf16x2_rn,
    pow2_ceil_ue8m0_and_inv,
    quad_max_f32,
    read_tid_x_barrier,
    red_global_add_v4_f32,
    rsqrt_approx_f32,
    spin_wait_ge_u32,
    st_global_cg_f32,
    st_global_cg_i32,
    st_global_cg_v4_f32,
    st_global_cg_v4_u32,
    st_global_v4_u32,
    st_release_gpu_u32,
    u32_bits_to_f32,
    unpack_bf16x2_fast,
)
from .persistent_layer._layout import (
    LAYER_HC,
    LAYER_HDIM,
    LAYER_HIDDEN,
    LAYER_HIDDEN_K32,
    LAYER_HIDDEN_K128,
    LAYER_INTER_SF_ROW_STRIDE,
    LAYER_MAX_ROWS,
    LAYER_MAX_WOB_KPARTS,
    LAYER_MIX,
    LAYER_MIX_STRIDE,
    LAYER_OAK,
    LAYER_ROPE_DIM,
    LAYER_ROPE_HALF,
    LAYER_SUPPORTED_MAX_ROWS,
    LAYER_SUPPORTED_MODES,
    LAYER_THREADS,
    LAYER_WARPS,
    LAYER_WOA_EVEN_PARTS,
    LAYER_WOA_UNEVEN_PARTS,
    aligned_workspace_layout_oa,
    attach_compiled_meta,
    materialize_default_executor,
    require_persistent_min_compute_sms,
    resolve_cuda_device_index,
    resolve_layer_max_rows,
    resolve_persistent_sm_count,
    validate_compiled_meta,
    validate_full_tail_attn_inputs,
    validate_positions_tensor,
    validate_rank_and_world_size,
    validate_sh_dn_k_stride,
    validate_steering_inputs,
)
from .persistent_layer._push_v2 import (
    PUSH_V2_CHUNK_COLS,
    PUSH_V2_CHUNK_VECS,
    PUSH_V2_CHUNKS,
    PUSH_V2_CTRL_EPOCH_W0_OFF,
    PUSH_V2_CTRL_EPOCH_W1_OFF,
    PUSH_V2_SUPPORTED_WORLD_SIZES,
    PUSH_V2_TWO_SHOT_W0_MIN_M,
    allocate_push_v2_inbox,
    apply_post_mhc_v4,
    finalize_steer_coeffs,
    load_peer_bases,
    pack_peer_ptrs_tensor,
    pub_chunk_byte_off,
    push_v2_inbox_ctrl_offset,
    push_v2_inbox_nbytes,
    push_v2_poll_and_reduce_v4,
    push_v2_send_peers_v4,
    push_v2_slot_nbytes,
    push_v2_stage0_base_bytes,
    reduce_and_store_chunk_ysq,
    run_post_norm_chunk,
    select_peer_base,
)
from .w4a8_persistent_ffn import (
    _ld_global_ca_u32,
    _ld_global_ca_v2_u32,
    _swiglu_and_quant_64,
    _transpose_mma_16x8,
)

# =============================================================================
# Supported Geometries & Workspace Layout
# =============================================================================

TRELLISMX_SUPPORTED_INTERS = (576, 768, 1152, 2304)
TRELLISMX_SUPPORTED_OA = (2048, 3072, 4096, 8192)
TRELLISMX_SUPPORTED_MODES = LAYER_SUPPORTED_MODES
TRELLISMX_SUPPORTED_P8_INPUT_MODES = ("1plane", "rp2")
TRELLISMX_SUPPORTED_WORLD_SIZES = PUSH_V2_SUPPORTED_WORLD_SIZES
TRELLISMX_H512_BLOCKS = LAYER_HIDDEN // 512  # 10
TRELLISMX_SH2_OUT_TILE = 32
TRELLISMX_SH2_OUT_TILES = LAYER_HIDDEN // TRELLISMX_SH2_OUT_TILE  # 160

# Pre-FFN control words (0..30 reset on Pre-FFN final CTA; word 31 = pre_epoch)
_PRE_CTRL_WOA_CURSOR = 0
_PRE_CTRL_WOB_CURSOR = 1
_PRE_CTRL_OWNA_CURSOR = 2
_PRE_CTRL_OWNA_DONE = 3
_PRE_CTRL_OWNA_READY = 4
_PRE_CTRL_MIX_DONE = 5
_PRE_CTRL_MIX_READY = 6
_PRE_CTRL_PHASE0_ARRIVE = 7
_PRE_CTRL_PHASE0_READY = 8
_PRE_CTRL_SH_GU_CURSOR = 9
_PRE_CTRL_SH_GU_TILES_DONE = 10
_PRE_CTRL_SH_GU_READY = 11
_PRE_CTRL_SH_DN_CURSOR = 12
_PRE_CTRL_ATTN_STEER_DONE = 13
_PRE_CTRL_ATTN_STEER_READY = 14
_PRE_CTRL_SH2_ALL_DONE = 15
_PRE_CTRL_SH_STEER_READY = 16
_PRE_CTRL_CTA_DONE = 30
_PRE_CTRL_EPOCH = 31
_PRE_CTRL_WORDS = 32

# Post-FFN control words (0..14 reset on Post-FFN final CTA; word 15 = post_epoch)
_POST_CTRL_XF_CURSOR = 0
_POST_CTRL_XF_ALL_DONE = 1
_POST_CTRL_PN_CURSOR = 2
_POST_CTRL_CTA_DONE = 14
_POST_CTRL_EPOCH = 15
_POST_CTRL_WORDS = 16

trellismx_persistent_layer_inbox_nbytes = push_v2_inbox_nbytes
allocate_trellismx_persistent_layer_inbox = allocate_push_v2_inbox


def default_trellismx_oa_for_intermediate(intermediate: int) -> int:
    """Return canonical attention-output projection dim OA for TP=1..4."""
    inter = int(intermediate)
    if inter == 2304:
        return 8192
    if inter == 1152:
        return 4096
    if inter == 768:
        return 3072
    if inter == 576:
        return 2048
    raise ValueError(
        f"intermediate must be in {TRELLISMX_SUPPORTED_INTERS}, got {intermediate}"
    )


@functools.lru_cache(maxsize=None)
def _trellismx_persistent_layer_workspace_layout_cached(
    inter: int,
    mr: int,
    oa_dim: int,
    full_tail: bool,
) -> Mapping[str, Tuple[int, int]]:
    tg_size = 8 if mr == 8 else 16
    max_tgs = 1 if mr <= 16 else (mr + tg_size - 1) // tg_size
    dense_tg_size = 8 if mr == 8 else (16 if mr == 16 else 32)
    max_dense_tgs = 1 if mr <= 16 else (mr + dense_tg_size - 1) // dense_tg_size
    max_experts = 384
    router_n_blocks = max_experts // 16
    inter_half_tiles = inter // 64
    inter_k128_ceil = (inter + 127) // 128
    layout_oa = aligned_workspace_layout_oa(inter, oa_dim)
    oa_blocks = layout_oa // 64
    oa_k128 = layout_oa // 128

    layout: Dict[str, Tuple[int, int]] = {}
    off = 0

    def alloc(name: str, nbytes: int) -> None:
        nonlocal off
        off = align_up(off, 128)
        layout[name] = (off, nbytes)
        off += nbytes

    # Attention-tail buffers (only allocated when full_tail=True)
    if full_tail:
        alloc("zacc", mr * layout_oa * 4)
        alloc("z_fp8_ptx", mr * oa_k128 * 32 * 4)
        alloc("z_sf_u32", mr * oa_k128 * 4)
        alloc("y_wob_acc", mr * LAYER_HIDDEN * 4)
        alloc("y_wob_local", mr * LAYER_HIDDEN * 2)
        alloc("y_attn", mr * LAYER_HIDDEN * 2)
        alloc("xc", mr * LAYER_HIDDEN * 2)
        alloc("mixp", mr * LAYER_HIDDEN_K32 * LAYER_MIX_STRIDE * 4)
        alloc("rs", mr * 4)
        alloc("y_norm_bf16", mr * LAYER_HIDDEN * 2)
        alloc("woa_arrive", oa_blocks * max_dense_tgs * 4)
        alloc("woa_group_ready", max_dense_tgs * LAYER_MAX_WOB_KPARTS * 4)
        alloc("wob_arrive", (LAYER_HIDDEN // 64) * max_dense_tgs * 4)
        alloc("wob_chunk_done", PUSH_V2_CHUNKS * 4)
        alloc("xa_chunk_done", PUSH_V2_CHUNKS * 4)
    else:
        for name in (
            "zacc",
            "z_fp8_ptx",
            "z_sf_u32",
            "y_wob_acc",
            "y_wob_local",
            "y_attn",
            "xc",
            "mixp",
            "rs",
            "y_norm_bf16",
            "woa_arrive",
            "woa_group_ready",
            "wob_arrive",
            "wob_chunk_done",
            "xa_chunk_done",
        ):
            layout[name] = (0, 0)

    # Pre-FFN Router + Shared Expert buffers
    alloc("y_fp8_b12x", mr * LAYER_HIDDEN_K128 * 32 * 4)
    alloc("y_fp8_ptx", mr * LAYER_HIDDEN_K128 * 32 * 4)
    alloc("y_sf_u32", mr * LAYER_HIDDEN_K128 * 4)
    alloc("router_logits", mr * max_experts * 4)
    alloc("router_arrive", (router_n_blocks * max_tgs + max_tgs + 2) * 4)
    alloc("sh_gu_partials", max_tgs * inter_half_tiles * 2 * tg_size * 64 * 4)
    alloc("sh_gu_arrive", max_tgs * inter_half_tiles * 4)
    alloc("sh_inter_fp8_ptx", mr * inter_k128_ceil * 32 * 4)
    alloc("sh_inter_sf", mr * LAYER_INTER_SF_ROW_STRIDE)
    alloc("steer_dot_chunks", mr * PUSH_V2_CHUNKS * 4)
    alloc("steer_coeff", mr * 4)
    alloc("pre_ctrl", _PRE_CTRL_WORDS * 4)

    # Post-FFN Push-v2 + J_PN buffers (completely disjoint from Pre-FFN ctrl/epoch!)
    alloc("post_local_ffn", mr * LAYER_HIDDEN * 2)
    alloc("post_h512_done", TRELLISMX_H512_BLOCKS * 4)
    alloc("post_h512_ready", TRELLISMX_H512_BLOCKS * 4)
    alloc("post_ysq", mr * PUSH_V2_CHUNKS * 4)
    alloc("post_ctrl", _POST_CTRL_WORDS * 4)

    layout["total"] = (0, align_up(off, 128))
    return MappingProxyType(layout)


def _resolve_trellismx_layout_args(
    intermediate: int,
    max_rows: int,
    oa: int | None,
    full_tail: bool,
) -> Tuple[int, int, int, bool]:
    inter = int(intermediate)
    mr = int(max_rows)
    if inter not in TRELLISMX_SUPPORTED_INTERS:
        raise ValueError(
            f"intermediate must be in {TRELLISMX_SUPPORTED_INTERS}, got {intermediate}"
        )
    if mr not in LAYER_SUPPORTED_MAX_ROWS:
        raise ValueError(
            f"max_rows must be in {LAYER_SUPPORTED_MAX_ROWS}, got {max_rows}"
        )
    oa_dim = default_trellismx_oa_for_intermediate(inter) if oa is None else int(oa)
    if oa_dim not in TRELLISMX_SUPPORTED_OA:
        raise ValueError(f"oa must be in {TRELLISMX_SUPPORTED_OA}, got {oa_dim}")
    return inter, mr, oa_dim, bool(full_tail)


def trellismx_persistent_layer_workspace_layout(
    intermediate: int = 1152,
    max_rows: int = 96,
    *,
    oa: int | None = None,
    full_tail: bool = True,
) -> Dict[str, Tuple[int, int]]:
    """Return 128B-aligned byte offsets & sizes for the combined Pre-FFN + Post-FFN workspace."""
    args = _resolve_trellismx_layout_args(intermediate, max_rows, oa, full_tail)
    return dict(_trellismx_persistent_layer_workspace_layout_cached(*args))


def trellismx_persistent_layer_workspace_nbytes(
    intermediate: int = 1152,
    max_rows: int = 96,
    *,
    oa: int | None = None,
    full_tail: bool = True,
) -> int:
    """Return total zero-initialized workspace size in bytes (128B aligned)."""
    args = _resolve_trellismx_layout_args(intermediate, max_rows, oa, full_tail)
    return _trellismx_persistent_layer_workspace_layout_cached(*args)["total"][1]


# =============================================================================
# Local PTX Micro-Helpers (Zero Stack Spill, Zero Raw .cu)
# =============================================================================


@dsl_user_op
def _f32_round_f16_to_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Round FP32 to IEEE-754 FP16 and widen back to FP32 (exact P8 input boundary)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; cvt.f32.f16 $0, h; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v2_u32_ro(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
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
def _st_shared_v2_u32(
    addr: Int32, u0: Uint32, u1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _is_tok_valid(smem_tok_valid: Int32, tok: Int32) -> Int32:
    word_idx = tok >> Int32(5)
    bit_idx = (tok & Int32(31)).to(Uint32)
    w = ld_shared_i32(smem_tok_valid + (word_idx << Int32(2))).to(Uint32)
    return Int32(1) if (w & (Uint32(1) << bit_idx)) != Uint32(0) else Int32(0)


@cute.jit
def _build_valid_token_mask(
    tid: Int32,
    m_tokens: Int32,
    has_valid_tokens: Int32,
    positions_mode: Int32,
    epoch_addr: Int64,
    num_valid_tokens: cute.Tensor,
    positions: cute.Tensor,
    smem_epoch: Int32,
    smem_mlive: Int32,
    smem_tok_valid: Int32,
) -> None:
    """Thread-0 load of persistent epoch and 96-bit valid token mask + tight m_live."""
    if tid == Int32(0):
        ep_u = ld_relaxed_gpu_u32(epoch_addr)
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
        m0 = Uint32(0)
        m1 = Uint32(0)
        m2 = Uint32(0)
        tight_live = Int32(0)
        t_i = Int32(0)
        while t_i < live_m:
            ok = Int32(1)
            if positions_mode == Int32(1):
                if ld_global_cg_i64(pos_base + (t_i.to(Int64) << Int64(3))) < Int64(0):
                    ok = Int32(0)
            elif positions_mode == Int32(2):
                if ld_global_cg_i32(pos_base + (t_i.to(Int64) << Int64(2))) < Int32(0):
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
            t_i = t_i + Int32(1)
        st_shared_i32(smem_tok_valid + Int32(0), m0.to(Int32))
        st_shared_i32(smem_tok_valid + Int32(4), m1.to(Int32))
        st_shared_i32(smem_tok_valid + Int32(8), m2.to(Int32))
        st_shared_i32(smem_mlive, tight_live)
    cute.arch.sync_threads()


@cute.jit
def _claim_guarded_cursor(
    tid: Int32,
    cursor_addr: Int64,
    total: Int32,
    smem_task0: Int32,
    *,
    pre_sync: cutlass.Constexpr = True,
) -> Int32:
    """Relaxed-guarded dynamic cursor claim broadcast through ``smem_task0``."""
    if cutlass.const_expr(pre_sync):
        cute.arch.sync_threads()
    if tid == Int32(0):
        task_idx = total
        if ld_relaxed_gpu_u32(cursor_addr) < total.to(Uint32):
            task_idx = atom_add_acq_rel_gpu_i32(cursor_addr, Int32(1))
        st_shared_i32(smem_task0, task_idx)
    cute.arch.sync_threads()
    return ld_shared_i32(smem_task0)


# =============================================================================
# Pre-FFN Device Stages: P8 Input Prep, Direct Top-K Writer, FFN-Only Phase 0/Gate
# =============================================================================


@cute.jit
def _run_p8_input_prep_unit(
    unit: Int32,
    lane: Int32,
    m_live: Int32,
    ffn_norm_is_bf16: Int32,
    norm_eps: Float32,
    emit_y_norm: Int32,
    p8_rp2_stride: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    ffn_norm_base: Int64,
    y_norm_in_base: Int64,
    y_norm_out_base: Int64,
    gate_up_suh_base: Int64,
    p8_packed_a_base: Int64,
    p8_scale_base: Int64,
    *,
    fuse_xnorm: cutlass.Constexpr,
    use_ws_ynorm: cutlass.Constexpr,
    p8_input_mode: cutlass.Constexpr,
    ws_off_xc: cutlass.Constexpr,
    ws_off_rs: cutlass.Constexpr,
    ws_off_y_norm_bf16: cutlass.Constexpr,
) -> None:
    """One warp processes one (tok, h512) 512-col block -> P8 H512/suh/H128/MXFP8 (0 SMEM!)."""
    # Fast divide by 10 (exact for unit < 1024)
    tok = ((Int64(unit) * Int64(0xCCCCCCCD)) >> Int64(35)).to(Int32)
    h512 = unit - tok * Int32(TRELLISMX_H512_BLOCKS)
    words_per_row = Int32(LAYER_HIDDEN // 4)  # 1280
    scale_words_per_row = Int32(LAYER_HIDDEN // 128)  # 40
    row_elem_base = Int64(tok) * Int64(LAYER_HIDDEN)

    valid = _is_tok_valid(smem_tok_valid, tok) if tok < m_live else Int32(0)

    if valid == Int32(0):
        for quarter in cutlass.range_constexpr(4):
            col = h512 * Int32(512) + Int32(quarter * 128) + (lane << Int32(2))
            if emit_y_norm != Int32(0):
                _p8_st_global_v2_u32(
                    y_norm_out_base + (row_elem_base + Int64(col)) * Int64(2),
                    Uint32(0),
                    Uint32(0),
                )
            col_word = h512 * Int32(128) + Int32(quarter * 32) + lane
            st_global_u32(
                p8_packed_a_base + Int64(tok * words_per_row + col_word) * Int64(4),
                Uint32(0),
            )
            if cutlass.const_expr(p8_input_mode == "rp2"):
                st_global_u32(
                    p8_packed_a_base
                    + Int64((tok + p8_rp2_stride) * words_per_row + col_word)
                    * Int64(4),
                    Uint32(0),
                )
            if lane == Int32(0):
                scale_col_word = h512 * Int32(4) + Int32(quarter)
                st_global_u32(
                    p8_scale_base
                    + Int64(tok * scale_words_per_row + scale_col_word) * Int64(4),
                    Uint32(0),
                )
                if cutlass.const_expr(p8_input_mode == "rp2"):
                    st_global_u32(
                        p8_scale_base
                        + Int64(
                            (tok + p8_rp2_stride) * scale_words_per_row + scale_col_word
                        )
                        * Int64(4),
                        Uint32(0),
                    )
    else:
        rs_t = Float32(1.0)
        if cutlass.const_expr(fuse_xnorm):
            sq_xc_t = ld_global_ca_u32(
                ws_base + Int64(ws_off_rs) + Int64(tok) * Int64(4)
            )
            rs_t = rsqrt_approx_f32(
                u32_bits_to_f32(sq_xc_t) * Float32(1.0 / float(LAYER_HIDDEN)) + norm_eps
            )

        quarters = tuple(cute.make_rmem_tensor((4,), Float32) for _q in range(4))
        for quarter in cutlass.range_constexpr(4):
            col = h512 * Int32(512) + Int32(quarter * 128) + (lane << Int32(2))
            if cutlass.const_expr(fuse_xnorm):
                xu0, xu1 = _ld_global_ca_v2_u32(
                    ws_base + Int64(ws_off_xc) + (row_elem_base + Int64(col)) * Int64(2)
                )
                xc0, xc1 = unpack_bf16x2_fast(xu0)
                xc2, xc3 = unpack_bf16x2_fast(xu1)
                n0 = Float32(0.0)
                n1 = Float32(0.0)
                n2 = Float32(0.0)
                n3 = Float32(0.0)
                if ffn_norm_is_bf16 != Int32(0):
                    nu0, nu1 = _ld_global_nc_v2_u32_ro(
                        ffn_norm_base + Int64(col) * Int64(2)
                    )
                    n0, n1 = unpack_bf16x2_fast(nu0)
                    n2, n3 = unpack_bf16x2_fast(nu1)
                else:
                    n0, n1, n2, n3 = ld_global_cg_v4_f32(
                        ffn_norm_base + Int64(col) * Int64(4)
                    )
                y0 = bf_round_f32(n0 * (xc0 * rs_t))
                y1 = bf_round_f32(n1 * (xc1 * rs_t))
                y2 = bf_round_f32(n2 * (xc2 * rs_t))
                y3 = bf_round_f32(n3 * (xc3 * rs_t))
                if emit_y_norm != Int32(0):
                    _p8_st_global_v2_u32(
                        y_norm_out_base + (row_elem_base + Int64(col)) * Int64(2),
                        pack_bf16x2_rn(y0, y1),
                        pack_bf16x2_rn(y2, y3),
                    )
                x0 = _f32_round_f16_to_f32(y0)
                x1 = _f32_round_f16_to_f32(y1)
                x2 = _f32_round_f16_to_f32(y2)
                x3 = _f32_round_f16_to_f32(y3)
            else:
                src_y = (
                    ws_base + Int64(ws_off_y_norm_bf16)
                    if cutlass.const_expr(use_ws_ynorm)
                    else y_norm_in_base
                )
                y_addr = src_y + (row_elem_base + Int64(col)) * Int64(2)
                if cutlass.const_expr(use_ws_ynorm):
                    if emit_y_norm != Int32(0):
                        yu0, yu1 = _ld_global_ca_v2_u32(y_addr)
                        _p8_st_global_v2_u32(
                            y_norm_out_base + (row_elem_base + Int64(col)) * Int64(2),
                            yu0,
                            yu1,
                        )
                x0, x1, x2, x3 = _p8_ld_global_nc_bf16x4_to_f16_f32x4(y_addr)

            q0, q1, q2, q3 = _p8_had128_quad_unnormalized(x0, x1, x2, x3, lane)
            quarters[quarter][0] = q0
            quarters[quarter][1] = q1
            quarters[quarter][2] = q2
            quarters[quarter][3] = q3

        for component in cutlass.range_constexpr(4):
            m0, m1, m2, m3 = _p8_h512_mix_reference_order(
                quarters[0][component],
                quarters[1][component],
                quarters[2][component],
                quarters[3][component],
            )
            quarters[0][component] = m0
            quarters[1][component] = m1
            quarters[2][component] = m2
            quarters[3][component] = m3

        block = lane >> Int32(3)
        word = lane & Int32(7)
        src_lo = (
            (block << Int32(3))
            | (word & Int32(4))
            | ((word & Int32(1)) ^ ((word >> Int32(2)) & Int32(1)))
        )
        src_hi = src_lo | Int32(2)

        for quarter in cutlass.range_constexpr(4):
            col = h512 * Int32(512) + Int32(quarter * 128) + (lane << Int32(2))
            su0, su1, su2, su3 = _p8_ld_global_nc_f16x4_to_f32x4(
                gate_up_suh_base + Int64(col) * Int64(2)
            )
            h0 = _p8_mul_rn_f32(quarters[quarter][0], su0)
            h1 = _p8_mul_rn_f32(quarters[quarter][1], su1)
            h2 = _p8_mul_rn_f32(quarters[quarter][2], su2)
            h3 = _p8_mul_rn_f32(quarters[quarter][3], su3)
            h0, h1, h2, h3 = _p8_had128_quad_reference_order(h0, h1, h2, h3, lane)

            u0 = cute.arch.shuffle_sync(h0, src_lo)
            u1 = cute.arch.shuffle_sync(h1, src_lo)
            u2 = cute.arch.shuffle_sync(h2, src_lo)
            u3 = cute.arch.shuffle_sync(h3, src_lo)
            v0 = cute.arch.shuffle_sync(h0, src_hi)
            v1 = cute.arch.shuffle_sync(h1, src_hi)
            v2 = cute.arch.shuffle_sync(h2, src_hi)
            v3 = cute.arch.shuffle_sync(h3, src_hi)
            p0, p1, p2, p3 = u0, u1, v0, v1
            if (word & Int32(2)) != Int32(0):
                p0, p1, p2, p3 = u2, u3, v2, v3

            block_max = fmax_f32(
                fmax_f32(fabs_f32(p0), fabs_f32(p1)),
                fmax_f32(fabs_f32(p2), fabs_f32(p3)),
            )
            for offset in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                block_max = fmax_f32(block_max, other)

            rp2_scale, hi_byte = pow2_ceil_ue8m0(block_max * Float32(1.0 / 448.0))
            hi_inv = ue8m0_to_output_scale(hi_byte)
            hi_u32 = cvt_f32x4_to_e4m3x4(
                p0 * hi_inv, p1 * hi_inv, p2 * hi_inv, p3 * hi_inv
            )
            col_word = h512 * Int32(128) + Int32(quarter * 32) + lane
            st_global_u32(
                p8_packed_a_base + Int64(tok * words_per_row + col_word) * Int64(4),
                hi_u32,
            )
            hi_sb0 = cute.arch.shuffle_sync(hi_byte, Int32(0)) & Uint32(0xFF)
            hi_sb1 = cute.arch.shuffle_sync(hi_byte, Int32(8)) & Uint32(0xFF)
            hi_sb2 = cute.arch.shuffle_sync(hi_byte, Int32(16)) & Uint32(0xFF)
            hi_sb3 = cute.arch.shuffle_sync(hi_byte, Int32(24)) & Uint32(0xFF)
            if lane == Int32(0):
                scale_col_word = h512 * Int32(4) + Int32(quarter)
                st_global_u32(
                    p8_scale_base
                    + Int64(tok * scale_words_per_row + scale_col_word) * Int64(4),
                    hi_sb0
                    | (hi_sb1 << Uint32(8))
                    | (hi_sb2 << Uint32(16))
                    | (hi_sb3 << Uint32(24)),
                )

            if cutlass.const_expr(p8_input_mode == "rp2"):
                dq0, dq1, dq2, dq3 = cvt_e4m3x4_to_f32x4(hi_u32)
                lo0 = p0 - dq0 * rp2_scale
                lo1 = p1 - dq1 * rp2_scale
                lo2 = p2 - dq2 * rp2_scale
                lo3 = p3 - dq3 * rp2_scale
                lo_max = fmax_f32(
                    fmax_f32(fabs_f32(lo0), fabs_f32(lo1)),
                    fmax_f32(fabs_f32(lo2), fabs_f32(lo3)),
                )
                for offset in cutlass.range_constexpr(3):
                    other = cute.arch.shuffle_sync_bfly(lo_max, offset=1 << offset)
                    lo_max = fmax_f32(lo_max, other)
                _, lo_byte = pow2_ceil_ue8m0(lo_max * Float32(1.0 / 448.0))
                lo_inv = ue8m0_to_output_scale(lo_byte)
                lo_u32 = cvt_f32x4_to_e4m3x4(
                    lo0 * lo_inv, lo1 * lo_inv, lo2 * lo_inv, lo3 * lo_inv
                )
                st_global_u32(
                    p8_packed_a_base
                    + Int64((tok + p8_rp2_stride) * words_per_row + col_word)
                    * Int64(4),
                    lo_u32,
                )
                lo_sb0 = cute.arch.shuffle_sync(lo_byte, Int32(0)) & Uint32(0xFF)
                lo_sb1 = cute.arch.shuffle_sync(lo_byte, Int32(8)) & Uint32(0xFF)
                lo_sb2 = cute.arch.shuffle_sync(lo_byte, Int32(16)) & Uint32(0xFF)
                lo_sb3 = cute.arch.shuffle_sync(lo_byte, Int32(24)) & Uint32(0xFF)
                if lane == Int32(0):
                    scale_col_word = h512 * Int32(4) + Int32(quarter)
                    st_global_u32(
                        p8_scale_base
                        + Int64(
                            (tok + p8_rp2_stride) * scale_words_per_row + scale_col_word
                        )
                        * Int64(4),
                        lo_sb0
                        | (lo_sb1 << Uint32(8))
                        | (lo_sb2 << Uint32(16))
                        | (lo_sb3 << Uint32(24)),
                    )


@cute.jit
def _run_ffn_only_quant_task(
    task_idx: Int32,
    total_tasks: Int32,
    m_live: Int32,
    tid: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    y_norm_in_base: Int64,
    *,
    ws_off_y_fp8_ptx: cutlass.Constexpr,
    ws_off_y_sf_u32: cutlass.Constexpr,
    ws_off_phase0_arrive: cutlass.Constexpr,
    ws_off_phase0_ready: cutlass.Constexpr,
) -> None:
    """Quantize external BF16 y_norm -> ws[y_fp8_ptx, y_sf_u32] (2 tokens/CTA, 5 CTAs/pair)."""
    tok_pair = task_idx // Int32(5)
    chunk_p = task_idx - tok_pair * Int32(5)
    t_sub = tid >> Int32(7)  # 0 or 1
    loc_t = tid & Int32(127)  # 0..127 (128 * 8 = 1024 cols)
    tok = (tok_pair << Int32(1)) + t_sub
    if tok < m_live:
        col8 = chunk_p * Int32(1024) + (loc_t << Int32(3))
        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)
        if _is_tok_valid(smem_tok_valid, tok) != Int32(0):
            yu0, yu1, yu2, yu3 = ld_global_ca_v4_u32(
                y_norm_in_base
                + (Int64(tok) * Int64(LAYER_HIDDEN) + Int64(col8)) * Int64(2)
            )
            y0, y1 = unpack_bf16x2_fast(yu0)
            y2, y3 = unpack_bf16x2_fast(yu1)
            y4, y5 = unpack_bf16x2_fast(yu2)
            y6, y7 = unpack_bf16x2_fast(yu3)
        am0 = fmax_f32(fabs_f32(y0), fabs_f32(y1))
        am1 = fmax_f32(fabs_f32(y2), fabs_f32(y3))
        am2 = fmax_f32(fabs_f32(y4), fabs_f32(y5))
        am3 = fmax_f32(fabs_f32(y6), fabs_f32(y7))
        amax = quad_max_f32(fmax_f32(fmax_f32(am0, am1), fmax_f32(am2, am3)))
        sf, inv_s = pow2_ceil_ue8m0_and_inv(amax * Float32(1.0 / 448.0))
        p_lo = cvt_f32x4_to_e4m3x4(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s)
        p_hi = cvt_f32x4_to_e4m3x4(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s)
        blk32 = loc_t >> Int32(2)  # 0..31
        u_in_blk = loc_t & Int32(3)  # 0..3
        kb = (chunk_p << Int32(3)) + (blk32 >> Int32(2))
        s_in_kb = blk32 & Int32(3)
        q_dst0 = (u_in_blk & Int32(1)) << Int32(1)
        hi_dst = u_in_blk >> Int32(1)
        m_kb_base = (tok * Int32(LAYER_HIDDEN_K128) + kb) * Int32(4)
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
        if prev_p0 == total_tasks - Int32(1):
            st_release_gpu_u32(ws_base + Int64(ws_off_phase0_ready), Uint32(1))


@cute.jit
def _run_gate_tile_from_bf16(
    rb: Int32,
    kp: Int32,
    tg: Int32,
    m_live: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    g: Int32,
    q: Int32,
    smem_base: Int32,
    smem_tok_valid: Int32,
    ws_base: Int64,
    y_bf16_base: Int64,
    w_router_base: Int64,
    *,
    num_experts: cutlass.Constexpr,
    tg_size: cutlass.Constexpr,
    max_tgs: cutlass.Constexpr,
    gate_kp: cutlass.Constexpr,
    ws_off_router_logits: cutlass.Constexpr,
    ws_off_router_arrive: cutlass.Constexpr,
) -> None:
    """64-row BF16 Router GEMM from an external BF16 y_norm buffer (mode='ffn_only')."""
    tg_first = tg * Int32(tg_size)
    tg_cnt = cutlass.min(Int32(tg_size), m_live - tg_first)
    sub_half = warp >> Int32(2)
    local_w = warp & Int32(3)
    row_base = rb * Int32(64) + (local_w << Int32(4))
    row_a = row_base + g
    row_b = row_a + Int32(8)
    k_cols = LAYER_HIDDEN // gate_kp  # 256 (max_tgs==1) or 512 (max_tgs>1)
    k_begin = kp * Int32(k_cols)

    acc0 = Float32(0.0)
    acc1 = Float32(0.0)
    acc2 = Float32(0.0)
    acc3 = Float32(0.0)
    e_acc0 = Float32(0.0)
    e_acc1 = Float32(0.0)
    e_acc2 = Float32(0.0)
    e_acc3 = Float32(0.0)

    if tg_cnt > Int32(0):
        # Stage [tg_cnt, k_cols] BF16 into SMEM (<= 16 * 512 * 2 = 16 KiB)
        v_per_tok = k_cols // 8  # 32 or 64
        total_v = tg_cnt * Int32(v_per_tok)
        vi = tid
        while vi < total_v:
            lt = vi // Int32(v_per_tok)
            lv = vi - lt * Int32(v_per_tok)
            tok = tg_first + lt
            u0 = Uint32(0)
            u1 = Uint32(0)
            u2 = Uint32(0)
            u3 = Uint32(0)
            if _is_tok_valid(smem_tok_valid, tok) != Int32(0):
                u0, u1, u2, u3 = ld_global_ca_v4_u32(
                    y_bf16_base
                    + (
                        Int64(tok) * Int64(LAYER_HIDDEN)
                        + Int64(k_begin + (lv << Int32(3)))
                    )
                    * Int64(2)
                )
            st_shared_v4_u32(smem_base + (vi << Int32(4)), u0, u1, u2, u3)
            vi = vi + Int32(LAYER_THREADS)
        cute.arch.sync_threads()

        two_nt = (
            Int32(1)
            if (cutlass.const_expr(tg_size == 16) and tg_cnt > Int32(8))
            else Int32(0)
        )
        tt0 = Int32(0) if cutlass.const_expr(tg_size == 8) else (sub_half << Int32(3))
        has_t0 = Int32(1) if tt0 < tg_cnt else Int32(0)
        lt0 = (tt0 + g) if (tt0 + g) < tg_cnt else (tg_cnt - Int32(1))
        smem_tok0 = smem_base + (lt0 * Int32(k_cols * 2))

        k_steps = k_cols // 16  # 16 (256 cols) or 32 (512 cols)
        if cutlass.const_expr(tg_size == 8):
            s_begin = sub_half * Int32(k_steps // 2)
            s_end = s_begin + Int32(k_steps // 2)
        else:
            s_begin = Int32(0)
            s_end = Int32(k_steps)

        if has_t0 != Int32(0):
            wa_base = w_router_base + (
                Int64(row_a) * Int64(LAYER_HIDDEN) + Int64(k_begin)
            ) * Int64(2)
            wb_base = w_router_base + (
                Int64(row_b) * Int64(LAYER_HIDDEN) + Int64(k_begin)
            ) * Int64(2)
            s_i = s_begin
            while s_i < s_end:
                k_off = (s_i << Int32(4)) + (q << Int32(1))
                # 16 BF16s = 4 x u32 per lane via two 4-byte loads (a0, a2 at k+0, k+8)
                a0_w = ld_global_cs_u32_ro(wa_base + Int64(k_off) * Int64(2))
                a2_w = ld_global_cs_u32_ro(wa_base + Int64(k_off + Int32(8)) * Int64(2))
                a1_w = ld_global_cs_u32_ro(wb_base + Int64(k_off) * Int64(2))
                a3_w = ld_global_cs_u32_ro(wb_base + Int64(k_off + Int32(8)) * Int64(2))
                b0_w = ld_shared_i32(smem_tok0 + (k_off << Int32(1))).to(Uint32)
                b1_w = ld_shared_i32(smem_tok0 + ((k_off + Int32(8)) << Int32(1))).to(
                    Uint32
                )
                acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3, a0_w, a1_w, a2_w, a3_w, b0_w, b1_w
                )
                s_i = s_i + Int32(1)

            v0, v1, v2, v3 = _transpose_mma_16x8(acc0, acc1, acc2, acc3, lane)
            tok_l = (
                tt0 + ((lane & Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
            )
            if tok_l < tg_cnt:
                row_q = (
                    row_base
                    + ((lane >> Int32(4)) << Int32(2))
                    + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
                )
                dst = (
                    ws_base
                    + Int64(ws_off_router_logits)
                    + Int64((tg_first + tok_l) * Int32(num_experts) + row_q) * Int64(4)
                )
                red_global_add_v4_f32(dst, v0, v1, v2, v3)

    cute.arch.sync_threads()
    if tid == Int32(0):
        arr_p = ws_base + Int64(ws_off_router_arrive) + Int64(tg) * Int64(4)
        prev = atom_add_acq_rel_gpu_i32(arr_p, Int32(1))
        if prev == Int32((num_experts // 64) * gate_kp - 1):
            st_global_cg_i32(arr_p, Int32(0))
            st_release_gpu_u32(
                ws_base
                + Int64(ws_off_router_arrive)
                + Int64(Int32(max_tgs) + tg) * Int64(4),
                Uint32(1),
            )


@cute.jit
def _run_route_token_direct(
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
    topk_ids_base: Int64,
    topk_weights_base: Int64,
    *,
    num_experts: cutlass.Constexpr,
    top_k: cutlass.Constexpr,
    max_tgs: cutlass.Constexpr,
    score_func: cutlass.Constexpr,
    ws_off_router_logits: cutlass.Constexpr,
    ws_off_router_arrive: cutlass.Constexpr,
) -> None:
    """1-CTA-per-token 8-warp cooperative Top-K writing (topk_ids, topk_weights) directly."""
    if r_tok < m_live:
        r_tg = Int32(0) if cutlass.const_expr(max_tgs == 1) else (r_tok >> Int32(4))
        if tid == Int32(0):
            spin_wait_ge_u32(
                ws_base
                + Int64(ws_off_router_arrive)
                + Int64(Int32(max_tgs) + r_tg) * Int64(4),
                Uint32(1),
            )
        cute.arch.sync_threads()

    epw = num_experts // 8
    e0 = warp * Int32(epw) + lane
    ok0 = Int32(1) if (cutlass.const_expr(epw >= 32) or lane < Int32(epw)) else Int32(0)
    e1 = warp * Int32(epw) + Int32(32) + lane
    ok1 = (
        Int32(1)
        if (cutlass.const_expr(epw > 32) and lane < Int32(epw - 32))
        else Int32(0)
    )

    x0_r = Float32(0.0)
    x1_r = Float32(0.0)
    if r_tok < m_live:
        logits_row_base = (
            ws_base
            + Int64(ws_off_router_logits)
            + Int64(r_tok * Int32(num_experts)) * Int64(4)
        )
        if ok0 != Int32(0):
            addr0 = logits_row_base + Int64(e0) * Int64(4)
            x0_r = ld_global_cg_f32(addr0)
            st_global_cg_f32(addr0, Float32(0.0))
        if cutlass.const_expr(epw > 32):
            if ok1 != Int32(0):
                addr1 = logits_row_base + Int64(e1) * Int64(4)
                x1_r = ld_global_cg_f32(addr1)
                st_global_cg_f32(addr1, Float32(0.0))

    if r_tok < m_live and _is_tok_valid(smem_tok_valid, r_tok) != Int32(0):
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
            n_cands = 8 * top_k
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
            if lane < Int32(top_k):
                p_idx = r_tok * Int32(top_k) + lane
                st_global_i32(topk_ids_base + Int64(p_idx) * Int64(4), slot_id)
                st_global_f32(
                    topk_weights_base + Int64(p_idx) * Int64(4),
                    slot_sc * inv_sum if slot_id >= Int32(0) else Float32(0.0),
                )
    else:
        if warp == Int32(0) and lane < Int32(top_k):
            p_idx = r_tok * Int32(top_k) + lane
            st_global_i32(topk_ids_base + Int64(p_idx) * Int64(4), Int32(-1))
            st_global_f32(topk_weights_base + Int64(p_idx) * Int64(4), Float32(0.0))


# =============================================================================
# 1. TrellisMXPreFFNMegakernel (1 Persistent Launch -> PDL into P8 FC1)
# =============================================================================


class TrellisMXPreFFNMegakernel:
    """Persistent SM120 Pre-FFN megakernel for TrellisMX P8 (M = 1..96, TP=1..4)."""

    def __init__(
        self,
        *,
        mode: str = "full_tail",
        num_experts: int = 384,
        top_k: int = 6,
        hidden: int = LAYER_HIDDEN,
        intermediate: int = 1152,
        oa: int | None = None,
        max_rows: int = 96,
        ctas_per_sm: int = 2,
        sm_count: int | None = None,
        use_pdl: bool = True,
        score_func: str = "sqrtsoftplus",
        world_size: int = 1,
        p8_input_mode: str = "1plane",
        two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
        inbox_max_rows: int | None = None,
        steer_enabled: bool = False,
    ):
        if mode not in TRELLISMX_SUPPORTED_MODES:
            raise ValueError(
                f"mode must be in {TRELLISMX_SUPPORTED_MODES}, got {mode!r}"
            )
        if num_experts not in (128, 384):
            raise ValueError(f"num_experts must be 128 or 384, got {num_experts}")
        if top_k not in (3, 6):
            raise ValueError(f"top_k must be 3 or 6, got {top_k}")
        if hidden != LAYER_HIDDEN or intermediate not in TRELLISMX_SUPPORTED_INTERS:
            raise ValueError(
                f"requires hidden={LAYER_HIDDEN}, intermediate in {TRELLISMX_SUPPORTED_INTERS}, "
                f"got hidden={hidden}, intermediate={intermediate}"
            )
        if max_rows not in LAYER_SUPPORTED_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in {LAYER_SUPPORTED_MAX_ROWS}, got {max_rows}"
            )
        oa_dim = (
            default_trellismx_oa_for_intermediate(intermediate)
            if oa is None
            else int(oa)
        )
        if oa_dim not in TRELLISMX_SUPPORTED_OA:
            raise ValueError(f"oa must be in {TRELLISMX_SUPPORTED_OA}, got {oa_dim}")
        if ctas_per_sm not in (1, 2):
            raise ValueError(f"ctas_per_sm must be 1 or 2, got {ctas_per_sm}")
        if score_func not in ("sqrtsoftplus", "sigmoid"):
            raise ValueError(
                f"score_func must be 'sqrtsoftplus' or 'sigmoid', got {score_func!r}"
            )
        if world_size not in TRELLISMX_SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"world_size must be in {TRELLISMX_SUPPORTED_WORLD_SIZES}, got {world_size}"
            )
        if p8_input_mode not in TRELLISMX_SUPPORTED_P8_INPUT_MODES:
            raise ValueError(
                f"p8_input_mode must be in {TRELLISMX_SUPPORTED_P8_INPUT_MODES}, got {p8_input_mode!r}"
            )

        self.mode = mode
        self.full_tail = mode == "full_tail"
        self.oa = oa_dim
        self.oa_blocks = oa_dim // 64
        self.woa_uneven = oa_dim == 3072
        self.woa_k_parts = (
            LAYER_WOA_UNEVEN_PARTS if self.woa_uneven else LAYER_WOA_EVEN_PARTS
        )

        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.max_rows = int(max_rows)
        self.span = 8 if max_rows == 8 else 16
        self.tg_size = self.span
        self.max_tgs = (max_rows + self.tg_size - 1) // self.tg_size
        self.dense_tg_size = 8 if max_rows == 8 else (16 if max_rows == 16 else 32)
        self.max_dense_tgs = (max_rows + self.dense_tg_size - 1) // self.dense_tg_size
        self.n64_repack = (intermediate % 128) != 0
        self.inter_half_tiles = intermediate // 64
        self.inter_k128_ceil = (intermediate + 127) // 128

        self.world_size = int(world_size)
        self.p8_input_mode = str(p8_input_mode)
        self.steer_enabled = bool(steer_enabled)
        self.two_shot_w0_min = int(two_shot_w0_min)
        self.inbox_max_rows = int(
            max_rows if inbox_max_rows is None else inbox_max_rows
        )
        if self.inbox_max_rows < self.max_rows:
            raise ValueError(
                f"inbox_max_rows ({self.inbox_max_rows}) must be >= max_rows ({self.max_rows})"
            )
        self.pub_slot_bytes = push_v2_slot_nbytes(self.inbox_max_rows, hidden)
        self.inbox_ctrl_off = push_v2_inbox_ctrl_offset(
            self.inbox_max_rows, world_size, hidden
        )

        self.ctas_per_sm = int(ctas_per_sm)
        self.sm_count = resolve_persistent_sm_count(sm_count)
        self.grid_ctas = self.sm_count * self.ctas_per_sm
        self.use_pdl = bool(use_pdl)
        self.score_func = str(score_func)

        ws_layout = trellismx_persistent_layer_workspace_layout(
            intermediate=intermediate,
            max_rows=max_rows,
            oa=oa_dim,
            full_tail=self.full_tail,
        )
        self._ws_off_zacc = ws_layout["zacc"][0]
        self._ws_off_z_fp8_ptx = ws_layout["z_fp8_ptx"][0]
        self._ws_off_z_sf_u32 = ws_layout["z_sf_u32"][0]
        self._ws_off_y_wob_acc = ws_layout["y_wob_acc"][0]
        self._ws_off_y_wob_local = ws_layout["y_wob_local"][0]
        self._ws_off_y_attn = ws_layout["y_attn"][0]
        self._ws_off_xc = ws_layout["xc"][0]
        self._ws_off_mixp = ws_layout["mixp"][0]
        self._ws_off_rs = ws_layout["rs"][0]
        self._ws_off_y_norm_bf16 = ws_layout["y_norm_bf16"][0]
        self._ws_off_woa_arrive = ws_layout["woa_arrive"][0]
        self._ws_off_woa_group_ready = ws_layout["woa_group_ready"][0]
        self._ws_off_wob_arrive = ws_layout["wob_arrive"][0]
        self._ws_off_wob_chunk_done = ws_layout["wob_chunk_done"][0]
        self._ws_off_xa_chunk_done = ws_layout["xa_chunk_done"][0]
        self._woa_group_ready_words = self.max_dense_tgs * LAYER_MAX_WOB_KPARTS

        self._ws_off_y_fp8_b12x = ws_layout["y_fp8_b12x"][0]
        self._ws_off_y_fp8_ptx = ws_layout["y_fp8_ptx"][0]
        self._ws_off_y_sf_u32 = ws_layout["y_sf_u32"][0]
        self._ws_off_router_logits = ws_layout["router_logits"][0]
        self._ws_off_router_arrive = ws_layout["router_arrive"][0]
        self._ws_off_sh_gu_partials = ws_layout["sh_gu_partials"][0]
        self._ws_off_sh_gu_arrive = ws_layout["sh_gu_arrive"][0]
        self._ws_off_sh_inter_fp8_ptx = ws_layout["sh_inter_fp8_ptx"][0]
        self._ws_off_sh_inter_sf = ws_layout["sh_inter_sf"][0]
        self._ws_off_steer_dot_chunks = ws_layout["steer_dot_chunks"][0]
        self._ws_off_steer_coeff = ws_layout["steer_coeff"][0]
        self._ws_off_pre_ctrl = ws_layout["pre_ctrl"][0]

        self._ws_off_woa_cursor = self._ws_off_pre_ctrl + _PRE_CTRL_WOA_CURSOR * 4
        self._ws_off_wob_cursor = self._ws_off_pre_ctrl + _PRE_CTRL_WOB_CURSOR * 4
        self._ws_off_owna_cursor = self._ws_off_pre_ctrl + _PRE_CTRL_OWNA_CURSOR * 4
        self._ws_off_owna_done = self._ws_off_pre_ctrl + _PRE_CTRL_OWNA_DONE * 4
        self._ws_off_owna_ready = self._ws_off_pre_ctrl + _PRE_CTRL_OWNA_READY * 4
        self._ws_off_mix_done = self._ws_off_pre_ctrl + _PRE_CTRL_MIX_DONE * 4
        self._ws_off_mix_ready = self._ws_off_pre_ctrl + _PRE_CTRL_MIX_READY * 4
        self._ws_off_phase0_arrive = self._ws_off_pre_ctrl + _PRE_CTRL_PHASE0_ARRIVE * 4
        self._ws_off_phase0_ready = self._ws_off_pre_ctrl + _PRE_CTRL_PHASE0_READY * 4
        self._ws_off_sh_gu_cursor = self._ws_off_pre_ctrl + _PRE_CTRL_SH_GU_CURSOR * 4
        self._ws_off_sh_gu_tiles_done = (
            self._ws_off_pre_ctrl + _PRE_CTRL_SH_GU_TILES_DONE * 4
        )
        self._ws_off_sh_gu_ready = self._ws_off_pre_ctrl + _PRE_CTRL_SH_GU_READY * 4
        self._ws_off_sh_dn_cursor = self._ws_off_pre_ctrl + _PRE_CTRL_SH_DN_CURSOR * 4
        self._ws_off_attn_steer_done = (
            self._ws_off_pre_ctrl + _PRE_CTRL_ATTN_STEER_DONE * 4
        )
        self._ws_off_attn_steer_ready = (
            self._ws_off_pre_ctrl + _PRE_CTRL_ATTN_STEER_READY * 4
        )
        self._ws_off_sh2_all_done = self._ws_off_pre_ctrl + _PRE_CTRL_SH2_ALL_DONE * 4
        self._ws_off_sh_steer_ready = (
            self._ws_off_pre_ctrl + _PRE_CTRL_SH_STEER_READY * 4
        )
        self._ws_off_cta_done = self._ws_off_pre_ctrl + _PRE_CTRL_CTA_DONE * 4
        self._ws_off_epoch = self._ws_off_pre_ctrl + _PRE_CTRL_EPOCH * 4

        # SMEM union: 20 KiB for full_tail, 16 KiB for ffn_only (fits 2 CTAs/SM in 48 KiB!).
        # SH1's 2x8 KiB double-buffered cp.async staging requires 16384 B inside the union.
        self._smem_union_bytes = 20480 if self.full_tail else 16384
        assert 16384 <= self._smem_union_bytes
        self._smem_flag_off = self._smem_union_bytes + 0
        self._smem_task0_off = self._smem_union_bytes + 4
        self._smem_epoch_off = self._smem_union_bytes + 8
        self._smem_mlive_off = self._smem_union_bytes + 12
        self._smem_any_steered_off = self._smem_union_bytes + 20
        self._smem_steer_alpha_off = self._smem_union_bytes + 24
        self._smem_tok_valid_off = self._smem_union_bytes + 32
        self._smem_tok_steered_off = self._smem_union_bytes + 48
        self.smem_total_words = (self._smem_union_bytes + 128) // 4

        self.gate_n_blocks = self.num_experts // 64
        self.gate_kp = 20 if self.max_tgs == 1 else 10
        self.gate_tasks_per_tg = self.gate_n_blocks * self.gate_kp
        self.sh_gu_split_k = 4 if (self.max_tgs > 1 or self.intermediate > 1152) else 8
        self.phase0_ctas_per_tok = 5

        max_mix_tiles = ((self.max_rows + 7) // 8) if self.full_tail else 0
        min_grid = max(
            160 if self.num_experts == 384 else 120,
            self.gate_tasks_per_tg + max_mix_tiles,
            max_mix_tiles + 1,
        )
        if self.grid_ctas < min_grid:
            raise ValueError(
                f"grid_ctas={self.grid_ctas} must be >= {min_grid} for "
                f"num_experts={self.num_experts}, max_rows={self.max_rows}, "
                f"mode={self.mode!r}"
            )

    @cute.jit
    def _run_sh1_tile(
        self,
        sh_tg: Int32,
        half_tile: Int32,
        k_split: Int32,
        m_live: Int32,
        live_tgs: Int32,
        swiglu_limit: Float32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        q: Int32,
        smem_base: Int32,
        smem_flag: Int32,
        ws_base: Int64,
        sh_gu_vals_base: Int64,
        sh_gu_sfa_base: Int64,
    ) -> None:
        """One (tg, half_tile=64 rows, k_split) MXFP8 shared gate/up tile + last-split SwiGLU."""
        tg_first = sh_tg * Int32(self.tg_size)
        tg_cnt = cutlass.min(Int32(self.tg_size), m_live - tg_first)
        two_nt = (
            Int32(1)
            if (cutlass.const_expr(self.tg_size == 16) and tg_cnt > Int32(8))
            else Int32(0)
        )
        proj = warp >> Int32(2)  # 0=Gate, 1=Up
        local_w = warp & Int32(3)
        row_base = (
            proj * Int32(self.intermediate)
            + half_tile * Int32(64)
            + local_w * Int32(16)
        )
        sf_row = row_base + g + (lane & Int32(1)) * Int32(8)
        sf_m_tile = sf_row >> Int32(7)
        sf_r4 = (sf_row >> Int32(5)) & Int32(3)
        sf_r32 = sf_row & Int32(31)

        act_tok0 = tg_first + (g if g < tg_cnt else tg_cnt - Int32(1))
        tok1_l = Int32(8) + g
        act_tok1 = tg_first + (tok1_l if tok1_l < tg_cnt else tg_cnt - Int32(1))
        k_per_split_sh = LAYER_HIDDEN_K128 // self.sh_gu_split_k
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
            # Double-buffered 2x8 KiB K64 cp.async weight staging (64 Gate + 64 Up rows x 64B)
            # at smem_base + 0..16383 -> fits inside 16 KiB/20 KiB SMEM union (2 CTAs/SM, 80 KiB L1!).
            r_loc = tid >> Int32(2)  # 0..63
            c16_cp = tid & Int32(3)  # 0..3 (4 * 16B = 64B per K64 half)
            dst_cp = (r_loc << Int32(6)) + (
                (c16_cp ^ ((r_loc >> Int32(1)) & Int32(3))) << Int32(4)
            )
            src_cp_g = (
                sh_gu_vals_base
                + Int64(half_tile * Int32(64) + r_loc) * Int64(LAYER_HIDDEN)
                + Int64(kb_start * Int32(128) + (c16_cp << Int32(4)))
            )
            src_cp_u = src_cp_g + Int64(self.intermediate * LAYER_HIDDEN)
            pol = evict_first_policy_pure()

            # Prologue: prefetch stage 0 (kb_off=0, kh=0) into buffer 0 asynchronously.
            if cutlass.const_expr(self.max_tgs > 1):
                cp_async16_u32(smem_base + dst_cp, src_cp_g)
                cp_async16_u32(smem_base + Int32(4096) + dst_cp, src_cp_u)
            else:
                cp_async16_hint_u32(smem_base + dst_cp, src_cp_g, pol)
                cp_async16_hint_u32(smem_base + Int32(4096) + dst_cp, src_cp_u, pol)
            cp_async_commit()

            row_m = (local_w << Int32(4)) + (lane & Int32(15))
            lane_hi16 = lane >> Int32(4)
            r_swiz = (lane >> Int32(1)) & Int32(3)
            proj_off = proj << Int32(12)
            ldm_off0 = (
                proj_off + (row_m << Int32(6)) + ((lane_hi16 ^ r_swiz) << Int32(4))
            )
            ldm_off1 = (
                proj_off
                + (row_m << Int32(6))
                + (((Int32(2) | lane_hi16) ^ r_swiz) << Int32(4))
            )

            y_ptx_base0 = (
                ws_base
                + Int64(self._ws_off_y_fp8_ptx)
                + Int64(
                    ((act_tok0 * Int32(LAYER_HIDDEN_K128) + kb_start) * Int32(4) + q)
                    * Int32(8)
                )
                * Int64(4)
            )
            y_sf_base0 = (
                ws_base
                + Int64(self._ws_off_y_sf_u32)
                + Int64(act_tok0 * Int32(LAYER_HIDDEN_K128) + kb_start) * Int64(4)
            )
            y_ptx_base1 = (
                ws_base
                + Int64(self._ws_off_y_fp8_ptx)
                + Int64(
                    ((act_tok1 * Int32(LAYER_HIDDEN_K128) + kb_start) * Int32(4) + q)
                    * Int32(8)
                )
                * Int64(4)
            )
            y_sf_base1 = (
                ws_base
                + Int64(self._ws_off_y_sf_u32)
                + Int64(act_tok1 * Int32(LAYER_HIDDEN_K128) + kb_start) * Int64(4)
            )
            sfa_base = sh_gu_sfa_base + Int64(
                ((sf_m_tile * Int32(LAYER_HIDDEN_K128) + kb_start) * Int32(32) + sf_r32)
                * Int32(4)
                + sf_r4
            ) * Int64(4)

            _ld_sh_w = (
                _ld_global_ca_u32
                if cutlass.const_expr(self.max_tgs > 1)
                else ld_global_cs_u32_ro
            )
            for kb_off in cutlass.range(k_per_split_sh, unroll=1):
                # Prefetch kh=1 of current K128 slice into buffer 1 (smem_base + 8192).
                k_byte_h1 = Int64(kb_off) * Int64(128) + Int64(64)
                if cutlass.const_expr(self.max_tgs > 1):
                    cp_async16_u32(
                        smem_base + Int32(8192) + dst_cp, src_cp_g + k_byte_h1
                    )
                    cp_async16_u32(
                        smem_base + Int32(12288) + dst_cp, src_cp_u + k_byte_h1
                    )
                else:
                    cp_async16_hint_u32(
                        smem_base + Int32(8192) + dst_cp, src_cp_g + k_byte_h1, pol
                    )
                    cp_async16_hint_u32(
                        smem_base + Int32(12288) + dst_cp, src_cp_u + k_byte_h1, pol
                    )
                cp_async_commit()

                b0, b1, b2, b3, b4, b5, b6, b7 = ld_global_ca_v8_u32(
                    y_ptx_base0 + Int64(kb_off) * Int64(32 * 4)
                )
                sfb0 = _ld_global_ca_u32(y_sf_base0 + Int64(kb_off) * Int64(4))
                sfa = _ld_sh_w(sfa_base + Int64(kb_off) * Int64(128 * 4))
                c0 = Uint32(0)
                c1 = Uint32(0)
                c2 = Uint32(0)
                c3 = Uint32(0)
                c4 = Uint32(0)
                c5 = Uint32(0)
                c6 = Uint32(0)
                c7 = Uint32(0)
                sfb1 = Uint32(0)
                if cutlass.const_expr(self.tg_size == 16):
                    if two_nt != Int32(0):
                        c0, c1, c2, c3, c4, c5, c6, c7 = ld_global_ca_v8_u32(
                            y_ptx_base1 + Int64(kb_off) * Int64(32 * 4)
                        )
                        sfb1 = _ld_global_ca_u32(y_sf_base1 + Int64(kb_off) * Int64(4))

                cp_async_wait_group_1()
                cute.arch.sync_threads()

                # Consume kh=0 (s=0, s=1) from buffer 0 (smem_base).
                a0, a1, a2, a3 = ldmatrix_x4_u32(smem_base + ldm_off0)
                d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                    d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb0, 0, 0
                )
                if cutlass.const_expr(self.tg_size == 16):
                    if two_nt != Int32(0):
                        e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                            e0, e1, e2, e3, a0, a1, a2, a3, c0, c1, sfa, sfb1, 0, 0
                        )
                a0, a1, a2, a3 = ldmatrix_x4_u32(smem_base + ldm_off1)
                d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                    d0, d1, d2, d3, a0, a1, a2, a3, b2, b3, sfa, sfb0, 1, 1
                )
                if cutlass.const_expr(self.tg_size == 16):
                    if two_nt != Int32(0):
                        e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                            e0, e1, e2, e3, a0, a1, a2, a3, c2, c3, sfa, sfb1, 1, 1
                        )
                cute.arch.sync_threads()

                # Prefetch kh=0 of next K128 slice into buffer 0 (smem_base) if any remain.
                if kb_off + Int32(1) < Int32(k_per_split_sh):
                    k_byte_n = Int64(kb_off + Int32(1)) * Int64(128)
                    if cutlass.const_expr(self.max_tgs > 1):
                        cp_async16_u32(smem_base + dst_cp, src_cp_g + k_byte_n)
                        cp_async16_u32(
                            smem_base + Int32(4096) + dst_cp, src_cp_u + k_byte_n
                        )
                    else:
                        cp_async16_hint_u32(
                            smem_base + dst_cp, src_cp_g + k_byte_n, pol
                        )
                        cp_async16_hint_u32(
                            smem_base + Int32(4096) + dst_cp, src_cp_u + k_byte_n, pol
                        )
                    cp_async_commit()
                    cp_async_wait_group_1()
                else:
                    cp_async_wait_all()
                cute.arch.sync_threads()

                # Consume kh=1 (s=2, s=3) from buffer 1 (smem_base + 8192).
                a0, a1, a2, a3 = ldmatrix_x4_u32(smem_base + Int32(8192) + ldm_off0)
                d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                    d0, d1, d2, d3, a0, a1, a2, a3, b4, b5, sfa, sfb0, 2, 2
                )
                if cutlass.const_expr(self.tg_size == 16):
                    if two_nt != Int32(0):
                        e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                            e0, e1, e2, e3, a0, a1, a2, a3, c4, c5, sfa, sfb1, 2, 2
                        )
                a0, a1, a2, a3 = ldmatrix_x4_u32(smem_base + Int32(8192) + ldm_off1)
                d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                    d0, d1, d2, d3, a0, a1, a2, a3, b6, b7, sfa, sfb0, 3, 3
                )
                if cutlass.const_expr(self.tg_size == 16):
                    if two_nt != Int32(0):
                        e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                            e0, e1, e2, e3, a0, a1, a2, a3, c6, c7, sfa, sfb1, 3, 3
                        )
                cute.arch.sync_threads()

        sh_tile_id = sh_tg * Int32(self.inter_half_tiles) + half_tile
        dst_p_base = (
            ws_base
            + Int64(self._ws_off_sh_gu_partials)
            + Int64((sh_tile_id * Int32(2) + proj) * Int32(self.tg_size * 64))
            * Int64(4)
        )
        v0, v1, v2, v3 = _transpose_mma_16x8(d0, d1, d2, d3, lane)
        tok_l = ((lane & Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
        row_q = (local_w << Int32(4)) + (
            ((lane >> Int32(4)) << Int32(2))
            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        )
        if tok_l < tg_cnt:
            red_global_add_v4_f32(
                dst_p_base + Int64(tok_l * Int32(64) + row_q) * Int64(4),
                v0,
                v1,
                v2,
                v3,
            )
        if cutlass.const_expr(self.tg_size == 16):
            if two_nt != Int32(0):
                u0, u1, u2, u3 = _transpose_mma_16x8(e0, e1, e2, e3, lane)
                tok_l1 = Int32(8) + tok_l
                if tok_l1 < tg_cnt:
                    red_global_add_v4_f32(
                        dst_p_base + Int64(tok_l1 * Int32(64) + row_q) * Int64(4),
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
                sh_ptr = (
                    ws_base
                    + Int64(self._ws_off_sh_gu_partials)
                    + Int64(
                        (sh_tile_id * Int32(2) + p_i) * Int32(self.tg_size * 64)
                        + m_i * Int32(64)
                        + (c4 << Int32(2))
                    )
                    * Int64(4)
                )
                s0, s1, s2, s3 = ld_global_cg_v4_f32(sh_ptr)
                st_global_cg_v4_f32(
                    sh_ptr, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                )
                st_shared_v4_f32(smem_base + elem_bytes, s0, s1, s2, s3)
                v_idx = v_idx + Int32(LAYER_THREADS)
            cute.arch.sync_threads()

            row_pass = Int32(0)
            while row_pass < tg_cnt:
                local_r = row_pass + warp
                if local_r < tg_cnt:
                    glob_tok = tg_first + local_r
                    _swiglu_and_quant_64(
                        smem_base + ((local_r * Int32(64)) << Int32(2)),
                        smem_base
                        + (((Int32(self.tg_size) + local_r) * Int32(64)) << Int32(2)),
                        ws_base
                        + Int64(self._ws_off_sh_inter_fp8_ptx)
                        + Int64(glob_tok * Int32(self.inter_k128_ceil * 32)) * Int64(4),
                        ws_base
                        + Int64(self._ws_off_sh_inter_sf)
                        + Int64(glob_tok * Int32(LAYER_INTER_SF_ROW_STRIDE)),
                        half_tile,
                        lane,
                        swiglu_limit,
                        b12x_order=False,
                        fast_rcp=True,
                    )
                row_pass = row_pass + Int32(LAYER_WARPS)
            cute.arch.sync_threads()
            if tid == Int32(0):
                done_sh = atom_add_acq_rel_gpu_i32(
                    ws_base + Int64(self._ws_off_sh_gu_tiles_done), Int32(1)
                )
                if done_sh == live_tgs * Int32(self.inter_half_tiles) - Int32(1):
                    st_release_gpu_u32(
                        ws_base + Int64(self._ws_off_sh_gu_ready), Uint32(1)
                    )

    @cute.jit
    def _run_sh2_tile(
        self,
        sd_tg: Int32,
        ot: Int32,
        m_live: Int32,
        sh_dn_k_stride: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        q: Int32,
        smem_base: Int32,
        smem_tok_valid: Int32,
        ws_base: Int64,
        sh_dn_vals_base: Int64,
        sh_dn_sfa_base: Int64,
        shared_out_base: Int64,
        total_sh_dn: Int32,
        smem_flag: Int32,
        steer_scale_base: Int64,
        steer_dir_base: Int64,
    ) -> None:
        """One (tg, ot=32 output cols) MXFP8 shared down tile -> caller shared_out BF16.

        Uses 160 output tiles across LAYER_HIDDEN=5120 (4x CTA parallelism vs ot=128).
        Within each 8-warp CTA: 2 row-halves (16 rows each) x 4 K-quarters (K32 sub-slices
        s=0..3 inside every K128 slice), double-buffered 2x4 KiB 128-bit cp.async + ldmatrix,
        4-way intra-CTA SMEM reduction, and coalesced 128-bit BF16 epilogue stores.
        """
        tg_first = sd_tg * Int32(self.tg_size)
        tg_cnt = cutlass.min(Int32(self.tg_size), m_live - tg_first)
        k_quarter = warp >> Int32(1)  # 0..3 (K32 sub-slice inside each K128)
        w_row16 = warp & Int32(1)  # 0..1 (16 output rows each -> 32 rows/CTA)
        two_tile = (
            Int32(1)
            if (cutlass.const_expr(self.tg_size == 16) and tg_cnt > Int32(8))
            else Int32(0)
        )
        tok0_l = (
            g if g < tg_cnt else (tg_cnt - Int32(1) if tg_cnt > Int32(0) else Int32(0))
        )
        act_tok0 = tg_first + tok0_l
        tok1_l = Int32(8) + g
        act_tok1 = tg_first + (
            tok1_l
            if tok1_l < tg_cnt
            else (tg_cnt - Int32(1) if tg_cnt > Int32(0) else Int32(0))
        )

        d0 = Float32(0.0)
        d1 = Float32(0.0)
        d2 = Float32(0.0)
        d3 = Float32(0.0)
        e0 = Float32(0.0)
        e1 = Float32(0.0)
        e2 = Float32(0.0)
        e3 = Float32(0.0)

        if tg_cnt > Int32(0):
            # Double-buffered 2x4 KiB K128 cp.async weight staging at smem_base + 0..8191
            # (32 rows x 128B = 4 KiB per stage, 1 cp.async16 per thread, zero bank conflicts).
            r_loc = tid >> Int32(3)  # 0..31
            c16_cp = tid & Int32(7)  # 0..7
            dst_cp = (r_loc << Int32(7)) + ((c16_cp ^ (r_loc & Int32(7))) << Int32(4))
            src_cp = (
                sh_dn_vals_base
                + Int64(ot * Int32(TRELLISMX_SH2_OUT_TILE) + r_loc)
                * Int64(sh_dn_k_stride)
                + Int64(c16_cp << Int32(4))
            )
            pol = evict_first_policy_pure()

            # Prologue: prefetch K128 slice 0 into buffer 0 (smem_base).
            if cutlass.const_expr(self.max_tgs > 1):
                cp_async16_u32(smem_base + dst_cp, src_cp)
            else:
                cp_async16_hint_u32(smem_base + dst_cp, src_cp, pol)
            cp_async_commit()

            row_m = (w_row16 << Int32(4)) + (lane & Int32(15))
            c16_m = (k_quarter << Int32(1)) | (lane >> Int32(4))
            r8 = lane & Int32(7)
            ldm_off = (row_m << Int32(7)) + ((c16_m ^ r8) << Int32(4))

            row_a = ot * Int32(TRELLISMX_SH2_OUT_TILE) + (w_row16 << Int32(4)) + g
            sf_row = row_a + (lane & Int32(1)) * Int32(8)
            sf_lane_off = (sf_row & Int32(31)) * Int32(4) + (
                (sf_row >> Int32(5)) & Int32(3)
            )
            sfa_ot_base = sh_dn_sfa_base + Int64(
                (ot >> Int32(2)) * Int32(self.inter_k128_ceil * 128)
            ) * Int64(4)
            sf_shift = (k_quarter << Int32(3)).to(Uint32)

            act_fp8_base0 = (
                ws_base
                + Int64(self._ws_off_sh_inter_fp8_ptx)
                + Int64(
                    act_tok0 * Int32(self.inter_k128_ceil * 32)
                    + q * Int32(8)
                    + (k_quarter << Int32(1))
                )
                * Int64(4)
            )
            act_sf_base0 = (
                ws_base
                + Int64(self._ws_off_sh_inter_sf)
                + Int64(act_tok0 * Int32(LAYER_INTER_SF_ROW_STRIDE))
            )
            act_fp8_base1 = (
                ws_base
                + Int64(self._ws_off_sh_inter_fp8_ptx)
                + Int64(
                    act_tok1 * Int32(self.inter_k128_ceil * 32)
                    + q * Int32(8)
                    + (k_quarter << Int32(1))
                )
                * Int64(4)
            )
            act_sf_base1 = (
                ws_base
                + Int64(self._ws_off_sh_inter_sf)
                + Int64(act_tok1 * Int32(LAYER_INTER_SF_ROW_STRIDE))
            )

            _ld_sh_dn = (
                _ld_global_ca_u32
                if cutlass.const_expr(self.max_tgs > 1)
                else ld_global_cs_u32_ro
            )
            if cutlass.const_expr(not self.n64_repack):
                for k128_sl in cutlass.range(self.inter_k128_ceil, unroll=1):
                    if k128_sl + Int32(1) < Int32(self.inter_k128_ceil):
                        next_buf = smem_base + (
                            ((k128_sl + Int32(1)) & Int32(1)) << Int32(12)
                        )
                        k_byte_n = Int64(k128_sl + Int32(1)) * Int64(128)
                        if cutlass.const_expr(self.max_tgs > 1):
                            cp_async16_u32(next_buf + dst_cp, src_cp + k_byte_n)
                        else:
                            cp_async16_hint_u32(
                                next_buf + dst_cp, src_cp + k_byte_n, pol
                            )
                        cp_async_commit()

                    b0, b1 = _ld_global_ca_v2_u32(
                        act_fp8_base0 + Int64(k128_sl) * Int64(32 * 4)
                    )
                    sfb0 = _ld_global_ca_u32(act_sf_base0 + Int64(k128_sl) * Int64(4))
                    sfa = _ld_sh_dn(
                        sfa_ot_base
                        + Int64(k128_sl * Int32(128) + sf_lane_off) * Int64(4)
                    )
                    sfa_s = sfa >> sf_shift
                    sfb0_s = sfb0 >> sf_shift
                    c0 = Uint32(0)
                    c1 = Uint32(0)
                    sfb1_s = Uint32(0)
                    if cutlass.const_expr(self.tg_size == 16):
                        if two_tile != Int32(0):
                            c0, c1 = _ld_global_ca_v2_u32(
                                act_fp8_base1 + Int64(k128_sl) * Int64(32 * 4)
                            )
                            sfb1_s = (
                                _ld_global_ca_u32(
                                    act_sf_base1 + Int64(k128_sl) * Int64(4)
                                )
                                >> sf_shift
                            )

                    if k128_sl + Int32(1) < Int32(self.inter_k128_ceil):
                        cp_async_wait_group_1()
                    else:
                        cp_async_wait_all()
                    cute.arch.sync_threads()

                    cur_buf = smem_base + ((k128_sl & Int32(1)) << Int32(12))
                    w0, w1, w2, w3 = ldmatrix_x4_u32(cur_buf + ldm_off)
                    d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                        d0, d1, d2, d3, w0, w1, w2, w3, b0, b1, sfa_s, sfb0_s, 0, 0
                    )
                    if cutlass.const_expr(self.tg_size == 16):
                        if two_tile != Int32(0):
                            e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                                e0,
                                e1,
                                e2,
                                e3,
                                w0,
                                w1,
                                w2,
                                w3,
                                c0,
                                c1,
                                sfa_s,
                                sfb1_s,
                                0,
                                0,
                            )
                    cute.arch.sync_threads()
            else:
                # N=576: 4 full K128 slices + 64B (2 K32s) in slice 4.
                for k128_sl in cutlass.range(4, unroll=1):
                    next_buf = smem_base + (
                        ((k128_sl + Int32(1)) & Int32(1)) << Int32(12)
                    )
                    k_byte_n = Int64(k128_sl + Int32(1)) * Int64(128)
                    if k128_sl < Int32(3):
                        if cutlass.const_expr(self.max_tgs > 1):
                            cp_async16_u32(next_buf + dst_cp, src_cp + k_byte_n)
                        else:
                            cp_async16_hint_u32(
                                next_buf + dst_cp, src_cp + k_byte_n, pol
                            )
                    else:
                        # Slice 4 only has 64B (c16_cp in 0..3) when sh_dn_k_stride == 576.
                        if c16_cp < Int32(4):
                            if cutlass.const_expr(self.max_tgs > 1):
                                cp_async16_u32(next_buf + dst_cp, src_cp + k_byte_n)
                            else:
                                cp_async16_hint_u32(
                                    next_buf + dst_cp, src_cp + k_byte_n, pol
                                )
                    cp_async_commit()

                    b0, b1 = _ld_global_ca_v2_u32(
                        act_fp8_base0 + Int64(k128_sl) * Int64(32 * 4)
                    )
                    sfb0 = _ld_global_ca_u32(act_sf_base0 + Int64(k128_sl) * Int64(4))
                    sfa = _ld_sh_dn(
                        sfa_ot_base
                        + Int64(k128_sl * Int32(128) + sf_lane_off) * Int64(4)
                    )
                    sfa_s = sfa >> sf_shift
                    sfb0_s = sfb0 >> sf_shift
                    c0 = Uint32(0)
                    c1 = Uint32(0)
                    sfb1_s = Uint32(0)
                    if cutlass.const_expr(self.tg_size == 16):
                        if two_tile != Int32(0):
                            c0, c1 = _ld_global_ca_v2_u32(
                                act_fp8_base1 + Int64(k128_sl) * Int64(32 * 4)
                            )
                            sfb1_s = (
                                _ld_global_ca_u32(
                                    act_sf_base1 + Int64(k128_sl) * Int64(4)
                                )
                                >> sf_shift
                            )

                    cp_async_wait_group_1()
                    cute.arch.sync_threads()

                    cur_buf = smem_base + ((k128_sl & Int32(1)) << Int32(12))
                    w0, w1, w2, w3 = ldmatrix_x4_u32(cur_buf + ldm_off)
                    d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                        d0, d1, d2, d3, w0, w1, w2, w3, b0, b1, sfa_s, sfb0_s, 0, 0
                    )
                    if cutlass.const_expr(self.tg_size == 16):
                        if two_tile != Int32(0):
                            e0, e1, e2, e3 = mma_mxf8_mxf8_m16n8k32_imm(
                                e0,
                                e1,
                                e2,
                                e3,
                                w0,
                                w1,
                                w2,
                                w3,
                                c0,
                                c1,
                                sfa_s,
                                sfb1_s,
                                0,
                                0,
                            )
                    cute.arch.sync_threads()

                # Tail slice 4 (prefetched into buffer 0 = smem_base; only k_quarter in {0, 1}).
                cp_async_wait_all()
                cute.arch.sync_threads()
                if k_quarter < Int32(2):
                    b0, b1 = _ld_global_ca_v2_u32(act_fp8_base0 + Int64(4 * 32 * 4))
                    sfb0_s = _ld_global_ca_u32(act_sf_base0 + Int64(4 * 4)) >> sf_shift
                    sfa_s = (
                        _ld_sh_dn(sfa_ot_base + Int64(4 * 128 + sf_lane_off) * Int64(4))
                        >> sf_shift
                    )
                    w0, w1, w2, w3 = ldmatrix_x4_u32(smem_base + ldm_off)
                    d0, d1, d2, d3 = mma_mxf8_mxf8_m16n8k32_imm(
                        d0, d1, d2, d3, w0, w1, w2, w3, b0, b1, sfa_s, sfb0_s, 0, 0
                    )
                    if cutlass.const_expr(self.tg_size == 16):
                        if two_tile != Int32(0):
                            c0, c1 = _ld_global_ca_v2_u32(
                                act_fp8_base1 + Int64(4 * 32 * 4)
                            )
                            sfb1_s = (
                                _ld_global_ca_u32(act_sf_base1 + Int64(4 * 4))
                                >> sf_shift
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
                                c0,
                                c1,
                                sfa_s,
                                sfb1_s,
                                0,
                                0,
                            )
                cute.arch.sync_threads()

        # 4-way intra-CTA K-quarter SMEM reduction + coalesced 128-bit BF16 epilogue stores.
        # Reuses smem_base + 0..6143 (3 KiB for d + 3 KiB for e) after K-loop sync_threads().
        vd0, vd1, vd2, vd3 = _transpose_mma_16x8(d0, d1, d2, d3, lane)
        ve0 = Float32(0.0)
        ve1 = Float32(0.0)
        ve2 = Float32(0.0)
        ve3 = Float32(0.0)
        if cutlass.const_expr(self.tg_size == 16):
            if two_tile != Int32(0):
                ve0, ve1, ve2, ve3 = _transpose_mma_16x8(e0, e1, e2, e3, lane)

        tok_l = ((lane & Int32(3)) << Int32(1)) + ((lane >> Int32(2)) & Int32(1))
        row_q = (
            (w_row16 << Int32(4))
            + ((lane >> Int32(4)) << Int32(2))
            + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        )
        row_8 = (w_row16 << Int32(4)) + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        red_off = (tok_l * Int32(TRELLISMX_SH2_OUT_TILE) + row_q) << Int32(2)

        if k_quarter != Int32(0) and tok_l < tg_cnt:
            st_shared_v4_f32(
                smem_base + ((k_quarter - Int32(1)) << Int32(10)) + red_off,
                vd0,
                vd1,
                vd2,
                vd3,
            )
        if cutlass.const_expr(self.tg_size == 16):
            if two_tile != Int32(0):
                tok_l1 = Int32(8) + tok_l
                if k_quarter != Int32(1) and tok_l1 < tg_cnt:
                    e_slot = (
                        Int32(0) if k_quarter == Int32(0) else (k_quarter - Int32(1))
                    )
                    st_shared_v4_f32(
                        smem_base + Int32(3072) + (e_slot << Int32(10)) + red_off,
                        ve0,
                        ve1,
                        ve2,
                        ve3,
                    )
        cute.arch.sync_threads()

        if k_quarter == Int32(0):
            s0 = Float32(0.0)
            s1 = Float32(0.0)
            s2 = Float32(0.0)
            s3 = Float32(0.0)
            if tok_l < tg_cnt:
                u1_0, u1_1, u1_2, u1_3 = ld_shared_v4_f32(smem_base + red_off)
                u2_0, u2_1, u2_2, u2_3 = ld_shared_v4_f32(
                    smem_base + Int32(1024) + red_off
                )
                u3_0, u3_1, u3_2, u3_3 = ld_shared_v4_f32(
                    smem_base + Int32(2048) + red_off
                )
                s0 = vd0 + u1_0 + u2_0 + u3_0
                s1 = vd1 + u1_1 + u2_1 + u3_1
                s2 = vd2 + u1_2 + u2_2 + u3_2
                s3 = vd3 + u1_3 + u2_3 + u3_3
            p0 = pack_bf16x2_rn(s0, s1)
            p1 = pack_bf16x2_rn(s2, s3)
            p2 = cute.arch.shuffle_sync_bfly(p0, offset=16)
            p3 = cute.arch.shuffle_sync_bfly(p1, offset=16)
            if lane < Int32(16) and tok_l < tg_cnt:
                tok0 = tg_first + tok_l
                ok0 = _is_tok_valid(smem_tok_valid, tok0)
                dst0 = shared_out_base + Int64(
                    tok0 * Int32(LAYER_HIDDEN)
                    + ot * Int32(TRELLISMX_SH2_OUT_TILE)
                    + row_8
                ) * Int64(2)
                if ok0 != Int32(0):
                    st_global_v4_u32(dst0, p0, p1, p2, p3)
                else:
                    st_global_v4_u32(dst0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        elif cutlass.const_expr(self.tg_size == 16):
            if two_tile != Int32(0) and k_quarter == Int32(1):
                tok_l1 = Int32(8) + tok_l
                s0 = Float32(0.0)
                s1 = Float32(0.0)
                s2 = Float32(0.0)
                s3 = Float32(0.0)
                if tok_l1 < tg_cnt:
                    u0_0, u0_1, u0_2, u0_3 = ld_shared_v4_f32(
                        smem_base + Int32(3072) + red_off
                    )
                    u2_0, u2_1, u2_2, u2_3 = ld_shared_v4_f32(
                        smem_base + Int32(4096) + red_off
                    )
                    u3_0, u3_1, u3_2, u3_3 = ld_shared_v4_f32(
                        smem_base + Int32(5120) + red_off
                    )
                    s0 = ve0 + u0_0 + u2_0 + u3_0
                    s1 = ve1 + u0_1 + u2_1 + u3_1
                    s2 = ve2 + u0_2 + u2_2 + u3_2
                    s3 = ve3 + u0_3 + u2_3 + u3_3
                p0 = pack_bf16x2_rn(s0, s1)
                p1 = pack_bf16x2_rn(s2, s3)
                p2 = cute.arch.shuffle_sync_bfly(p0, offset=16)
                p3 = cute.arch.shuffle_sync_bfly(p1, offset=16)
                if lane < Int32(16) and tok_l1 < tg_cnt:
                    tok1 = tg_first + tok_l1
                    ok1 = _is_tok_valid(smem_tok_valid, tok1)
                    dst1 = shared_out_base + Int64(
                        tok1 * Int32(LAYER_HIDDEN)
                        + ot * Int32(TRELLISMX_SH2_OUT_TILE)
                        + row_8
                    ) * Int64(2)
                    if ok1 != Int32(0):
                        st_global_v4_u32(dst1, p0, p1, p2, p3)
                    else:
                        st_global_v4_u32(
                            dst1, Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        )
        cute.arch.sync_threads()

        # Optional inline Point-2 shared-expert steering: 1-pass 16-subwarp
        # deterministic chunk dot reduction over shared_out[tg_first..tg_first+tg_cnt, ot].
        if cutlass.const_expr(self.steer_enabled):
            smem_any_steered_sd = smem_base + Int32(self._smem_any_steered_off)
            if ld_shared_i32(smem_any_steered_sd) != Int32(0):
                smem_tok_steered_sd = smem_base + Int32(self._smem_tok_steered_off)
                sub_st = tid >> Int32(4)
                vec_st = tid & Int32(15)
                col0_st = ot * Int32(PUSH_V2_CHUNK_COLS) + (vec_st << Int32(3))
                active_st = Int32(1) if sub_st < tg_cnt else Int32(0)
                tok_st = tg_first + sub_st
                steered_st = Int32(0)
                dot_st = Float32(0.0)
                if active_st != Int32(0):
                    steered_st = _is_tok_valid(smem_tok_steered_sd, tok_st)
                    if steered_st != Int32(0):
                        d_ptr = steer_dir_base + (col0_st.to(Int64) << Int64(2))
                        d0, d1, d2, d3 = ld_global_nc_v4_f32(d_ptr)
                        d4, d5, d6, d7 = ld_global_nc_v4_f32(d_ptr + Int64(16))
                        sh_off = (
                            tok_st.to(Int64) * Int64(LAYER_HIDDEN) + col0_st.to(Int64)
                        ) << Int64(1)
                        u0, u1, u2, u3 = ld_global_ca_v4_u32(shared_out_base + sh_off)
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
                    prev_sh2 = atom_add_acq_rel_gpu_i32(
                        ws_base + Int64(self._ws_off_sh2_all_done), Int32(1)
                    )
                    st_shared_i32(
                        smem_flag,
                        Int32(1) if prev_sh2 == total_sh_dn - Int32(1) else Int32(0),
                    )
                cute.arch.sync_threads()
                if ld_shared_i32(smem_flag) == Int32(1):
                    finalize_steer_coeffs(
                        m_live,
                        tid,
                        LAYER_THREADS,
                        smem_base + Int32(self._smem_steer_alpha_off),
                        smem_tok_steered_sd,
                        ws_base + Int64(self._ws_off_steer_dot_chunks),
                        steer_scale_base,
                        ws_base + Int64(self._ws_off_steer_coeff),
                    )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_sh_steer_ready), Uint32(1)
                        )

    @cute.jit
    def __call__(
        self,
        # Attention-tail tensors (DCE'd when full_tail=False)
        o_attn: cute.Pointer,
        cos_sin: cute.Pointer,
        wo_a_vals: cute.Pointer,
        wo_a_scale_mma: cute.Pointer,
        wo_b_vals: cute.Pointer,
        wo_b_scale_mma: cute.Pointer,
        resid0: cute.Pointer,
        attn_post: cute.Pointer,
        attn_comb: cute.Pointer,
        attn_pre: cute.Pointer,
        fn: cute.Pointer,
        hc_scale: cute.Pointer,
        hc_base: cute.Pointer,
        ffn_norm: cute.Pointer,
        resid1: cute.Pointer,
        ffn_pre: cute.Pointer,
        ffn_post: cute.Pointer,
        ffn_comb: cute.Pointer,
        # FFN-only / shared / router / P8 boundary tensors
        y_norm_in: cute.Pointer,
        y_norm_out: cute.Pointer,
        w_router: cute.Pointer,
        correction_bias: cute.Pointer,
        vision_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        positions: cute.Pointer,
        sh_gu_vals: cute.Pointer,
        sh_gu_scale_mma: cute.Pointer,
        sh_dn_vals: cute.Pointer,
        sh_dn_scale_mma: cute.Pointer,
        gate_up_suh: cute.Pointer,
        p8_packed_a: cute.Pointer,
        p8_scale_flat: cute.Pointer,
        topk_ids_out: cute.Pointer,
        topk_weights_out: cute.Pointer,
        shared_out: cute.Pointer,
        ws: cute.Pointer,
        peer_ptrs: cute.Pointer,
        steer_scale: cute.Pointer,
        steer_alpha: cute.Pointer,
        steer_dir: cute.Pointer,
        steer_gain_delta: cute.Pointer,
        # Scalars
        m_tokens: Int32,
        o_stride: Int32,
        ffn_norm_is_bf16: Int32,
        has_vision_bias: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        emit_y_norm: Int32,
        p8_rp2_stride: Int32,
        norm_eps: Float32,
        hc_eps: Float32,
        routed_scaling_factor: Float32,
        swiglu_limit: Float32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((1,))
        self.kernel(
            cute.make_tensor(o_attn, flat),
            cute.make_tensor(cos_sin, flat),
            cute.make_tensor(wo_a_vals, flat),
            cute.make_tensor(wo_a_scale_mma, flat),
            cute.make_tensor(wo_b_vals, flat),
            cute.make_tensor(wo_b_scale_mma, flat),
            cute.make_tensor(resid0, flat),
            cute.make_tensor(attn_post, flat),
            cute.make_tensor(attn_comb, flat),
            cute.make_tensor(attn_pre, flat),
            cute.make_tensor(fn, flat),
            cute.make_tensor(hc_scale, flat),
            cute.make_tensor(hc_base, flat),
            cute.make_tensor(ffn_norm, flat),
            cute.make_tensor(resid1, flat),
            cute.make_tensor(ffn_pre, flat),
            cute.make_tensor(ffn_post, flat),
            cute.make_tensor(ffn_comb, flat),
            cute.make_tensor(y_norm_in, flat),
            cute.make_tensor(y_norm_out, flat),
            cute.make_tensor(w_router, flat),
            cute.make_tensor(correction_bias, flat),
            cute.make_tensor(vision_correction_bias, flat),
            cute.make_tensor(image_mask, flat),
            cute.make_tensor(num_valid_tokens, flat),
            cute.make_tensor(positions, flat),
            cute.make_tensor(sh_gu_vals, flat),
            cute.make_tensor(sh_gu_scale_mma, flat),
            cute.make_tensor(sh_dn_vals, flat),
            cute.make_tensor(sh_dn_scale_mma, flat),
            cute.make_tensor(gate_up_suh, flat),
            cute.make_tensor(p8_packed_a, flat),
            cute.make_tensor(p8_scale_flat, flat),
            cute.make_tensor(topk_ids_out, flat),
            cute.make_tensor(topk_weights_out, flat),
            cute.make_tensor(shared_out, flat),
            cute.make_tensor(ws, flat),
            cute.make_tensor(peer_ptrs, flat),
            cute.make_tensor(steer_scale, flat),
            cute.make_tensor(steer_alpha, flat),
            cute.make_tensor(steer_dir, flat),
            cute.make_tensor(steer_gain_delta, flat),
            m_tokens,
            o_stride,
            ffn_norm_is_bf16,
            has_vision_bias,
            has_valid_tokens,
            positions_mode,
            sh_dn_k_stride,
            rank,
            emit_y_norm,
            p8_rp2_stride,
            norm_eps,
            hc_eps,
            routed_scaling_factor,
            swiglu_limit,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=[LAYER_THREADS, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        o_attn: cute.Tensor,
        cos_sin: cute.Tensor,
        wo_a_vals: cute.Tensor,
        wo_a_scale_mma: cute.Tensor,
        wo_b_vals: cute.Tensor,
        wo_b_scale_mma: cute.Tensor,
        resid0: cute.Tensor,
        attn_post: cute.Tensor,
        attn_comb: cute.Tensor,
        attn_pre: cute.Tensor,
        fn: cute.Tensor,
        hc_scale: cute.Tensor,
        hc_base: cute.Tensor,
        ffn_norm: cute.Tensor,
        resid1: cute.Tensor,
        ffn_pre: cute.Tensor,
        ffn_post: cute.Tensor,
        ffn_comb: cute.Tensor,
        y_norm_in: cute.Tensor,
        y_norm_out: cute.Tensor,
        w_router: cute.Tensor,
        correction_bias: cute.Tensor,
        vision_correction_bias: cute.Tensor,
        image_mask: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        positions: cute.Tensor,
        sh_gu_vals: cute.Tensor,
        sh_gu_scale_mma: cute.Tensor,
        sh_dn_vals: cute.Tensor,
        sh_dn_scale_mma: cute.Tensor,
        gate_up_suh: cute.Tensor,
        p8_packed_a: cute.Tensor,
        p8_scale_flat: cute.Tensor,
        topk_ids_out: cute.Tensor,
        topk_weights_out: cute.Tensor,
        shared_out: cute.Tensor,
        ws: cute.Tensor,
        peer_ptrs: cute.Tensor,
        steer_scale: cute.Tensor,
        steer_alpha: cute.Tensor,
        steer_dir: cute.Tensor,
        steer_gain_delta: cute.Tensor,
        m_tokens: Int32,
        o_stride: Int32,
        ffn_norm_is_bf16: Int32,
        has_vision_bias: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        emit_y_norm: Int32,
        p8_rp2_stride: Int32,
        norm_eps: Float32,
        hc_eps: Float32,
        routed_scaling_factor: Float32,
        swiglu_limit: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        bid = Int32(bidx)
        warp = cute.arch.make_warp_uniform(tid >> Int32(5))
        lane = tid & Int32(31)
        g = lane >> Int32(2)
        q = lane & Int32(3)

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

        # Hoist only immutable peer_ptrs setup ahead of griddepcontrol_wait();
        # pre_epoch_addr is intentionally valid only on tid == 0 (the sole
        # consumer in _build_valid_token_mask).
        pre_epoch_addr = ws_base + Int64(self._ws_off_epoch)
        if cutlass.const_expr(self.world_size > 1 and self.full_tail):
            if tid == Int32(0):
                pp_ep_base = get_ptr_as_int64(peer_ptrs, Int64(0))
                ep_p0, ep_p1, ep_p2, ep_p3 = load_peer_bases(pp_ep_base)
                pre_epoch_addr = select_peer_base(
                    rank, ep_p0, ep_p1, ep_p2, ep_p3, world_size=self.world_size
                ) + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W0_OFF)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        _build_valid_token_mask(
            tid,
            m_tokens,
            has_valid_tokens,
            positions_mode,
            pre_epoch_addr,
            num_valid_tokens,
            positions,
            smem_epoch,
            smem_mlive,
            smem_tok_valid,
        )

        # Read mutable steer_scale / steer_alpha strictly after griddepcontrol_wait();
        # canonical s_t == 0.0 (+0.0 and -0.0) skips all steering work (0-ULP parity).
        if cutlass.const_expr(self.steer_enabled):
            smem_any_steered = smem_base + Int32(self._smem_any_steered_off)
            smem_steer_alpha = smem_base + Int32(self._smem_steer_alpha_off)
            smem_tok_steered = smem_base + Int32(self._smem_tok_steered_off)
            if tid == Int32(0):
                s_scale_base = get_ptr_as_int64(steer_scale, Int64(0))
                s_alpha_base = get_ptr_as_int64(steer_alpha, Int64(0))
                s_alpha_v = ld_global_cg_f32(s_alpha_base)
                m_live_st = ld_shared_i32(smem_mlive)
                st0 = Uint32(0)
                st1 = Uint32(0)
                st2 = Uint32(0)
                any_st = Int32(0)
                t_st = Int32(0)
                while t_st < m_live_st:
                    if _is_tok_valid(smem_tok_valid, t_st) != Int32(0):
                        s_t = ld_global_cg_f32(
                            s_scale_base + (t_st.to(Int64) << Int64(2))
                        )
                        if s_t != Float32(0.0):
                            any_st = Int32(1)
                            bit_v = Uint32(1) << (t_st & Int32(31)).to(Uint32)
                            w_idx = t_st >> Int32(5)
                            if w_idx == Int32(0):
                                st0 = st0 | bit_v
                            elif w_idx == Int32(1):
                                st1 = st1 | bit_v
                            else:
                                st2 = st2 | bit_v
                    t_st = t_st + Int32(1)
                st_shared_i32(smem_any_steered, any_st)
                st_shared_f32(smem_steer_alpha, s_alpha_v)
                st_shared_i32(smem_tok_steered + Int32(0), st0.to(Int32))
                st_shared_i32(smem_tok_steered + Int32(4), st1.to(Int32))
                st_shared_i32(smem_tok_steered + Int32(8), st2.to(Int32))
            cute.arch.sync_threads()

        # =====================================================================
        # STAGE A: Attention Tail (invRoPE + wo_a + wo_b + Push-v2 J_XA + J_OWNA)
        # =====================================================================
        if cutlass.const_expr(self.full_tail):
            m_live_a = ld_shared_i32(smem_mlive)
            live_tgs_a = (
                (Int32(1) if m_live_a > Int32(0) else Int32(0))
                if cutlass.const_expr(self.max_dense_tgs == 1)
                else (
                    (m_live_a + Int32(self.dense_tg_size - 1))
                    // Int32(self.dense_tg_size)
                    if m_live_a > Int32(0)
                    else Int32(0)
                )
            )
            if cutlass.const_expr(self.oa == 3072):
                wob_rbs_per_kp = Int32(12)
            elif cutlass.const_expr(self.oa == 4096):
                wob_rbs_per_kp = Int32(16)
            elif cutlass.const_expr(self.oa == 8192):
                wob_rbs_per_kp = Int32(32)
            else:
                wob_rbs_per_kp = Int32(8)

            total_woa = live_tgs_a * Int32(self.oa_blocks * self.woa_k_parts)
            if total_woa > Int32(0):
                wa_idx = bid
                woa_iter = Int32(0)
                woa_active = Int32(1)
                while woa_active != Int32(0):
                    if woa_iter != Int32(0):
                        if tid == Int32(0):
                            t_wa = Int32(self.grid_ctas) + atom_add_acq_rel_gpu_i32(
                                ws_base + Int64(self._ws_off_woa_cursor), Int32(1)
                            )
                            st_shared_i32(smem_task0, t_wa)
                        cute.arch.sync_threads()
                        wa_idx = ld_shared_i32(smem_task0)
                    woa_iter = Int32(1)
                    if wa_idx >= total_woa:
                        woa_active = Int32(0)
                    else:
                        o_attn_base = get_ptr_as_int64(o_attn, Int64(0))
                        cos_sin_base = get_ptr_as_int64(cos_sin, Int64(0))
                        wo_a_vals_base = get_ptr_as_int64(wo_a_vals, Int64(0))
                        wo_a_sfa_base = get_ptr_as_int64(wo_a_scale_mma, Int64(0))
                        if cutlass.const_expr(self.max_dense_tgs == 1):
                            tg_a = Int32(0)
                            kp_a = wa_idx % Int32(self.woa_k_parts)
                            rb_a = wa_idx // Int32(self.woa_k_parts)
                        else:
                            tg_a = wa_idx % live_tgs_a
                            rem_a = wa_idx // live_tgs_a
                            kp_a = rem_a % Int32(self.woa_k_parts)
                            rb_a = rem_a // Int32(self.woa_k_parts)
                        run_woa_tile(
                            rb_a,
                            kp_a,
                            tg_a,
                            m_live_a,
                            o_stride,
                            wob_rbs_per_kp,
                            tid,
                            warp,
                            lane,
                            g,
                            q,
                            smem_base,
                            smem_flag,
                            smem_tok_valid,
                            ws_base,
                            o_attn_base,
                            cos_sin_base,
                            wo_a_vals_base,
                            wo_a_sfa_base,
                            oa_dim=self.oa,
                            tg_size=self.dense_tg_size,
                            max_tgs=self.max_dense_tgs,
                            woa_uneven=self.woa_uneven,
                            ws_off_zacc=self._ws_off_zacc,
                            ws_off_z_fp8_ptx=self._ws_off_z_fp8_ptx,
                            ws_off_z_sf_u32=self._ws_off_z_sf_u32,
                            ws_off_woa_arrive=self._ws_off_woa_arrive,
                            ws_off_woa_group_ready=self._ws_off_woa_group_ready,
                        )
                        if total_woa <= Int32(self.grid_ctas):
                            woa_active = Int32(0)
                        else:
                            cute.arch.sync_threads()

            # Stage A2 + A3: wo_b + Push-v2 J_XA
            tid_b = read_tid_x_barrier()
            warp_b = cute.arch.make_warp_uniform(tid_b >> Int32(5))
            lane_b = tid_b & Int32(31)
            g_b = lane_b >> Int32(2)
            q_b = lane_b & Int32(3)
            m_live_b = ld_shared_i32(smem_mlive)
            live_tgs_b = (
                (Int32(1) if m_live_b > Int32(0) else Int32(0))
                if cutlass.const_expr(self.max_dense_tgs == 1)
                else (
                    (m_live_b + Int32(self.dense_tg_size - 1))
                    // Int32(self.dense_tg_size)
                    if m_live_b > Int32(0)
                    else Int32(0)
                )
            )
            if cutlass.const_expr(self.oa == 3072):
                wob_kp_b, wob_k128_b, wob_rbs_b = Int32(4), Int32(6), Int32(12)
            elif cutlass.const_expr(self.oa == 4096):
                wob_kp_b, wob_k128_b, wob_rbs_b = Int32(4), Int32(8), Int32(16)
            elif cutlass.const_expr(self.oa == 8192):
                wob_kp_b, wob_k128_b, wob_rbs_b = Int32(4), Int32(16), Int32(32)
            else:
                wob_kp_b, wob_k128_b, wob_rbs_b = Int32(4), Int32(4), Int32(8)

            per_chunk_b = Int32(2) * wob_kp_b * live_tgs_b
            total_wob = (
                Int32(PUSH_V2_CHUNKS)
                if m_live_b == Int32(0)
                else Int32(PUSH_V2_CHUNKS) * per_chunk_b
            )
            lockfree_wob = self.max_dense_tgs == 1 and self.grid_ctas >= 320
            wb_idx = bid
            wob_active = Int32(1)
            while wob_active != Int32(0):
                if cutlass.const_expr(not lockfree_wob):
                    if tid_b == Int32(0):
                        t_wb = atom_add_acq_rel_gpu_i32(
                            ws_base + Int64(self._ws_off_wob_cursor), Int32(1)
                        )
                        st_shared_i32(smem_task0, t_wb)
                    cute.arch.sync_threads()
                    wb_idx = ld_shared_i32(smem_task0)
                if wb_idx >= total_wob:
                    wob_active = Int32(0)
                else:
                    if cutlass.const_expr(lockfree_wob):
                        wob_active = Int32(0)
                    do_xa = Int32(0)
                    xa_chunk = Int32(0)
                    peer_ptrs_a_base = get_ptr_as_int64(peer_ptrs, Int64(0))
                    if m_live_b == Int32(0):
                        xa_chunk = wb_idx
                        do_xa = Int32(1)
                    else:
                        wo_b_vals_base = get_ptr_as_int64(wo_b_vals, Int64(0))
                        wo_b_sfa_base = get_ptr_as_int64(wo_b_scale_mma, Int64(0))
                        xa_chunk = wb_idx // per_chunk_b
                        rem_b = wb_idx % per_chunk_b
                        if cutlass.const_expr(self.max_dense_tgs == 1):
                            tg_b = Int32(0)
                            rem2_b = rem_b
                        else:
                            tg_b = rem_b % live_tgs_b
                            rem2_b = rem_b // live_tgs_b
                        rb_half = rem2_b & Int32(1)
                        kp_b = rem2_b >> Int32(1)
                        rb_b = (xa_chunk << Int32(1)) + rb_half
                        do_xa = run_wob_tile(
                            rb_b,
                            kp_b,
                            tg_b,
                            m_tokens,
                            m_live_b,
                            live_tgs_b,
                            wob_kp_b,
                            wob_k128_b,
                            wob_rbs_b,
                            tid_b,
                            warp_b,
                            lane_b,
                            g_b,
                            q_b,
                            rank,
                            smem_base,
                            smem_flag,
                            smem_epoch,
                            smem_tok_valid,
                            ws_base,
                            wo_b_vals_base,
                            wo_b_sfa_base,
                            peer_ptrs_a_base,
                            oa_dim=self.oa,
                            tg_size=self.dense_tg_size,
                            max_tgs=self.max_dense_tgs,
                            world_size=self.world_size,
                            max_rows=self.max_rows,
                            inbox_max_rows=self.inbox_max_rows,
                            pub_slot_bytes=self.pub_slot_bytes,
                            two_shot_w0_min=self.two_shot_w0_min,
                            ws_off_z_fp8_ptx=self._ws_off_z_fp8_ptx,
                            ws_off_z_sf_u32=self._ws_off_z_sf_u32,
                            ws_off_y_wob_acc=self._ws_off_y_wob_acc,
                            ws_off_y_wob_local=self._ws_off_y_wob_local,
                            ws_off_y_attn=self._ws_off_y_attn,
                            ws_off_woa_group_ready=self._ws_off_woa_group_ready,
                            ws_off_wob_arrive=self._ws_off_wob_arrive,
                            ws_off_wob_chunk_done=self._ws_off_wob_chunk_done,
                        )
                    if do_xa != Int32(0):
                        steer_scale_xa = Int64(0)
                        steer_dir_xa = Int64(0)
                        if cutlass.const_expr(self.steer_enabled):
                            steer_scale_xa = get_ptr_as_int64(steer_scale, Int64(0))
                            steer_dir_xa = get_ptr_as_int64(steer_dir, Int64(0))
                        run_xa_chunk(
                            xa_chunk,
                            m_tokens,
                            m_live_b,
                            tid_b,
                            rank,
                            smem_base,
                            smem_epoch,
                            smem_tok_valid,
                            ws_base,
                            peer_ptrs_a_base,
                            world_size=self.world_size,
                            max_rows=self.max_rows,
                            inbox_max_rows=self.inbox_max_rows,
                            pub_slot_bytes=self.pub_slot_bytes,
                            smem_union_bytes=self._smem_union_bytes,
                            two_shot_w0_min=self.two_shot_w0_min,
                            ws_off_y_wob_local=self._ws_off_y_wob_local,
                            ws_off_y_attn=self._ws_off_y_attn,
                            ws_off_xa_chunk_done=self._ws_off_xa_chunk_done,
                            steer_enabled=self.steer_enabled,
                            smem_flag=smem_flag,
                            smem_any_steered=smem_base
                            + Int32(self._smem_any_steered_off),
                            smem_steer_alpha=smem_base
                            + Int32(self._smem_steer_alpha_off),
                            smem_tok_steered=smem_base
                            + Int32(self._smem_tok_steered_off),
                            steer_scale_base=steer_scale_xa,
                            steer_dir_base=steer_dir_xa,
                            ws_off_steer_dot_chunks=self._ws_off_steer_dot_chunks,
                            ws_off_steer_coeff=self._ws_off_steer_coeff,
                            ws_off_attn_steer_done=self._ws_off_attn_steer_done,
                            ws_off_attn_steer_ready=self._ws_off_attn_steer_ready,
                        )
                    if cutlass.const_expr(not lockfree_wob):
                        if m_live_b == Int32(0):
                            cute.arch.sync_threads()

            # Stage A4: J_OWNA (Post-Attn mHC + fn projection)
            tid_o = read_tid_x_barrier()
            warp_o = cute.arch.make_warp_uniform(tid_o >> Int32(5))
            lane_o = tid_o & Int32(31)
            m_live_o = ld_shared_i32(smem_mlive)
            owna_spans = (
                Int32(1)
                if cutlass.const_expr(self.max_rows == 8)
                else (Int32(2) if m_tokens > Int32(8) else Int32(1))
            )
            total_owna = Int32(LAYER_HIDDEN_K32) * owna_spans
            if cutlass.const_expr(lockfree_wob):
                ow_idx = (
                    (bid - total_wob)
                    if bid >= total_wob
                    else (bid + Int32(self.grid_ctas) - total_wob)
                )
                if ow_idx < total_owna:
                    s_ow = (
                        ow_idx
                        if cutlass.const_expr(self.max_rows == 8)
                        else (ow_idx // owna_spans)
                    )
                    span_ow = (
                        Int32(0)
                        if cutlass.const_expr(self.max_rows == 8)
                        else (ow_idx % owna_spans)
                    )
                    steer_scale_ow = Int64(0)
                    steer_dir_ow = Int64(0)
                    steer_gain_ow = Int64(0)
                    if cutlass.const_expr(self.steer_enabled):
                        steer_scale_ow = get_ptr_as_int64(steer_scale, Int64(0))
                        steer_dir_ow = get_ptr_as_int64(steer_dir, Int64(0))
                        steer_gain_ow = get_ptr_as_int64(steer_gain_delta, Int64(0))
                    run_owna_slice(
                        s_ow,
                        span_ow,
                        owna_spans,
                        m_tokens,
                        m_live_o,
                        tid_o,
                        warp_o,
                        lane_o,
                        smem_base,
                        smem_tok_valid,
                        ws_base,
                        get_ptr_as_int64(resid0, Int64(0)),
                        get_ptr_as_int64(attn_post, Int64(0)),
                        get_ptr_as_int64(attn_comb, Int64(0)),
                        get_ptr_as_int64(attn_pre, Int64(0)),
                        get_ptr_as_int64(fn, Int64(0)),
                        get_ptr_as_int64(resid1, Int64(0)),
                        ws_off_y_attn=self._ws_off_y_attn,
                        ws_off_xc=self._ws_off_xc,
                        ws_off_mixp=self._ws_off_mixp,
                        ws_off_rs=self._ws_off_rs,
                        ws_off_xa_chunk_done=self._ws_off_xa_chunk_done,
                        ws_off_owna_done=self._ws_off_owna_done,
                        ws_off_owna_ready=self._ws_off_owna_ready,
                        steer_enabled=self.steer_enabled,
                        smem_any_steered=smem_base + Int32(self._smem_any_steered_off),
                        smem_tok_steered=smem_base + Int32(self._smem_tok_steered_off),
                        steer_scale_base=steer_scale_ow,
                        steer_dir_base=steer_dir_ow,
                        steer_gain_delta_base=steer_gain_ow,
                        ws_off_steer_coeff=self._ws_off_steer_coeff,
                        ws_off_attn_steer_ready=self._ws_off_attn_steer_ready,
                    )
            else:
                owna_active = Int32(1)
                while owna_active != Int32(0):
                    if tid_o == Int32(0):
                        t_ow = atom_add_acq_rel_gpu_i32(
                            ws_base + Int64(self._ws_off_owna_cursor), Int32(1)
                        )
                        st_shared_i32(smem_task0, t_ow)
                    cute.arch.sync_threads()
                    ow_idx = ld_shared_i32(smem_task0)
                    if ow_idx >= total_owna:
                        owna_active = Int32(0)
                    else:
                        s_ow = (
                            ow_idx
                            if cutlass.const_expr(self.max_rows == 8)
                            else (ow_idx // owna_spans)
                        )
                        span_ow = (
                            Int32(0)
                            if cutlass.const_expr(self.max_rows == 8)
                            else (ow_idx % owna_spans)
                        )
                        steer_scale_ow = Int64(0)
                        steer_dir_ow = Int64(0)
                        steer_gain_ow = Int64(0)
                        if cutlass.const_expr(self.steer_enabled):
                            steer_scale_ow = get_ptr_as_int64(steer_scale, Int64(0))
                            steer_dir_ow = get_ptr_as_int64(steer_dir, Int64(0))
                            steer_gain_ow = get_ptr_as_int64(steer_gain_delta, Int64(0))
                        run_owna_slice(
                            s_ow,
                            span_ow,
                            owna_spans,
                            m_tokens,
                            m_live_o,
                            tid_o,
                            warp_o,
                            lane_o,
                            smem_base,
                            smem_tok_valid,
                            ws_base,
                            get_ptr_as_int64(resid0, Int64(0)),
                            get_ptr_as_int64(attn_post, Int64(0)),
                            get_ptr_as_int64(attn_comb, Int64(0)),
                            get_ptr_as_int64(attn_pre, Int64(0)),
                            get_ptr_as_int64(fn, Int64(0)),
                            get_ptr_as_int64(resid1, Int64(0)),
                            ws_off_y_attn=self._ws_off_y_attn,
                            ws_off_xc=self._ws_off_xc,
                            ws_off_mixp=self._ws_off_mixp,
                            ws_off_rs=self._ws_off_rs,
                            ws_off_xa_chunk_done=self._ws_off_xa_chunk_done,
                            ws_off_owna_done=self._ws_off_owna_done,
                            ws_off_owna_ready=self._ws_off_owna_ready,
                            steer_enabled=self.steer_enabled,
                            smem_any_steered=smem_base
                            + Int32(self._smem_any_steered_off),
                            smem_tok_steered=smem_base
                            + Int32(self._smem_tok_steered_off),
                            steer_scale_base=steer_scale_ow,
                            steer_dir_base=steer_dir_ow,
                            steer_gain_delta_base=steer_gain_ow,
                            ws_off_steer_coeff=self._ws_off_steer_coeff,
                            ws_off_attn_steer_ready=self._ws_off_attn_steer_ready,
                        )
                        if total_owna <= Int32(self.grid_ctas):
                            owna_active = Int32(0)

            if tid_o == Int32(0):
                spin_wait_ge_u32(ws_base + Int64(self._ws_off_owna_ready), Uint32(1))
            cute.arch.sync_threads()

        # =====================================================================
        # STAGE B: J_MIX (full_tail) + J_XNORM + Router (J_GATE + Top-K)
        #          + Fused P8 Input Prep (H512 -> suh -> H128 -> MXFP8)
        #          + Early MXFP8 Shared Expert (SH1 + SwiGLU + SH2 -> shared_out)
        # =====================================================================
        tid_f = read_tid_x_barrier()
        warp_f = cute.arch.make_warp_uniform(tid_f >> Int32(5))
        lane_f = tid_f & Int32(31)
        g_f = lane_f >> Int32(2)
        q_f = lane_f & Int32(3)
        m_live_f = ld_shared_i32(smem_mlive)

        ffn_norm_base = get_ptr_as_int64(ffn_norm, Int64(0))
        y_norm_in_base = get_ptr_as_int64(y_norm_in, Int64(0))
        y_norm_out_base = get_ptr_as_int64(y_norm_out, Int64(0))
        w_router_base = get_ptr_as_int64(w_router, Int64(0))
        cb_base = get_ptr_as_int64(correction_bias, Int64(0))
        vcb_base = get_ptr_as_int64(vision_correction_bias, Int64(0))
        im_base = get_ptr_as_int64(image_mask, Int64(0))
        gate_up_suh_base = get_ptr_as_int64(gate_up_suh, Int64(0))
        p8_packed_a_base = get_ptr_as_int64(p8_packed_a, Int64(0))
        p8_scale_base = get_ptr_as_int64(p8_scale_flat, Int64(0))
        topk_ids_base = get_ptr_as_int64(topk_ids_out, Int64(0))
        topk_weights_base = get_ptr_as_int64(topk_weights_out, Int64(0))

        # Step B1: J_MIX (top ceil(M/8) CTAs in full_tail) + Phase 0 / J_XNORM / J_GATE
        num_mix_tiles = (
            ((m_tokens + Int32(7)) >> Int32(3))
            if cutlass.const_expr(self.full_tail)
            else Int32(0)
        )
        mix_slot = Int32(self.grid_ctas - 1) - bid
        if cutlass.const_expr(self.full_tail):
            if mix_slot < num_mix_tiles:
                run_mix_tile(
                    mix_slot,
                    num_mix_tiles,
                    m_tokens,
                    tid_f,
                    warp_f,
                    lane_f,
                    ws_base,
                    get_ptr_as_int64(hc_scale, Int64(0)),
                    get_ptr_as_int64(hc_base, Int64(0)),
                    get_ptr_as_int64(ffn_pre, Int64(0)),
                    get_ptr_as_int64(ffn_post, Int64(0)),
                    get_ptr_as_int64(ffn_comb, Int64(0)),
                    norm_eps,
                    hc_eps,
                    ws_off_mixp=self._ws_off_mixp,
                    ws_off_mix_done=self._ws_off_mix_done,
                    ws_off_mix_ready=self._ws_off_mix_ready,
                )
            elif cutlass.const_expr(self.max_tgs == 1):
                if m_live_f == Int32(0):
                    if bid == Int32(0) and tid_f == Int32(0):
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                        )
                elif bid < Int32(self.gate_tasks_per_tg):
                    rb_g = bid // Int32(self.gate_kp)
                    kp_g = bid % Int32(self.gate_kp)
                    run_gate_tile_full_tail(
                        rb_g,
                        kp_g,
                        Int32(0),
                        m_live_f,
                        ffn_norm_is_bf16,
                        norm_eps,
                        tid_f,
                        warp_f,
                        lane_f,
                        g_f,
                        q_f,
                        smem_base,
                        smem_tok_valid,
                        ws_base,
                        ffn_norm_base,
                        w_router_base,
                        num_experts=self.num_experts,
                        tg_size=self.tg_size,
                        max_tgs=self.max_tgs,
                        gate_kp=self.gate_kp,
                        ws_off_xc=self._ws_off_xc,
                        ws_off_rs=self._ws_off_rs,
                        ws_off_y_norm_bf16=self._ws_off_y_norm_bf16,
                        ws_off_y_fp8_b12x=self._ws_off_y_fp8_b12x,
                        ws_off_y_fp8_ptx=self._ws_off_y_fp8_ptx,
                        ws_off_y_sf_u32=self._ws_off_y_sf_u32,
                        ws_off_phase0_arrive=self._ws_off_phase0_arrive,
                        ws_off_phase0_ready=self._ws_off_phase0_ready,
                        ws_off_router_logits=self._ws_off_router_logits,
                        ws_off_router_arrive=self._ws_off_router_arrive,
                    )
            else:
                total_xn = ((m_live_f + Int32(1)) >> Int32(1)) * Int32(
                    self.phase0_ctas_per_tok
                )
                if total_xn == Int32(0):
                    if bid == Int32(0) and tid_f == Int32(0):
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                        )
                else:
                    xn_stride = Int32(self.grid_ctas) - num_mix_tiles
                    xn_idx = bid
                    while xn_idx < total_xn:
                        run_xnorm_and_quant_task(
                            xn_idx,
                            total_xn,
                            m_live_f,
                            ffn_norm_is_bf16,
                            norm_eps,
                            tid_f,
                            smem_tok_valid,
                            ws_base,
                            ffn_norm_base,
                            ws_off_xc=self._ws_off_xc,
                            ws_off_rs=self._ws_off_rs,
                            ws_off_y_norm_bf16=self._ws_off_y_norm_bf16,
                            ws_off_y_fp8_b12x=self._ws_off_y_fp8_b12x,
                            ws_off_y_fp8_ptx=self._ws_off_y_fp8_ptx,
                            ws_off_y_sf_u32=self._ws_off_y_sf_u32,
                            ws_off_phase0_arrive=self._ws_off_phase0_arrive,
                            ws_off_phase0_ready=self._ws_off_phase0_ready,
                        )
                        xn_idx = xn_idx + xn_stride
        else:
            # ffn_only: quantize external y_norm -> ws[y_fp8_ptx, y_sf_u32] for SH1
            total_p0 = ((m_live_f + Int32(1)) >> Int32(1)) * Int32(
                self.phase0_ctas_per_tok
            )
            if total_p0 == Int32(0):
                if bid == Int32(0) and tid_f == Int32(0):
                    st_release_gpu_u32(
                        ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                    )
            else:
                p0_idx = bid
                while p0_idx < total_p0:
                    _run_ffn_only_quant_task(
                        p0_idx,
                        total_p0,
                        m_live_f,
                        tid_f,
                        smem_tok_valid,
                        ws_base,
                        y_norm_in_base,
                        ws_off_y_fp8_ptx=self._ws_off_y_fp8_ptx,
                        ws_off_y_sf_u32=self._ws_off_y_sf_u32,
                        ws_off_phase0_arrive=self._ws_off_phase0_arrive,
                        ws_off_phase0_ready=self._ws_off_phase0_ready,
                    )
                    p0_idx = p0_idx + Int32(self.grid_ctas)

        # Wait for phase0_ready when needed before J_GATE (r96 full_tail) / P8 Input Prep (r96 full_tail) / SH1
        if cutlass.const_expr(
            (self.full_tail and self.max_tgs > 1) or (not self.full_tail)
        ):
            if tid_f == Int32(0):
                spin_wait_ge_u32(ws_base + Int64(self._ws_off_phase0_ready), Uint32(1))
            cute.arch.sync_threads()

        # Step B2: Fused P8 Input Preparation (H512 -> suh -> H128 -> MXFP8 1plane/rp2)
        # 10 warps/token -> up to 960 warp-units across 3008 warps (1 single wave!)
        total_p8_units = m_tokens * Int32(TRELLISMX_H512_BLOCKS)
        total_warps = Int32(self.grid_ctas * LAYER_WARPS)
        u_p8 = (bid << Int32(3)) + warp_f
        while u_p8 < total_p8_units:
            _run_p8_input_prep_unit(
                u_p8,
                lane_f,
                m_live_f,
                ffn_norm_is_bf16,
                norm_eps,
                emit_y_norm,
                p8_rp2_stride,
                smem_tok_valid,
                ws_base,
                ffn_norm_base,
                y_norm_in_base,
                y_norm_out_base,
                gate_up_suh_base,
                p8_packed_a_base,
                p8_scale_base,
                fuse_xnorm=(self.full_tail and self.max_tgs == 1),
                use_ws_ynorm=(self.full_tail and self.max_tgs > 1),
                p8_input_mode=self.p8_input_mode,
                ws_off_xc=self._ws_off_xc,
                ws_off_rs=self._ws_off_rs,
                ws_off_y_norm_bf16=self._ws_off_y_norm_bf16,
            )
            u_p8 = u_p8 + total_warps

        # Step B3: Router GEMM (r96 full_tail or any ffn_only) + Router Top-K -> (topk_ids, topk_weights)
        live_tgs_f = (
            (Int32(1) if m_live_f > Int32(0) else Int32(0))
            if cutlass.const_expr(self.max_tgs == 1)
            else (
                (m_live_f + Int32(self.tg_size - 1)) // Int32(self.tg_size)
                if m_live_f > Int32(0)
                else Int32(0)
            )
        )
        if cutlass.const_expr(
            (self.full_tail and self.max_tgs > 1) or (not self.full_tail)
        ):
            total_gate = live_tgs_f * Int32(self.gate_tasks_per_tg)
            g_idx = bid
            while g_idx < total_gate:
                if cutlass.const_expr(self.max_tgs == 1):
                    tg_g = Int32(0)
                    rem_g = g_idx
                else:
                    tg_g = g_idx % live_tgs_f
                    rem_g = g_idx // live_tgs_f
                rb_g = rem_g // Int32(self.gate_kp)
                kp_g = rem_g % Int32(self.gate_kp)
                if cutlass.const_expr(self.full_tail):
                    run_gate_tile_full_tail(
                        rb_g,
                        kp_g,
                        tg_g,
                        m_live_f,
                        ffn_norm_is_bf16,
                        norm_eps,
                        tid_f,
                        warp_f,
                        lane_f,
                        g_f,
                        q_f,
                        smem_base,
                        smem_tok_valid,
                        ws_base,
                        ffn_norm_base,
                        w_router_base,
                        num_experts=self.num_experts,
                        tg_size=self.tg_size,
                        max_tgs=self.max_tgs,
                        gate_kp=self.gate_kp,
                        ws_off_xc=self._ws_off_xc,
                        ws_off_rs=self._ws_off_rs,
                        ws_off_y_norm_bf16=self._ws_off_y_norm_bf16,
                        ws_off_y_fp8_b12x=self._ws_off_y_fp8_b12x,
                        ws_off_y_fp8_ptx=self._ws_off_y_fp8_ptx,
                        ws_off_y_sf_u32=self._ws_off_y_sf_u32,
                        ws_off_phase0_arrive=self._ws_off_phase0_arrive,
                        ws_off_phase0_ready=self._ws_off_phase0_ready,
                        ws_off_router_logits=self._ws_off_router_logits,
                        ws_off_router_arrive=self._ws_off_router_arrive,
                    )
                else:
                    _run_gate_tile_from_bf16(
                        rb_g,
                        kp_g,
                        tg_g,
                        m_live_f,
                        tid_f,
                        warp_f,
                        lane_f,
                        g_f,
                        q_f,
                        smem_base,
                        smem_tok_valid,
                        ws_base,
                        y_norm_in_base,
                        w_router_base,
                        num_experts=self.num_experts,
                        tg_size=self.tg_size,
                        max_tgs=self.max_tgs,
                        gate_kp=self.gate_kp,
                        ws_off_router_logits=self._ws_off_router_logits,
                        ws_off_router_arrive=self._ws_off_router_arrive,
                    )
                g_idx = g_idx + Int32(self.grid_ctas)
                if g_idx < total_gate:
                    cute.arch.sync_threads()

        # Route Top-K (1 CTA per token 0..m_tokens-1 -> writes topk_ids & topk_weights directly!)
        tok_r = bid
        while tok_r < m_tokens:
            _run_route_token_direct(
                tok_r,
                m_live_f,
                has_vision_bias,
                routed_scaling_factor,
                tid_f,
                warp_f,
                lane_f,
                smem_base,
                smem_tok_valid,
                ws_base,
                cb_base,
                vcb_base,
                im_base,
                topk_ids_base,
                topk_weights_base,
                num_experts=self.num_experts,
                top_k=self.top_k,
                max_tgs=self.max_tgs,
                score_func=self.score_func,
                ws_off_router_logits=self._ws_off_router_logits,
                ws_off_router_arrive=self._ws_off_router_arrive,
            )
            tok_r = tok_r + Int32(self.grid_ctas)
            if tok_r < m_tokens:
                cute.arch.sync_threads()

        # Step B4: Early MXFP8 Shared Expert (SH1 + SwiGLU + SH2 -> shared_out)
        if cutlass.const_expr(self.full_tail and self.max_tgs == 1):
            if tid_f == Int32(0):
                spin_wait_ge_u32(ws_base + Int64(self._ws_off_phase0_ready), Uint32(1))
            cute.arch.sync_threads()

        sh_tasks_per_tg = self.inter_half_tiles * self.sh_gu_split_k
        total_sh_gu = live_tgs_f * Int32(sh_tasks_per_tg)
        if total_sh_gu == Int32(0):
            if bid == Int32(0) and tid_f == Int32(0):
                st_release_gpu_u32(ws_base + Int64(self._ws_off_sh_gu_ready), Uint32(1))
        else:
            sh_gu_vals_base = get_ptr_as_int64(sh_gu_vals, Int64(0))
            sh_gu_sfa_base = get_ptr_as_int64(sh_gu_scale_mma, Int64(0))
            sh_active = Int32(1)
            while sh_active != Int32(0):
                sh_t = _claim_guarded_cursor(
                    tid_f,
                    ws_base + Int64(self._ws_off_sh_gu_cursor),
                    total_sh_gu,
                    smem_task0,
                    pre_sync=False,
                )
                if sh_t >= total_sh_gu:
                    sh_active = Int32(0)
                else:
                    sh_tg = (
                        Int32(0)
                        if cutlass.const_expr(self.max_tgs == 1)
                        else sh_t % live_tgs_f
                    )
                    sh_rem = (
                        sh_t
                        if cutlass.const_expr(self.max_tgs == 1)
                        else sh_t // live_tgs_f
                    )
                    half_tile = sh_rem // Int32(self.sh_gu_split_k)
                    k_split = sh_rem % Int32(self.sh_gu_split_k)
                    self._run_sh1_tile(
                        sh_tg,
                        half_tile,
                        k_split,
                        m_live_f,
                        live_tgs_f,
                        swiglu_limit,
                        tid_f,
                        warp_f,
                        lane_f,
                        g_f,
                        q_f,
                        smem_base,
                        smem_flag,
                        ws_base,
                        sh_gu_vals_base,
                        sh_gu_sfa_base,
                    )

        # SH2 -> shared_out [M, 5120] BF16 (160 tiles of ot=32 rows per token group)
        # Guarded cursor claim before sh_gu_ready wait: surplus CTAs skip both
        # the global atomic and the sh_gu_ready spin-wait.
        shared_out_base = get_ptr_as_int64(shared_out, Int64(0))
        total_sh_dn = live_tgs_f * Int32(TRELLISMX_SH2_OUT_TILES)
        max_sh_dn = self.max_tgs * TRELLISMX_SH2_OUT_TILES
        if total_sh_dn > Int32(0):
            sd_t = _claim_guarded_cursor(
                tid_f,
                ws_base + Int64(self._ws_off_sh_dn_cursor),
                total_sh_dn,
                smem_task0,
                pre_sync=True,
            )
            if sd_t < total_sh_dn:
                if tid_f == Int32(0):
                    spin_wait_ge_u32(
                        ws_base + Int64(self._ws_off_sh_gu_ready), Uint32(1)
                    )
                cute.arch.sync_threads()
                sh_dn_vals_base = get_ptr_as_int64(sh_dn_vals, Int64(0))
                sh_dn_sfa_base = get_ptr_as_int64(sh_dn_scale_mma, Int64(0))
                steer_scale_sh = Int64(0)
                steer_dir_sh = Int64(0)
                if cutlass.const_expr(self.steer_enabled):
                    steer_scale_sh = get_ptr_as_int64(steer_scale, Int64(0))
                    steer_dir_sh = get_ptr_as_int64(steer_dir, Int64(0))
                while sd_t < total_sh_dn:
                    sd_tg = (
                        Int32(0)
                        if cutlass.const_expr(self.max_tgs == 1)
                        else sd_t % live_tgs_f
                    )
                    sd_ot = (
                        sd_t
                        if cutlass.const_expr(self.max_tgs == 1)
                        else sd_t // live_tgs_f
                    )
                    self._run_sh2_tile(
                        sd_tg,
                        sd_ot,
                        m_live_f,
                        sh_dn_k_stride,
                        tid_f,
                        warp_f,
                        lane_f,
                        g_f,
                        q_f,
                        smem_base,
                        smem_tok_valid,
                        ws_base,
                        sh_dn_vals_base,
                        sh_dn_sfa_base,
                        shared_out_base,
                        total_sh_dn,
                        smem_flag,
                        steer_scale_sh,
                        steer_dir_sh,
                    )
                    if cutlass.const_expr(max_sh_dn <= self.grid_ctas):
                        sd_t = total_sh_dn
                    elif total_sh_dn <= Int32(self.grid_ctas):
                        sd_t = total_sh_dn
                    else:
                        sd_t = _claim_guarded_cursor(
                            tid_f,
                            ws_base + Int64(self._ws_off_sh_dn_cursor),
                            total_sh_dn,
                            smem_task0,
                            pre_sync=True,
                        )

        # Optional inline Point-2 shared-expert steering update: 1-wave coalesced
        # in-place BF16 transform on shared_out[0..m_live_f) after sh_steer_ready.
        if cutlass.const_expr(self.steer_enabled):
            smem_any_steered_f = smem_base + Int32(self._smem_any_steered_off)
            if total_sh_dn > Int32(0) and ld_shared_i32(smem_any_steered_f) != Int32(0):
                if tid_f == Int32(0):
                    spin_wait_ge_u32(
                        ws_base + Int64(self._ws_off_sh_steer_ready), Uint32(1)
                    )
                cute.arch.sync_threads()
                smem_tok_steered_f = smem_base + Int32(self._smem_tok_steered_off)
                steer_dir_base_f = get_ptr_as_int64(steer_dir, Int64(0))
                total_vecs_st = m_live_f * Int32(LAYER_HIDDEN // 8)
                grid_threads_st = Int32(self.grid_ctas * LAYER_THREADS)
                v_idx = bid * Int32(LAYER_THREADS) + tid_f
                while v_idx < total_vecs_st:
                    tok_v = v_idx // Int32(LAYER_HIDDEN // 8)
                    if _is_tok_valid(smem_tok_steered_f, tok_v) != Int32(0):
                        col_v = (v_idx % Int32(LAYER_HIDDEN // 8)) << Int32(3)
                        coeff_v = ld_global_cg_f32(
                            ws_base
                            + Int64(self._ws_off_steer_coeff)
                            + (tok_v.to(Int64) << Int64(2))
                        )
                        d_ptr = steer_dir_base_f + (col_v.to(Int64) << Int64(2))
                        d0, d1, d2, d3 = ld_global_nc_v4_f32(d_ptr)
                        d4, d5, d6, d7 = ld_global_nc_v4_f32(d_ptr + Int64(16))
                        sh_off = (
                            tok_v.to(Int64) * Int64(LAYER_HIDDEN) + col_v.to(Int64)
                        ) << Int64(1)
                        u0, u1, u2, u3 = ld_global_cg_v4_u32(shared_out_base + sh_off)
                        s0, s1 = unpack_bf16x2_fast(u0)
                        s2, s3 = unpack_bf16x2_fast(u1)
                        s4, s5 = unpack_bf16x2_fast(u2)
                        s6, s7 = unpack_bf16x2_fast(u3)
                        o0 = pack_bf16x2_rn(
                            bf_round_f32(s0 - coeff_v * d0),
                            bf_round_f32(s1 - coeff_v * d1),
                        )
                        o1 = pack_bf16x2_rn(
                            bf_round_f32(s2 - coeff_v * d2),
                            bf_round_f32(s3 - coeff_v * d3),
                        )
                        o2 = pack_bf16x2_rn(
                            bf_round_f32(s4 - coeff_v * d4),
                            bf_round_f32(s5 - coeff_v * d5),
                        )
                        o3 = pack_bf16x2_rn(
                            bf_round_f32(s6 - coeff_v * d6),
                            bf_round_f32(s7 - coeff_v * d7),
                        )
                        st_global_cg_v4_u32(shared_out_base + sh_off, o0, o1, o2, o3)
                    v_idx = v_idx + grid_threads_st

        # Zero padded tail rows [m_live .. m_tokens) in shared_out
        if m_live_f < m_tokens:
            pad_tok = m_live_f + bid
            while pad_tok < m_tokens:
                v_i = tid_f
                while v_i < Int32(LAYER_HIDDEN // 8):
                    st_global_v4_u32(
                        shared_out_base
                        + (
                            Int64(pad_tok) * Int64(LAYER_HIDDEN)
                            + Int64(v_i << Int32(3))
                        )
                        * Int64(2),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
                    v_i = v_i + Int32(LAYER_THREADS)
                pad_tok = pad_tok + Int32(self.grid_ctas)

        # =====================================================================
        # Final CTA Self-Reset & Pre-Epoch Advance
        # =====================================================================
        cute.arch.sync_threads()

        if tid_f == Int32(0):
            # atom.acq_rel.gpu releases all CTA output stores prior to sync_threads()
            # at GPU scope as cta_done elects the final CTA.
            prev_cta = atom_add_acq_rel_gpu_i32(
                ws_base + Int64(self._ws_off_cta_done), Int32(1)
            )
            st_shared_i32(
                smem_flag,
                Int32(1) if prev_cta == Int32(self.grid_ctas - 1) else Int32(0),
            )
        cute.arch.sync_threads()

        # Every CTA has completed and released all output stores; fire PDL BEFORE
        # the final CTA's internal workspace reset so P8 FC1's grid launch and
        # prologue overlap workspace counter/table zeroing.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if ld_shared_i32(smem_flag) == Int32(1):
            if tid_f < Int32(_PRE_CTRL_WORDS - 1):
                st_global_cg_i32(
                    ws_base + Int64(self._ws_off_pre_ctrl) + Int64(tid_f) * Int64(4),
                    Int32(0),
                )
            if cutlass.const_expr(self.full_tail):
                if tid_f < Int32(PUSH_V2_CHUNKS):
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_wob_chunk_done)
                        + Int64(tid_f) * Int64(4),
                        Int32(0),
                    )
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_xa_chunk_done)
                        + Int64(tid_f) * Int64(4),
                        Int32(0),
                    )
                if tid_f < Int32(self._woa_group_ready_words):
                    st_global_cg_i32(
                        ws_base
                        + Int64(self._ws_off_woa_group_ready)
                        + Int64(tid_f) * Int64(4),
                        Int32(0),
                    )
                if tid_f < Int32(self.max_rows):
                    st_global_cg_i32(
                        ws_base + Int64(self._ws_off_rs) + Int64(tid_f) * Int64(4),
                        Int32(0),
                    )
            if tid_f < Int32(self.max_tgs):
                st_global_cg_i32(
                    ws_base
                    + Int64(self._ws_off_router_arrive)
                    + Int64(Int32(self.max_tgs) + tid_f) * Int64(4),
                    Int32(0),
                )
            cute.arch.sync_threads()
            if tid_f == Int32(0):
                next_ep = (ld_shared_i32(smem_epoch) + Int32(1)).to(Uint32)
                if cutlass.const_expr(self.world_size > 1 and self.full_tail):
                    pp_f = get_ptr_as_int64(peer_ptrs, Int64(0))
                    fp0, fp1, fp2, fp3 = load_peer_bases(pp_f)
                    self_f = select_peer_base(
                        rank, fp0, fp1, fp2, fp3, world_size=self.world_size
                    )
                    st_release_gpu_u32(
                        self_f + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W0_OFF),
                        next_ep,
                    )
                else:
                    st_release_gpu_u32(ws_base + Int64(self._ws_off_epoch), next_ep)


# =============================================================================
# 2. TrellisMXPostFFNMegakernel (PDL Wait on P8 FC2 -> H512 + Shared + Push-v2 + J_PN)
# =============================================================================


class TrellisMXPostFFNMegakernel:
    """Persistent SM120 Post-FFN megakernel for TrellisMX P8 (M = 1..96, TP=1..4)."""

    def __init__(
        self,
        *,
        num_experts: int = 384,
        top_k: int = 6,
        hidden: int = LAYER_HIDDEN,
        max_rows: int = 96,
        ctas_per_sm: int = 2,
        sm_count: int | None = None,
        use_pdl: bool = True,
        world_size: int = 1,
        fp16_route_output: bool = False,
        has_shared_out: bool = True,
        fuse_post_mhc: bool = False,
        inbox_max_rows: int | None = None,
    ):
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if hidden != LAYER_HIDDEN:
            raise ValueError(f"hidden must be {LAYER_HIDDEN}, got {hidden}")
        if max_rows not in LAYER_SUPPORTED_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in {LAYER_SUPPORTED_MAX_ROWS}, got {max_rows}"
            )
        if ctas_per_sm not in (1, 2):
            raise ValueError(f"ctas_per_sm must be 1 or 2, got {ctas_per_sm}")
        if world_size not in TRELLISMX_SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"world_size must be in {TRELLISMX_SUPPORTED_WORLD_SIZES}, got {world_size}"
            )

        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.hidden = int(hidden)
        self.max_rows = int(max_rows)
        self.ctas_per_sm = int(ctas_per_sm)
        self.sm_count = resolve_persistent_sm_count(sm_count)
        self.grid_ctas = self.sm_count * self.ctas_per_sm
        self.use_pdl = bool(use_pdl)
        self.world_size = int(world_size)
        self.fp16_route_output = bool(fp16_route_output)
        self.has_shared_out = bool(has_shared_out)
        self.fuse_post_mhc = bool(fuse_post_mhc)
        self.inbox_max_rows = int(
            max_rows if inbox_max_rows is None else inbox_max_rows
        )
        if self.inbox_max_rows < self.max_rows:
            raise ValueError(
                f"inbox_max_rows ({self.inbox_max_rows}) must be >= max_rows ({self.max_rows})"
            )
        self.pub_slot_bytes = push_v2_slot_nbytes(self.inbox_max_rows, hidden)
        self.inbox_ctrl_off = push_v2_inbox_ctrl_offset(
            self.inbox_max_rows, world_size, hidden
        )

        # Compact 4 KiB SMEM (2 halves x 2 KiB for 2 tokens in parallel -> 0 spill, 2 CTAs/SM!)
        self._smem_h512_bytes = 4096
        self._smem_flag_off = self._smem_h512_bytes + 0
        self._smem_task0_off = self._smem_h512_bytes + 4
        self._smem_epoch_off = self._smem_h512_bytes + 8
        self._smem_mlive_off = self._smem_h512_bytes + 12
        self._smem_tok_valid_off = self._smem_h512_bytes + 32
        self.smem_total_words = (self._smem_h512_bytes + 128) // 4

    @cute.jit
    def _effective_weight(
        self,
        topk_weights_base: Int64,
        topk_ids_base: Int64,
        idx: Int64,
    ) -> Float32:
        eid = ld_global_cg_i32(topk_ids_base + (idx << Int64(2)))
        wk = ld_global_cg_f32(topk_weights_base + (idx << Int64(2)))
        if eid < Int32(0) or eid >= Int32(self.num_experts):
            wk = Float32(0.0)
        return wk

    @cute.jit
    def _reduce_h512_half(
        self,
        tok: Int32,
        h512_blk: Int32,
        tok_active: Int32,
        tok_valid: Int32,
        lw: Int32,
        lane: Int32,
        smem_half: Int32,
        routes_base: Int64,
        topk_weights_base: Int64,
        topk_ids_base: Int64,
        down_svh_base: Int64,
        shared_out_base: Int64,
    ) -> None:
        """Compute one (tok, h512_blk=512 cols) P8CoupledTopKSum + shared_out -> BF16 in smem_half."""
        out_block_col = h512_blk * Int32(512)
        col = out_block_col + lw * Int32(128) + (lane << Int32(2))

        h0 = Float32(0.0)
        h1 = Float32(0.0)
        h2 = Float32(0.0)
        h3 = Float32(0.0)

        if tok_active != Int32(0) and tok_valid != Int32(0):
            row0 = Int64(tok) * Int64(self.top_k)
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            zero = Float32(0.0)

            if cutlass.const_expr(self.fp16_route_output):
                svh0, svh1, svh2, svh3 = _p8_ld_global_nc_f16x4_to_f32x4(
                    down_svh_base + Int64(col) * Int64(2)
                )
                r_stride_bytes = Int64(LAYER_HIDDEN * 2)
                r_ptr0 = routes_base + row0 * r_stride_bytes + Int64(col) * Int64(2)
                for k in cutlass.range_constexpr(self.top_k):
                    wk = self._effective_weight(
                        topk_weights_base, topk_ids_base, row0 + Int64(k)
                    )
                    if wk != zero:
                        p0, p1 = _p8_ld_global_cs_v2_u32(
                            r_ptr0 + Int64(k) * r_stride_bytes
                        )
                        x0, x1, x2, x3 = _p8_unpack_f16x4_to_f32x4(p0, p1)
                        a0 = a0 + wk * x0
                        a1 = a1 + wk * x1
                        a2 = a2 + wk * x2
                        a3 = a3 + wk * x3
                a0, a1, a2, a3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                a0 = _p8_mul_rn_f32(a0, svh0)
                a1 = _p8_mul_rn_f32(a1, svh1)
                a2 = _p8_mul_rn_f32(a2, svh2)
                a3 = _p8_mul_rn_f32(a3, svh3)
            else:
                r_stride_bytes = Int64(LAYER_HIDDEN * 4)
                r_ptr0 = routes_base + row0 * r_stride_bytes + Int64(col) * Int64(4)
                for k in cutlass.range_constexpr(self.top_k):
                    wk = self._effective_weight(
                        topk_weights_base, topk_ids_base, row0 + Int64(k)
                    )
                    if wk != zero:
                        r0, r1, r2, r3 = _p8_ld_global_cs_v4_f32(
                            r_ptr0 + Int64(k) * r_stride_bytes
                        )
                        a0 = a0 + wk * r0
                        a1 = a1 + wk * r1
                        a2 = a2 + wk * r2
                        a3 = a3 + wk * r3

            h0, h1, h2, h3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)

        local = lw * Int32(128) + (lane << Int32(2))
        st_shared_v4_f32(smem_half + (local << Int32(2)), h0, h1, h2, h3)
        cute.arch.sync_threads()

        u01 = Uint32(0)
        u23 = Uint32(0)
        if tok_active != Int32(0) and tok_valid != Int32(0):
            c4_bytes = lane << Int32(4)
            x0_0, x0_1, x0_2, x0_3 = _p8_ld_shared_v4_f32(smem_half + c4_bytes)
            x1_0, x1_1, x1_2, x1_3 = _p8_ld_shared_v4_f32(
                smem_half + Int32(512) + c4_bytes
            )
            x2_0, x2_1, x2_2, x2_3 = _p8_ld_shared_v4_f32(
                smem_half + Int32(1024) + c4_bytes
            )
            x3_0, x3_1, x3_2, x3_3 = _p8_ld_shared_v4_f32(
                smem_half + Int32(1536) + c4_bytes
            )
            half = Float32(0.5)
            y0 = half * (x0_0 + x1_0 + x2_0 + x3_0)
            y1 = half * (x0_1 + x1_1 + x2_1 + x3_1)
            y2 = half * (x0_2 + x1_2 + x2_2 + x3_2)
            y3 = half * (x0_3 + x1_3 + x2_3 + x3_3)
            if lw == Int32(1):
                y0 = half * (x0_0 - x1_0 + x2_0 - x3_0)
                y1 = half * (x0_1 - x1_1 + x2_1 - x3_1)
                y2 = half * (x0_2 - x1_2 + x2_2 - x3_2)
                y3 = half * (x0_3 - x1_3 + x2_3 - x3_3)
            elif lw == Int32(2):
                y0 = half * (x0_0 + x1_0 - x2_0 - x3_0)
                y1 = half * (x0_1 + x1_1 - x2_1 - x3_1)
                y2 = half * (x0_2 + x1_2 - x2_2 - x3_2)
                y3 = half * (x0_3 + x1_3 - x2_3 - x3_3)
            elif lw == Int32(3):
                y0 = half * (x0_0 - x1_0 - x2_0 + x3_0)
                y1 = half * (x0_1 - x1_1 - x2_1 + x3_1)
                y2 = half * (x0_2 - x1_2 - x2_2 + x3_2)
                y3 = half * (x0_3 - x1_3 - x2_3 + x3_3)

            if cutlass.const_expr(self.has_shared_out):
                sh_ptr = shared_out_base + (
                    Int64(tok) * Int64(LAYER_HIDDEN) + Int64(col)
                ) * Int64(2)
                s0, s1, s2, s3 = _p8_ld_global_bf16x4_to_f32x4(sh_ptr)
                y0 = y0 + s0
                y1 = y1 + s1
                y2 = y2 + s2
                y3 = y3 + s3
            u01 = pack_f32x2_to_bfloat2(y0, y1)
            u23 = pack_f32x2_to_bfloat2(y2, y3)

        cute.arch.sync_threads()
        _st_shared_v2_u32(smem_half + (local << Int32(1)), u01, u23)
        cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self,
        routes: cute.Pointer,
        topk_weights: cute.Pointer,
        topk_ids: cute.Pointer,
        down_svh: cute.Pointer,
        shared_out: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        positions: cute.Pointer,
        post_ws: cute.Pointer,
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
        # Scalars
        m_tokens: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        pm_norm_eps: Float32,
        pm_min_amax: Float32,
        ws_off_local_ffn: Int32,
        ws_off_h512_done: Int32,
        ws_off_h512_ready: Int32,
        ws_off_ysq: Int32,
        ws_off_post_ctrl: Int32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((1,))
        self.kernel(
            cute.make_tensor(routes, flat),
            cute.make_tensor(topk_weights, flat),
            cute.make_tensor(topk_ids, flat),
            cute.make_tensor(down_svh, flat),
            cute.make_tensor(shared_out, flat),
            cute.make_tensor(num_valid_tokens, flat),
            cute.make_tensor(positions, flat),
            cute.make_tensor(post_ws, flat),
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
            m_tokens,
            has_valid_tokens,
            positions_mode,
            rank,
            pm_norm_is_bf16,
            pm_emit_mxfp8,
            pm_mma_tile_m_stride,
            pm_norm_eps,
            pm_min_amax,
            ws_off_local_ffn,
            ws_off_h512_done,
            ws_off_h512_ready,
            ws_off_ysq,
            ws_off_post_ctrl,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=[LAYER_THREADS, 1, 1],
            min_blocks_per_mp=self.ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        routes: cute.Tensor,
        topk_weights: cute.Tensor,
        topk_ids: cute.Tensor,
        down_svh: cute.Tensor,
        shared_out: cute.Tensor,
        num_valid_tokens: cute.Tensor,
        positions: cute.Tensor,
        post_ws: cute.Tensor,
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
        m_tokens: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        pm_norm_eps: Float32,
        pm_min_amax: Float32,
        ws_off_local_ffn: Int32,
        ws_off_h512_done: Int32,
        ws_off_h512_ready: Int32,
        ws_off_ysq: Int32,
        ws_off_post_ctrl: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        bid = Int32(bidx)
        warp = cute.arch.make_warp_uniform(tid >> Int32(5))
        lane = tid & Int32(31)
        half = warp >> Int32(2)  # 0 or 1
        lw = warp & Int32(3)  # 0..3 (maps 1-to-1 to 4 Push-v2 128-col chunks!)

        ws_base = get_ptr_as_int64(post_ws, Int64(0))
        local_ffn_base = ws_base + ws_off_local_ffn.to(Int64)
        h512_done_base = ws_base + ws_off_h512_done.to(Int64)
        h512_ready_base = ws_base + ws_off_h512_ready.to(Int64)
        ysq_base = ws_base + ws_off_ysq.to(Int64)
        ctrl_base = ws_base + ws_off_post_ctrl.to(Int64)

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
        smem_half = smem_base + (half << Int32(11))  # 2 KiB per 4-warp half
        smem_flag = smem_base + Int32(self._smem_flag_off)
        smem_task0 = smem_base + Int32(self._smem_task0_off)
        smem_epoch = smem_base + Int32(self._smem_epoch_off)
        smem_mlive = smem_base + Int32(self._smem_mlive_off)
        smem_tok_valid = smem_base + Int32(self._smem_tok_valid_off)

        # Hoist only immutable peer_ptrs setup ahead of griddepcontrol_wait();
        # post_epoch_addr is intentionally valid only on tid == 0 (the sole
        # consumer in _build_valid_token_mask). Mutable reads (epoch,
        # num_valid_tokens, positions) remain after PDL wait.
        post_epoch_addr = ctrl_base + Int64(_POST_CTRL_EPOCH * 4)
        if cutlass.const_expr(self.world_size > 1):
            if tid == Int32(0):
                pp_ep_base = get_ptr_as_int64(peer_ptrs, Int64(0))
                ep_p0, ep_p1, ep_p2, ep_p3 = load_peer_bases(pp_ep_base)
                post_epoch_addr = select_peer_base(
                    rank, ep_p0, ep_p1, ep_p2, ep_p3, world_size=self.world_size
                ) + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W1_OFF)

        # Wait on P8 FC2 completion via SM120 PDL!
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        _build_valid_token_mask(
            tid,
            m_tokens,
            has_valid_tokens,
            positions_mode,
            post_epoch_addr,
            num_valid_tokens,
            positions,
            smem_epoch,
            smem_mlive,
            smem_tok_valid,
        )

        m_live = ld_shared_i32(smem_mlive)
        routes_base = get_ptr_as_int64(routes, Int64(0))
        topk_weights_base = get_ptr_as_int64(topk_weights, Int64(0))
        topk_ids_base = get_ptr_as_int64(topk_ids, Int64(0))
        down_svh_base = get_ptr_as_int64(down_svh, Int64(0))
        shared_out_base = get_ptr_as_int64(shared_out, Int64(0))
        out_base = get_ptr_as_int64(combined_out, Int64(0))

        pm_resid1_base = Int64(0)
        pm_ffn_post_base = Int64(0)
        pm_ffn_comb_base = Int64(0)
        pm_ffn_pre_base = Int64(0)
        pm_next_resid_base = Int64(0)
        pm_next_norm_out_base = Int64(0)
        if cutlass.const_expr(self.fuse_post_mhc):
            pm_resid1_base = get_ptr_as_int64(pm_resid1, Int64(0))
            pm_ffn_post_base = get_ptr_as_int64(pm_ffn_post, Int64(0))
            pm_ffn_comb_base = get_ptr_as_int64(pm_ffn_comb, Int64(0))
            pm_ffn_pre_base = get_ptr_as_int64(pm_ffn_pre, Int64(0))
            pm_next_resid_base = get_ptr_as_int64(pm_next_resid, Int64(0))
            pm_next_norm_out_base = get_ptr_as_int64(pm_next_norm_out, Int64(0))

        # =====================================================================
        # PHASE 1: Fused P8CoupledTopKSum (H128 -> svh -> H512) + shared_out
        #   - world_size == 1: single-pass write combined_out + fused Post-mHC!
        #   - world_size > 1 : write local_ffn + IMMEDIATE Push-v2 Stage-0 P2P!
        # =====================================================================
        if cutlass.const_expr(self.world_size == 1):
            num_pairs = (m_tokens + Int32(1)) >> Int32(1)
            total_tasks = num_pairs * Int32(TRELLISMX_H512_BLOCKS)
            t_idx = bid
            while t_idx < total_tasks:
                h512_blk = t_idx // num_pairs
                pair_idx = t_idx - h512_blk * num_pairs
                tok = (pair_idx << Int32(1)) + half
                tok_active = Int32(1) if tok < m_tokens else Int32(0)
                tok_valid = (
                    _is_tok_valid(smem_tok_valid, tok)
                    if (tok_active != Int32(0) and tok < m_live)
                    else Int32(0)
                )
                self._reduce_h512_half(
                    tok,
                    h512_blk,
                    tok_active,
                    tok_valid,
                    lw,
                    lane,
                    smem_half,
                    routes_base,
                    topk_weights_base,
                    topk_ids_base,
                    down_svh_base,
                    shared_out_base,
                )
                chunk_k = (h512_blk << Int32(2)) + lw
                vec_active = (
                    Int32(1)
                    if (tok_active != Int32(0) and lane < Int32(PUSH_V2_CHUNK_VECS))
                    else Int32(0)
                )
                sq_y = Float32(0.0)
                if vec_active != Int32(0):
                    col0 = (chunk_k << Int32(7)) + (lane << Int32(3))
                    p0, p1, p2, p3 = ld_shared_v4_u32(
                        smem_half + ((lw << Int32(8)) + (lane << Int32(4)))
                    )
                    out_off = (
                        tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                    ) << Int64(1)
                    st_global_v4_u32(out_base + out_off, p0, p1, p2, p3)
                    if cutlass.const_expr(self.fuse_post_mhc):
                        sq_y = apply_post_mhc_v4(
                            tok,
                            col0,
                            p0,
                            p1,
                            p2,
                            p3,
                            pm_resid1_base,
                            pm_ffn_post_base,
                            pm_ffn_comb_base,
                            pm_ffn_pre_base,
                            pm_next_resid_base,
                            pm_next_norm_out_base,
                        )
                if cutlass.const_expr(self.fuse_post_mhc):
                    reduce_and_store_chunk_ysq(
                        tok, chunk_k, lane & Int32(15), vec_active, sq_y, ysq_base
                    )
                cute.arch.sync_threads()
                if cutlass.const_expr(self.fuse_post_mhc):
                    if tid == Int32(0):
                        atom_add_acq_rel_gpu_i32(
                            ctrl_base + Int64(_POST_CTRL_XF_ALL_DONE * 4), Int32(1)
                        )
                t_idx = t_idx + Int32(self.grid_ctas)
            expected_xf_done = total_tasks
        else:
            # Multi-GPU Push-v2 Stage-0: push every live (tok, chunk_k) BEFORE any peer poll!
            peer_ptrs_base = get_ptr_as_int64(peer_ptrs, Int64(0))
            pb0, pb1, pb2, pb3 = load_peer_bases(peer_ptrs_base)
            epoch_bit = ld_shared_i32(smem_epoch) & Int32(1)
            tx_slot_bytes = push_v2_stage0_base_bytes(
                1,
                epoch_bit,
                rank,
                world_size=self.world_size,
                slot_bytes=self.pub_slot_bytes,
            )
            num_pairs = (m_live + Int32(1)) >> Int32(1)
            if num_pairs == Int32(0):
                if bid == Int32(0) and tid < Int32(TRELLISMX_H512_BLOCKS):
                    st_release_gpu_u32(
                        h512_ready_base + Int64(tid) * Int64(4), Uint32(1)
                    )
            else:
                total_tasks = num_pairs * Int32(TRELLISMX_H512_BLOCKS)
                t_idx = bid
                while t_idx < total_tasks:
                    h512_blk = t_idx // num_pairs
                    pair_idx = t_idx - h512_blk * num_pairs
                    tok = (pair_idx << Int32(1)) + half
                    tok_active = Int32(1) if tok < m_live else Int32(0)
                    tok_valid = (
                        _is_tok_valid(smem_tok_valid, tok)
                        if tok_active != Int32(0)
                        else Int32(0)
                    )
                    self._reduce_h512_half(
                        tok,
                        h512_blk,
                        tok_active,
                        tok_valid,
                        lw,
                        lane,
                        smem_half,
                        routes_base,
                        topk_weights_base,
                        topk_ids_base,
                        down_svh_base,
                        shared_out_base,
                    )
                    if tok_active != Int32(0) and lane < Int32(PUSH_V2_CHUNK_VECS):
                        chunk_k = (h512_blk << Int32(2)) + lw
                        col0 = (chunk_k << Int32(7)) + (lane << Int32(3))
                        p0, p1, p2, p3 = ld_shared_v4_u32(
                            smem_half + ((lw << Int32(8)) + (lane << Int32(4)))
                        )
                        loc_off = (
                            tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                        ) << Int64(1)
                        st_global_cg_v4_u32(local_ffn_base + loc_off, p0, p1, p2, p3)
                        nz0, nz1, nz2, nz3 = pack8_nonzero(p0, p1, p2, p3)
                        poff = pub_chunk_byte_off(
                            tok, lane, chunk_k, self.inbox_max_rows
                        )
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
                            world_size=self.world_size,
                        )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        prev_b = atom_add_acq_rel_gpu_i32(
                            h512_done_base + Int64(h512_blk) * Int64(4), Int32(1)
                        )
                        if prev_b == num_pairs - Int32(1):
                            st_release_gpu_u32(
                                h512_ready_base + Int64(h512_blk) * Int64(4), Uint32(1)
                            )
                    t_idx = t_idx + Int32(self.grid_ctas)

            # =================================================================
            # PHASE 2: Chunk-Major Push-v2 Poll + Canonical Reduce + Post-mHC
            # =================================================================
            self_base = select_peer_base(
                rank, pb0, pb1, pb2, pb3, world_size=self.world_size
            )
            epoch_base_bytes = push_v2_stage0_base_bytes(
                1,
                epoch_bit,
                Int32(0),
                world_size=self.world_size,
                slot_bytes=self.pub_slot_bytes,
            )
            nv_live = m_live * Int32(PUSH_V2_CHUNK_VECS)
            nv_total = m_tokens * Int32(PUSH_V2_CHUNK_VECS)
            vec = tid & Int32(15)

            xf_active = Int32(1)
            while xf_active != Int32(0):
                chunk_k = _claim_guarded_cursor(
                    tid,
                    ctrl_base + Int64(_POST_CTRL_XF_CURSOR * 4),
                    Int32(PUSH_V2_CHUNKS),
                    smem_task0,
                    pre_sync=False,
                )
                if chunk_k >= Int32(PUSH_V2_CHUNKS):
                    xf_active = Int32(0)
                else:
                    if tid == Int32(0):
                        spin_wait_ge_u32(
                            h512_ready_base + Int64(chunk_k >> Int32(2)) * Int64(4),
                            Uint32(1),
                        )
                    cute.arch.sync_threads()
                    col0 = (chunk_k << Int32(7)) + (vec << Int32(3))
                    base = Int32(0)
                    while base < nv_total:
                        i = base + tid
                        active = Int32(1) if i < nv_total else Int32(0)
                        tok = i >> Int32(4)
                        sq_y = Float32(0.0)
                        if active != Int32(0):
                            out_off = (
                                tok.to(Int64) * Int64(LAYER_HIDDEN) + col0.to(Int64)
                            ) << Int64(1)
                            s0 = Uint32(0)
                            s1 = Uint32(0)
                            s2 = Uint32(0)
                            s3 = Uint32(0)
                            if i < nv_live:
                                vs0, vs1, vs2, vs3 = ld_global_cg_v4_u32(
                                    local_ffn_base + out_off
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
                        base = base + Int32(LAYER_THREADS)
                    cute.arch.sync_threads()
                    if cutlass.const_expr(self.fuse_post_mhc):
                        if tid == Int32(0):
                            atom_add_acq_rel_gpu_i32(
                                ctrl_base + Int64(_POST_CTRL_XF_ALL_DONE * 4), Int32(1)
                            )
                    if cutlass.const_expr(PUSH_V2_CHUNKS <= self.grid_ctas):
                        xf_active = Int32(0)
            expected_xf_done = Int32(PUSH_V2_CHUNKS)

        # =====================================================================
        # PHASE 3: Fused Next-Layer Pre-Attn RMSNorm + MXFP8 Quant (J_PN)
        # Dynamic pn_cursor work-stealing with 16-row tiling and relaxed read
        # guard: surplus CTAs skip both the global atomic and xf_all_done wait.
        # =====================================================================
        if cutlass.const_expr(self.fuse_post_mhc):
            pn_tiles = (
                Int32(1)
                if cutlass.const_expr(self.max_rows <= 16)
                else ((m_tokens + Int32(15)) >> Int32(4))
            )
            total_pn = Int32(PUSH_V2_CHUNKS) * pn_tiles
            max_pn = PUSH_V2_CHUNKS * ((self.max_rows + 15) // 16)
            tid_pn = read_tid_x_barrier()
            pn_idx = _claim_guarded_cursor(
                tid_pn,
                ctrl_base + Int64(_POST_CTRL_PN_CURSOR * 4),
                total_pn,
                smem_task0,
                pre_sync=True,
            )
            if pn_idx < total_pn:
                if tid_pn == Int32(0):
                    spin_wait_ge_u32(
                        ctrl_base + Int64(_POST_CTRL_XF_ALL_DONE * 4),
                        expected_xf_done.to(Uint32),
                    )
                cute.arch.sync_threads()
                pm_next_norm_base = get_ptr_as_int64(pm_next_norm, Int64(0))
                pm_next_a_vals_base = get_ptr_as_int64(pm_next_a_vals, Int64(0))
                pm_next_a_smma_base = get_ptr_as_int64(pm_next_a_smma, Int64(0))
                while pn_idx < total_pn:
                    pn_k = pn_idx % Int32(PUSH_V2_CHUNKS)
                    pn_t = pn_idx // Int32(PUSH_V2_CHUNKS)
                    pn_t0 = pn_t << Int32(4)
                    pn_t1 = cutlass.min(m_tokens, pn_t0 + Int32(16))
                    run_post_norm_chunk(
                        pn_k,
                        pn_t0,
                        pn_t1,
                        tid_pn,
                        LAYER_THREADS,
                        ysq_base,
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
                    if cutlass.const_expr(max_pn <= self.grid_ctas):
                        pn_idx = total_pn
                    elif total_pn <= Int32(self.grid_ctas):
                        pn_idx = total_pn
                    else:
                        pn_idx = _claim_guarded_cursor(
                            tid_pn,
                            ctrl_base + Int64(_POST_CTRL_PN_CURSOR * 4),
                            total_pn,
                            smem_task0,
                            pre_sync=True,
                        )

        # =====================================================================
        # Final CTA Self-Reset & Post-Epoch Advance + Early PDL Launch Dependents
        # =====================================================================
        cute.arch.sync_threads()

        if tid == Int32(0):
            # atom.acq_rel.gpu releases all CTA output stores prior to sync_threads()
            # at GPU scope as cta_done elects the final CTA.
            prev_cta = atom_add_acq_rel_gpu_i32(
                ctrl_base + Int64(_POST_CTRL_CTA_DONE * 4), Int32(1)
            )
            st_shared_i32(
                smem_flag,
                Int32(1) if prev_cta == Int32(self.grid_ctas - 1) else Int32(0),
            )
        cute.arch.sync_threads()

        # Every CTA has completed and released all output stores; fire PDL BEFORE
        # the final CTA's internal workspace reset so the dependent grid's
        # prologue overlaps workspace counter/table zeroing.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if ld_shared_i32(smem_flag) == Int32(1):
            if tid < Int32(_POST_CTRL_WORDS - 1):
                st_global_cg_i32(ctrl_base + Int64(tid) * Int64(4), Int32(0))
            if tid < Int32(TRELLISMX_H512_BLOCKS):
                st_global_cg_i32(h512_done_base + Int64(tid) * Int64(4), Int32(0))
                st_global_cg_i32(h512_ready_base + Int64(tid) * Int64(4), Int32(0))
            cute.arch.sync_threads()
            if tid == Int32(0):
                next_ep = (ld_shared_i32(smem_epoch) + Int32(1)).to(Uint32)
                if cutlass.const_expr(self.world_size > 1):
                    pp_f = get_ptr_as_int64(peer_ptrs, Int64(0))
                    fp0, fp1, fp2, fp3 = load_peer_bases(pp_f)
                    self_f = select_peer_base(
                        rank, fp0, fp1, fp2, fp3, world_size=self.world_size
                    )
                    st_release_gpu_u32(
                        self_f + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W1_OFF),
                        next_ep,
                    )
                else:
                    st_release_gpu_u32(ctrl_base + Int64(_POST_CTRL_EPOCH * 4), next_ep)


# =============================================================================
# Compiled Program Caches & Strongly-Typed Launchers
# =============================================================================


def _tensor_ptr(t: torch.Tensor, align: int = 16) -> cute.Pointer:
    return make_ptr(
        cutlass.Uint8, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
    )


@program_cache
def _compile_trellismx_pre_ffn_cached(
    device_index: int,
    mode: str,
    num_experts: int,
    top_k: int,
    hidden: int,
    intermediate: int,
    oa: int,
    max_rows: int,
    ctas_per_sm: int,
    sm_count: int,
    use_pdl: bool,
    score_func: str,
    world_size: int,
    p8_input_mode: str,
    two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
    inbox_max_rows: int | None = None,
    steer_enabled: bool = False,
):
    resolved_inbox_rows = max_rows if inbox_max_rows is None else int(inbox_max_rows)
    kernel = TrellisMXPreFFNMegakernel(
        mode=mode,
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        intermediate=intermediate,
        oa=oa,
        max_rows=max_rows,
        ctas_per_sm=ctas_per_sm,
        sm_count=sm_count,
        use_pdl=use_pdl,
        score_func=score_func,
        world_size=world_size,
        p8_input_mode=p8_input_mode,
        two_shot_w0_min=two_shot_w0_min,
        inbox_max_rows=resolved_inbox_rows,
        steer_enabled=steer_enabled,
    )
    key = (
        str(mode),
        int(num_experts),
        int(top_k),
        int(hidden),
        int(intermediate),
        int(oa),
        int(max_rows),
        int(ctas_per_sm),
        int(sm_count),
        bool(use_pdl),
        str(score_func),
        int(world_size),
        str(p8_input_mode),
        int(two_shot_w0_min),
        int(resolved_inbox_rows),
        bool(steer_enabled),
    )

    def dummy(align: int = 16):
        return make_ptr(cutlass.Uint8, 128, cute.AddressSpace.gmem, assumed_align=align)

    ptrs = [dummy(16) for _ in range(42)]
    ptrs[23] = dummy(1)  # image_mask
    ptrs[24] = dummy(4)  # num_valid_tokens
    ptrs[25] = dummy(8)  # positions
    ptrs[33] = dummy(4)  # topk_ids_out
    ptrs[34] = dummy(4)  # topk_weights_out
    ptrs[37] = dummy(8)  # peer_ptrs
    ptrs[38] = dummy(4)  # steer_scale
    ptrs[39] = dummy(4)  # steer_alpha
    ptrs[40] = dummy(16)  # steer_dir
    ptrs[41] = dummy(4)  # steer_gain_delta

    with torch.cuda.device(device_index):
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=(device_index, *key)
        )
        compiled = b12x_compile(
            kernel,
            *ptrs,
            Int32(1),  # m_tokens
            Int32(oa * 4),  # o_stride
            Int32(1),  # ffn_norm_is_bf16
            Int32(0),  # has_vision_bias
            Int32(0),  # has_valid_tokens
            Int32(0),  # positions_mode
            Int32(intermediate),  # sh_dn_k_stride
            Int32(0),  # rank
            Int32(0),  # emit_y_norm
            Int32(192),  # p8_rp2_stride
            Float32(1e-6),  # norm_eps
            Float32(1e-6),  # hc_eps
            Float32(1.0),  # routed_scaling_factor
            Float32(10.0),  # swiglu_limit
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.trellismx.pre_ffn_megakernel", 7, key
            ),
        )
        if world_size > 1:
            materialize_default_executor(compiled)
    return attach_compiled_meta(
        compiled,
        "trellismx_pre_ffn",
        {
            "device_index": int(device_index),
            "mode": str(mode),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "hidden": int(hidden),
            "intermediate": int(intermediate),
            "oa": int(oa),
            "max_rows": int(max_rows),
            "ctas_per_sm": int(ctas_per_sm),
            "sm_count": int(sm_count),
            "use_pdl": bool(use_pdl),
            "score_func": str(score_func),
            "world_size": int(world_size),
            "p8_input_mode": str(p8_input_mode),
            "two_shot_w0_min": int(two_shot_w0_min),
            "inbox_max_rows": int(resolved_inbox_rows),
            "steer_enabled": bool(steer_enabled),
        },
    )


def compile_trellismx_pre_ffn(
    *,
    mode: str = "full_tail",
    num_experts: int = 384,
    top_k: int = 6,
    hidden: int = LAYER_HIDDEN,
    intermediate: int = 1152,
    oa: int | None = None,
    max_rows: int = 96,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    score_func: str = "sqrtsoftplus",
    world_size: int = 1,
    p8_input_mode: str = "1plane",
    two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
    inbox_max_rows: int | None = None,
    steer_enabled: bool = False,
    device: torch.device | int | None = None,
):
    """Precompile and cache a specialized ``TrellisMXPreFFNMegakernel``."""
    device_index = resolve_cuda_device_index(device)
    resolved_sms = (
        get_active_sm_count(torch.device(f"cuda:{device_index}"))
        if sm_count is None
        else resolve_persistent_sm_count(sm_count)
    )
    oa_dim = (
        default_trellismx_oa_for_intermediate(intermediate) if oa is None else int(oa)
    )
    resolved_inbox_rows = int(max_rows if inbox_max_rows is None else inbox_max_rows)
    return _compile_trellismx_pre_ffn_cached(
        device_index,
        str(mode),
        int(num_experts),
        int(top_k),
        int(hidden),
        int(intermediate),
        oa_dim,
        int(max_rows),
        int(ctas_per_sm),
        resolved_sms,
        bool(use_pdl),
        str(score_func),
        int(world_size),
        str(p8_input_mode),
        int(two_shot_w0_min),
        resolved_inbox_rows,
        bool(steer_enabled),
    )


def launch_trellismx_pre_ffn(
    *,
    # Attention-tail inputs/outputs (required when mode='full_tail')
    o_attn: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    wo_a_vals: torch.Tensor | None = None,
    wo_a_scale_mma: torch.Tensor | None = None,
    wo_b_vals: torch.Tensor | None = None,
    wo_b_scale_mma: torch.Tensor | None = None,
    resid0: torch.Tensor | None = None,
    attn_post: torch.Tensor | None = None,
    attn_comb: torch.Tensor | None = None,
    attn_pre: torch.Tensor | None = None,
    fn: torch.Tensor | None = None,
    hc_scale: torch.Tensor | None = None,
    hc_base: torch.Tensor | None = None,
    ffn_norm: torch.Tensor | None = None,
    resid1: torch.Tensor | None = None,
    ffn_pre: torch.Tensor | None = None,
    ffn_post: torch.Tensor | None = None,
    ffn_comb: torch.Tensor | None = None,
    # FFN-only input / optional BF16 y_norm output
    y_norm: torch.Tensor | None = None,
    y_norm_out: torch.Tensor | None = None,
    # Router + Shared Expert + P8 boundary tensors
    w_router: torch.Tensor,
    correction_bias: torch.Tensor,
    sh_gu_vals: torch.Tensor,
    sh_gu_scale_mma: torch.Tensor,
    sh_dn_vals: torch.Tensor,
    sh_dn_scale_mma: torch.Tensor,
    gate_up_suh: torch.Tensor,
    p8_packed_a: torch.Tensor,
    p8_scale_flat: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    shared_out: torch.Tensor,
    ws: torch.Tensor,
    # Optional routing/padding controls
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    # Geometry & config
    mode: str = "full_tail",
    num_experts: int | None = None,
    top_k: int | None = None,
    intermediate: int | None = None,
    oa: int | None = None,
    max_rows: int | None = None,
    o_stride: int | None = None,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    score_func: str = "sqrtsoftplus",
    p8_input_mode: str = "1plane",
    p8_rp2_stride: int = 192,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: float = 10.0,
    norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    allreduce_peer_ptrs: Sequence[int] | torch.Tensor | None = None,
    rank: int = 0,
    world_size: int = 1,
    two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
    inbox_max_rows: int | None = None,
    # Optional inline per-token rank-1 steering (Point 1: y_attn [full_tail], Point 2: shared_out)
    steer_scale: torch.Tensor | None = None,
    steer_alpha: torch.Tensor | None = None,
    steer_dir: torch.Tensor | None = None,
    steer_gain_delta: torch.Tensor | None = None,
    steer_enabled: bool | None = None,
    compiled: Any | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch ``TrellisMXPreFFNMegakernel`` and return ``(topk_ids_out, topk_weights_out, shared_out)``."""
    if mode not in TRELLISMX_SUPPORTED_MODES:
        raise ValueError(f"mode must be in {TRELLISMX_SUPPORTED_MODES}, got {mode!r}")
    full_tail = mode == "full_tail"
    if shared_out.ndim != 2 or shared_out.shape[1] != LAYER_HIDDEN:
        raise ValueError(
            f"shared_out must have shape (M, {LAYER_HIDDEN}), got {tuple(shared_out.shape)}"
        )
    if shared_out.dtype != torch.bfloat16 or not shared_out.is_contiguous():
        raise ValueError(
            f"shared_out must be contiguous bfloat16, got dtype={shared_out.dtype} "
            f"contiguous={shared_out.is_contiguous()}"
        )
    m_tokens = int(shared_out.shape[0])
    if not (1 <= m_tokens <= LAYER_MAX_ROWS):
        raise ValueError(f"m_tokens must be in 1..{LAYER_MAX_ROWS}, got {m_tokens}")

    if num_experts is None:
        num_experts = int(w_router.shape[0])
    if top_k is None:
        top_k = int(topk_ids_out.shape[1])
    if intermediate is None:
        intermediate = int(sh_gu_vals.shape[0]) // 2
    if intermediate not in TRELLISMX_SUPPORTED_INTERS:
        raise ValueError(
            f"intermediate must be in {TRELLISMX_SUPPORTED_INTERS}, got {intermediate}"
        )
    oa_dim = (
        default_trellismx_oa_for_intermediate(intermediate) if oa is None else int(oa)
    )
    if oa_dim not in TRELLISMX_SUPPORTED_OA:
        raise ValueError(f"oa must be in {TRELLISMX_SUPPORTED_OA}, got {oa_dim}")
    resolved_max_rows = (
        resolve_layer_max_rows(m_tokens) if max_rows is None else int(max_rows)
    )
    if m_tokens > resolved_max_rows:
        raise ValueError(f"m_tokens={m_tokens} exceeds max_rows={resolved_max_rows}")
    need_ws = trellismx_persistent_layer_workspace_nbytes(
        intermediate=intermediate,
        max_rows=resolved_max_rows,
        oa=oa_dim,
        full_tail=full_tail,
    )
    if ws.numel() * ws.element_size() < need_ws:
        raise ValueError(
            f"workspace too small: got {ws.numel() * ws.element_size()} B, need {need_ws} B"
        )

    dummy = ws
    if full_tail:
        required = {
            "o_attn": o_attn,
            "cos_sin": cos_sin,
            "wo_a_vals": wo_a_vals,
            "wo_a_scale_mma": wo_a_scale_mma,
            "wo_b_vals": wo_b_vals,
            "wo_b_scale_mma": wo_b_scale_mma,
            "resid0": resid0,
            "attn_post": attn_post,
            "attn_comb": attn_comb,
            "attn_pre": attn_pre,
            "fn": fn,
            "hc_scale": hc_scale,
            "hc_base": hc_base,
            "ffn_norm": ffn_norm,
            "resid1": resid1,
            "ffn_pre": ffn_pre,
            "ffn_post": ffn_post,
            "ffn_comb": ffn_comb,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise ValueError(f"mode='full_tail' requires tensors: {missing}")
        assert o_attn is not None and cos_sin is not None and ffn_norm is not None
        o_stride_val = validate_full_tail_attn_inputs(
            o_attn, cos_sin, m_tokens, oa_dim, o_stride
        )
        if ffn_norm.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"ffn_norm must be bfloat16 or float32, got {ffn_norm.dtype}"
            )
        ffn_norm_is_bf16 = 1 if ffn_norm.dtype == torch.bfloat16 else 0
        y_norm_in_t = dummy
    else:
        if y_norm is None:
            raise ValueError("mode='ffn_only' requires y_norm tensor")
        if (
            y_norm.dtype != torch.bfloat16
            or tuple(y_norm.shape) != (m_tokens, LAYER_HIDDEN)
            or not y_norm.is_contiguous()
        ):
            raise ValueError(
                f"y_norm must be contiguous bfloat16 ({m_tokens}, {LAYER_HIDDEN}), "
                f"got shape={tuple(y_norm.shape)} dtype={y_norm.dtype} "
                f"contiguous={y_norm.is_contiguous()}"
            )
        o_attn = dummy
        cos_sin = dummy
        wo_a_vals = dummy
        wo_a_scale_mma = dummy
        wo_b_vals = dummy
        wo_b_scale_mma = dummy
        resid0 = dummy
        attn_post = dummy
        attn_comb = dummy
        attn_pre = dummy
        fn = dummy
        hc_scale = dummy
        hc_base = dummy
        ffn_norm = dummy
        resid1 = dummy
        ffn_pre = dummy
        ffn_post = dummy
        ffn_comb = dummy
        o_stride_val = 0
        ffn_norm_is_bf16 = 0
        y_norm_in_t = y_norm

    emit_y_norm_flag = 1 if (y_norm_out is not None and full_tail) else 0
    y_norm_out_t = y_norm_out if emit_y_norm_flag else dummy

    rank, world_size = validate_rank_and_world_size(
        rank,
        world_size,
        supported_world_sizes=TRELLISMX_SUPPORTED_WORLD_SIZES,
    )
    if world_size > 1:
        if allreduce_peer_ptrs is None:
            raise ValueError("allreduce_peer_ptrs must be provided when world_size > 1")
        peer_ptrs_t = pack_peer_ptrs_tensor(
            allreduce_peer_ptrs, shared_out.device, world_size=world_size
        )
    else:
        peer_ptrs_t = dummy

    has_vision_bias = (
        1 if (vision_correction_bias is not None and image_mask is not None) else 0
    )
    vision_bias_t = vision_correction_bias if has_vision_bias else dummy
    image_mask_t = image_mask if has_vision_bias else dummy
    has_valid_tokens = 1 if num_valid_tokens is not None else 0
    valid_tokens_t = num_valid_tokens if has_valid_tokens else dummy
    positions_mode, positions_t = validate_positions_tensor(positions, m_tokens, dummy)
    (
        resolved_steer_enabled,
        steer_scale_t,
        steer_alpha_t,
        steer_dir_t,
        steer_gain_delta_t,
    ) = validate_steering_inputs(
        steer_enabled=steer_enabled,
        steer_scale=steer_scale,
        steer_alpha=steer_alpha,
        steer_dir=steer_dir,
        steer_gain_delta=steer_gain_delta,
        require_gain_delta=full_tail,
        require_cuda=True,
        m_tokens=m_tokens,
        dummy=dummy,
    )
    sh_dn_k_stride = validate_sh_dn_k_stride(intermediate, sh_dn_vals)

    if compiled is None:
        compiled = compile_trellismx_pre_ffn(
            mode=mode,
            num_experts=num_experts,
            top_k=top_k,
            hidden=LAYER_HIDDEN,
            intermediate=intermediate,
            oa=oa_dim,
            max_rows=resolved_max_rows,
            ctas_per_sm=ctas_per_sm,
            sm_count=sm_count,
            use_pdl=use_pdl,
            score_func=score_func,
            world_size=world_size,
            p8_input_mode=p8_input_mode,
            two_shot_w0_min=two_shot_w0_min,
            inbox_max_rows=inbox_max_rows,
            steer_enabled=resolved_steer_enabled,
            device=shared_out.device,
        )
    else:
        expected_meta = {
            "device_index": resolve_cuda_device_index(shared_out.device),
            "mode": str(mode),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "intermediate": int(intermediate),
            "oa": int(oa_dim),
            "max_rows": int(resolved_max_rows),
            "ctas_per_sm": int(ctas_per_sm),
            "world_size": int(world_size),
            "p8_input_mode": str(p8_input_mode),
            "score_func": str(score_func),
            "use_pdl": bool(use_pdl),
            "two_shot_w0_min": int(two_shot_w0_min),
            "steer_enabled": bool(resolved_steer_enabled),
        }
        if sm_count is not None:
            expected_meta["sm_count"] = resolve_persistent_sm_count(sm_count)
        if inbox_max_rows is not None:
            expected_meta["inbox_max_rows"] = int(inbox_max_rows)
        validate_compiled_meta(compiled, "trellismx_pre_ffn", expected_meta)

    stream = current_cuda_stream()
    require_persistent_min_compute_sms(
        compiled,
        "trellismx_pre_ffn",
        device=shared_out.device,
        stream=stream,
        sm_count=sm_count,
        owner="TrellisMXPreFFNMegakernel",
    )
    run_compiled(
        compiled,
        (
            _tensor_ptr(o_attn),
            _tensor_ptr(cos_sin),
            _tensor_ptr(wo_a_vals),
            _tensor_ptr(wo_a_scale_mma),
            _tensor_ptr(wo_b_vals),
            _tensor_ptr(wo_b_scale_mma),
            _tensor_ptr(resid0),
            _tensor_ptr(attn_post),
            _tensor_ptr(attn_comb),
            _tensor_ptr(attn_pre),
            _tensor_ptr(fn),
            _tensor_ptr(hc_scale),
            _tensor_ptr(hc_base),
            _tensor_ptr(ffn_norm),
            _tensor_ptr(resid1),
            _tensor_ptr(ffn_pre),
            _tensor_ptr(ffn_post),
            _tensor_ptr(ffn_comb),
            _tensor_ptr(y_norm_in_t),
            _tensor_ptr(y_norm_out_t),
            _tensor_ptr(w_router),
            _tensor_ptr(correction_bias),
            _tensor_ptr(vision_bias_t),
            _tensor_ptr(image_mask_t, 1),
            _tensor_ptr(valid_tokens_t, 4),
            _tensor_ptr(positions_t, 8),
            _tensor_ptr(sh_gu_vals),
            _tensor_ptr(sh_gu_scale_mma),
            _tensor_ptr(sh_dn_vals),
            _tensor_ptr(sh_dn_scale_mma),
            _tensor_ptr(gate_up_suh),
            _tensor_ptr(p8_packed_a),
            _tensor_ptr(p8_scale_flat),
            _tensor_ptr(topk_ids_out, 4),
            _tensor_ptr(topk_weights_out, 4),
            _tensor_ptr(shared_out),
            _tensor_ptr(ws),
            _tensor_ptr(peer_ptrs_t, 8),
            _tensor_ptr(steer_scale_t, 4),
            _tensor_ptr(steer_alpha_t, 4),
            _tensor_ptr(steer_dir_t, 16),
            _tensor_ptr(steer_gain_delta_t, 4),
            Int32(m_tokens),
            Int32(o_stride_val),
            Int32(ffn_norm_is_bf16),
            Int32(has_vision_bias),
            Int32(has_valid_tokens),
            Int32(positions_mode),
            Int32(sh_dn_k_stride),
            Int32(rank),
            Int32(emit_y_norm_flag),
            Int32(p8_rp2_stride),
            Float32(norm_eps),
            Float32(hc_eps),
            Float32(routed_scaling_factor),
            Float32(swiglu_limit),
            stream,
        ),
    )
    return topk_ids_out, topk_weights_out, shared_out


@program_cache
def _compile_trellismx_post_ffn_cached(
    device_index: int,
    num_experts: int,
    top_k: int,
    hidden: int,
    max_rows: int,
    ctas_per_sm: int,
    sm_count: int,
    use_pdl: bool,
    world_size: int,
    fp16_route_output: bool,
    has_shared_out: bool,
    fuse_post_mhc: bool,
    inbox_max_rows: int | None = None,
):
    resolved_inbox_rows = max_rows if inbox_max_rows is None else int(inbox_max_rows)
    kernel = TrellisMXPostFFNMegakernel(
        num_experts=num_experts,
        top_k=top_k,
        hidden=hidden,
        max_rows=max_rows,
        ctas_per_sm=ctas_per_sm,
        sm_count=sm_count,
        use_pdl=use_pdl,
        world_size=world_size,
        fp16_route_output=fp16_route_output,
        has_shared_out=has_shared_out,
        fuse_post_mhc=fuse_post_mhc,
        inbox_max_rows=resolved_inbox_rows,
    )
    key = (
        int(num_experts),
        int(top_k),
        int(hidden),
        int(max_rows),
        int(ctas_per_sm),
        int(sm_count),
        bool(use_pdl),
        int(world_size),
        bool(fp16_route_output),
        bool(has_shared_out),
        bool(fuse_post_mhc),
        int(resolved_inbox_rows),
    )

    def dummy(align: int = 16):
        return make_ptr(cutlass.Uint8, 128, cute.AddressSpace.gmem, assumed_align=align)

    ptrs = [dummy(16) for _ in range(19)]
    ptrs[1] = dummy(4)  # topk_weights
    ptrs[2] = dummy(4)  # topk_ids
    ptrs[5] = dummy(4)  # num_valid_tokens
    ptrs[6] = dummy(8)  # positions
    ptrs[9] = dummy(8)  # peer_ptrs

    with torch.cuda.device(device_index):
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=(device_index, *key)
        )
        compiled = b12x_compile(
            kernel,
            *ptrs,
            Int32(1),  # m_tokens
            Int32(0),  # has_valid_tokens
            Int32(0),  # positions_mode
            Int32(0),  # rank
            Int32(1),  # pm_norm_is_bf16
            Int32(0),  # pm_emit_mxfp8
            Int32(0),  # pm_mma_tile_m_stride
            Float32(1e-6),  # pm_norm_eps
            Float32(0.0),  # pm_min_amax
            Int32(0),  # ws_off_local_ffn
            Int32(0),  # ws_off_h512_done
            Int32(0),  # ws_off_h512_ready
            Int32(0),  # ws_off_ysq
            Int32(0),  # ws_off_post_ctrl
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.trellismx.post_ffn_megakernel", 5, key
            ),
        )
        if world_size > 1:
            materialize_default_executor(compiled)
    return attach_compiled_meta(
        compiled,
        "trellismx_post_ffn",
        {
            "device_index": int(device_index),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "hidden": int(hidden),
            "max_rows": int(max_rows),
            "ctas_per_sm": int(ctas_per_sm),
            "sm_count": int(sm_count),
            "use_pdl": bool(use_pdl),
            "world_size": int(world_size),
            "fp16_route_output": bool(fp16_route_output),
            "has_shared_out": bool(has_shared_out),
            "fuse_post_mhc": bool(fuse_post_mhc),
            "inbox_max_rows": int(resolved_inbox_rows),
        },
    )


def compile_trellismx_post_ffn(
    *,
    num_experts: int = 384,
    top_k: int = 6,
    hidden: int = LAYER_HIDDEN,
    max_rows: int = 96,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    world_size: int = 1,
    fp16_route_output: bool = False,
    has_shared_out: bool = True,
    fuse_post_mhc: bool = False,
    inbox_max_rows: int | None = None,
    device: torch.device | int | None = None,
):
    """Precompile and cache a specialized ``TrellisMXPostFFNMegakernel``."""
    device_index = resolve_cuda_device_index(device)
    resolved_sms = (
        get_active_sm_count(torch.device(f"cuda:{device_index}"))
        if sm_count is None
        else resolve_persistent_sm_count(sm_count)
    )
    resolved_inbox_rows = int(max_rows if inbox_max_rows is None else inbox_max_rows)
    return _compile_trellismx_post_ffn_cached(
        device_index,
        int(num_experts),
        int(top_k),
        int(hidden),
        int(max_rows),
        int(ctas_per_sm),
        resolved_sms,
        bool(use_pdl),
        int(world_size),
        bool(fp16_route_output),
        bool(has_shared_out),
        bool(fuse_post_mhc),
        resolved_inbox_rows,
    )


def launch_trellismx_post_ffn(
    *,
    routes: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ws: torch.Tensor,
    combined_out: torch.Tensor,
    down_svh: torch.Tensor | None = None,
    shared_out: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    num_experts: int = 384,
    top_k: int | None = None,
    intermediate: int = 1152,
    oa: int | None = None,
    full_tail: bool = True,
    max_rows: int | None = None,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    fp16_route_output: bool = False,
    allreduce_peer_ptrs: Sequence[int] | torch.Tensor | None = None,
    rank: int = 0,
    world_size: int = 1,
    inbox_max_rows: int | None = None,
    # Optional fused Post-FFN mHC + next-layer Pre-Attn RMSNorm + MXFP8 quant (J_PN)
    pm_resid1: torch.Tensor | None = None,
    pm_ffn_post: torch.Tensor | None = None,
    pm_ffn_comb: torch.Tensor | None = None,
    pm_ffn_pre: torch.Tensor | None = None,
    pm_next_norm: torch.Tensor | None = None,
    pm_next_resid: torch.Tensor | None = None,
    pm_next_norm_out: torch.Tensor | None = None,
    pm_next_a_vals: torch.Tensor | None = None,
    pm_next_a_smma: torch.Tensor | None = None,
    pm_norm_eps: float = 1e-6,
    pm_min_amax: float = 0.0,
    compiled: Any | None = None,
) -> torch.Tensor:
    """Launch ``TrellisMXPostFFNMegakernel`` and return ``combined_out``."""
    if combined_out.ndim != 2 or combined_out.shape[1] != LAYER_HIDDEN:
        raise ValueError(
            f"combined_out must have shape (M, {LAYER_HIDDEN}), got {tuple(combined_out.shape)}"
        )
    if combined_out.dtype != torch.bfloat16 or not combined_out.is_contiguous():
        raise ValueError(
            f"combined_out must be contiguous bfloat16, got dtype={combined_out.dtype} "
            f"contiguous={combined_out.is_contiguous()}"
        )
    m_tokens = int(combined_out.shape[0])
    if not (1 <= m_tokens <= LAYER_MAX_ROWS):
        raise ValueError(f"m_tokens must be in 1..{LAYER_MAX_ROWS}, got {m_tokens}")
    resolved_topk = int(topk_ids.shape[1]) if top_k is None else int(top_k)
    resolved_max_rows = (
        resolve_layer_max_rows(m_tokens) if max_rows is None else int(max_rows)
    )
    if m_tokens > resolved_max_rows:
        raise ValueError(f"m_tokens={m_tokens} exceeds max_rows={resolved_max_rows}")
    oa_dim = (
        default_trellismx_oa_for_intermediate(intermediate) if oa is None else int(oa)
    )
    ws_layout = _trellismx_persistent_layer_workspace_layout_cached(
        *_resolve_trellismx_layout_args(
            intermediate, resolved_max_rows, oa_dim, full_tail
        )
    )
    need_ws = ws_layout["total"][1]
    if ws.numel() * ws.element_size() < need_ws:
        raise ValueError(
            f"workspace too small: got {ws.numel() * ws.element_size()} B, need {need_ws} B"
        )

    dummy = ws
    if fp16_route_output and down_svh is None:
        raise ValueError("fp16_route_output=True requires down_svh tensor [5120] fp16")
    down_svh_t = down_svh if down_svh is not None else dummy
    has_shared = shared_out is not None
    if shared_out is not None and not shared_out.is_contiguous():
        raise ValueError("shared_out must be contiguous")
    shared_out_t = shared_out if has_shared else dummy

    rank, world_size = validate_rank_and_world_size(
        rank,
        world_size,
        supported_world_sizes=TRELLISMX_SUPPORTED_WORLD_SIZES,
    )
    if world_size > 1:
        if allreduce_peer_ptrs is None:
            raise ValueError("allreduce_peer_ptrs must be provided when world_size > 1")
        peer_ptrs_t = pack_peer_ptrs_tensor(
            allreduce_peer_ptrs, combined_out.device, world_size=world_size
        )
    else:
        peer_ptrs_t = dummy

    fuse_post_mhc = any(
        t is not None
        for t in (
            pm_resid1,
            pm_ffn_post,
            pm_ffn_comb,
            pm_ffn_pre,
            pm_next_norm,
            pm_next_resid,
            pm_next_norm_out,
            pm_next_a_vals,
            pm_next_a_smma,
        )
    )
    if fuse_post_mhc:
        required_pm = {
            "pm_resid1": pm_resid1,
            "pm_ffn_post": pm_ffn_post,
            "pm_ffn_comb": pm_ffn_comb,
            "pm_ffn_pre": pm_ffn_pre,
            "pm_next_norm": pm_next_norm,
            "pm_next_resid": pm_next_resid,
            "pm_next_norm_out": pm_next_norm_out,
        }
        missing_pm = [k for k, v in required_pm.items() if v is None]
        if missing_pm:
            raise ValueError(f"fused post-FFN mHC requires tensors: {missing_pm}")
        if (pm_next_a_vals is None) != (pm_next_a_smma is None):
            raise ValueError(
                "pm_next_a_vals and pm_next_a_smma must either both be provided or both be None"
            )
        assert pm_next_norm is not None
        pm_norm_is_bf16 = 1 if pm_next_norm.dtype == torch.bfloat16 else 0
        pm_emit_mxfp8 = (
            1 if (pm_next_a_vals is not None and pm_next_a_smma is not None) else 0
        )
        pm_mma_tile_m_stride = (LAYER_HIDDEN // 128) * 512
        pm_next_a_vals_t = pm_next_a_vals if pm_emit_mxfp8 else dummy
        pm_next_a_smma_t = pm_next_a_smma if pm_emit_mxfp8 else dummy
        pm_resid1_t = pm_resid1
        pm_ffn_post_t = pm_ffn_post
        pm_ffn_comb_t = pm_ffn_comb
        pm_ffn_pre_t = pm_ffn_pre
        pm_next_norm_t = pm_next_norm
        pm_next_resid_t = pm_next_resid
        pm_next_norm_out_t = pm_next_norm_out
    else:
        pm_norm_is_bf16 = 0
        pm_emit_mxfp8 = 0
        pm_mma_tile_m_stride = 0
        pm_resid1_t = dummy
        pm_ffn_post_t = dummy
        pm_ffn_comb_t = dummy
        pm_ffn_pre_t = dummy
        pm_next_norm_t = dummy
        pm_next_resid_t = dummy
        pm_next_norm_out_t = dummy
        pm_next_a_vals_t = dummy
        pm_next_a_smma_t = dummy

    has_valid_tokens = 1 if num_valid_tokens is not None else 0
    valid_tokens_t = num_valid_tokens if has_valid_tokens else dummy
    positions_mode, positions_t = validate_positions_tensor(positions, m_tokens, dummy)

    if compiled is None:
        compiled = compile_trellismx_post_ffn(
            num_experts=num_experts,
            top_k=resolved_topk,
            hidden=LAYER_HIDDEN,
            max_rows=resolved_max_rows,
            ctas_per_sm=ctas_per_sm,
            sm_count=sm_count,
            use_pdl=use_pdl,
            world_size=world_size,
            fp16_route_output=fp16_route_output,
            has_shared_out=has_shared,
            fuse_post_mhc=fuse_post_mhc,
            inbox_max_rows=inbox_max_rows,
            device=combined_out.device,
        )
    else:
        expected_meta = {
            "device_index": resolve_cuda_device_index(combined_out.device),
            "num_experts": int(num_experts),
            "top_k": int(resolved_topk),
            "max_rows": int(resolved_max_rows),
            "ctas_per_sm": int(ctas_per_sm),
            "world_size": int(world_size),
            "fp16_route_output": bool(fp16_route_output),
            "has_shared_out": bool(has_shared),
            "fuse_post_mhc": bool(fuse_post_mhc),
            "use_pdl": bool(use_pdl),
        }
        if sm_count is not None:
            expected_meta["sm_count"] = resolve_persistent_sm_count(sm_count)
        if inbox_max_rows is not None:
            expected_meta["inbox_max_rows"] = int(inbox_max_rows)
        validate_compiled_meta(compiled, "trellismx_post_ffn", expected_meta)

    stream = current_cuda_stream()
    require_persistent_min_compute_sms(
        compiled,
        "trellismx_post_ffn",
        device=combined_out.device,
        stream=stream,
        sm_count=sm_count,
        owner="TrellisMXPostFFNMegakernel",
    )
    run_compiled(
        compiled,
        (
            _tensor_ptr(routes),
            _tensor_ptr(topk_weights, 4),
            _tensor_ptr(topk_ids, 4),
            _tensor_ptr(down_svh_t),
            _tensor_ptr(shared_out_t),
            _tensor_ptr(valid_tokens_t, 4),
            _tensor_ptr(positions_t, 8),
            _tensor_ptr(ws),
            _tensor_ptr(combined_out),
            _tensor_ptr(peer_ptrs_t, 8),
            _tensor_ptr(pm_resid1_t),
            _tensor_ptr(pm_ffn_post_t),
            _tensor_ptr(pm_ffn_comb_t),
            _tensor_ptr(pm_ffn_pre_t),
            _tensor_ptr(pm_next_norm_t),
            _tensor_ptr(pm_next_resid_t),
            _tensor_ptr(pm_next_norm_out_t),
            _tensor_ptr(pm_next_a_vals_t),
            _tensor_ptr(pm_next_a_smma_t),
            Int32(m_tokens),
            Int32(has_valid_tokens),
            Int32(positions_mode),
            Int32(rank),
            Int32(pm_norm_is_bf16),
            Int32(pm_emit_mxfp8),
            Int32(pm_mma_tile_m_stride),
            Float32(pm_norm_eps),
            Float32(pm_min_amax),
            Int32(ws_layout["post_local_ffn"][0]),
            Int32(ws_layout["post_h512_done"][0]),
            Int32(ws_layout["post_h512_ready"][0]),
            Int32(ws_layout["post_ysq"][0]),
            Int32(ws_layout["post_ctrl"][0]),
            stream,
        ),
    )
    return combined_out


__all__ = [
    "TRELLISMX_H512_BLOCKS",
    "TRELLISMX_SUPPORTED_INTERS",
    "TRELLISMX_SUPPORTED_MODES",
    "TRELLISMX_SUPPORTED_OA",
    "TRELLISMX_SUPPORTED_P8_INPUT_MODES",
    "TRELLISMX_SUPPORTED_WORLD_SIZES",
    "TrellisMXPostFFNMegakernel",
    "TrellisMXPreFFNMegakernel",
    "allocate_trellismx_persistent_layer_inbox",
    "compile_trellismx_post_ffn",
    "compile_trellismx_pre_ffn",
    "default_trellismx_oa_for_intermediate",
    "launch_trellismx_post_ffn",
    "launch_trellismx_pre_ffn",
    "trellismx_persistent_layer_inbox_nbytes",
    "trellismx_persistent_layer_workspace_layout",
    "trellismx_persistent_layer_workspace_nbytes",
]
