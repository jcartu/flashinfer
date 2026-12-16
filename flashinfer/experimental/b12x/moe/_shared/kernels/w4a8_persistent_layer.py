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

"""Native CuTe DSL full-tail persistent SM120 layer megakernel (`b12x`).

Fuses the ENTIRE post-attention transformer decoder layer tail into ONE
persistent SM120 CuTe DSL kernel launch with ZERO raw `.cu` files, ZERO local
stack spill, and <= 168 registers/thread (2 CTAs/SM = 376 CTAs):

Full-tail mode (``mode="full_tail"``):
  1. ``invRoPE`` (precomputed split FP32 cos/sin) + grouped FP16-MMA ``wo_a``
     (uneven 7 k-parts at M<=8, even 8 k-parts at M>8) + in-place MXFP8 quant.
  2. Adaptive-ks MXFP8 QMMA ``wo_b`` (ks=24 for TP=3 M<=48, ks=16 otherwise),
     chunk-major over 40x128 hidden chunks.
  3. Chunk-pipelined zero-fence Push-v2 Attention PCIe AllReduce (``J_XA``,
     ``which=0``, 1-shot M<16, 2-shot M>=16, ``world_size in {1, 3, 4}``).
  4. Chunk-pipelined Post-Attn mHC + 12 KiB SMEM-staged ``fn [24, 20480]``
     projection (``J_OWNA`` -> ``resid1``, ``xc``, ``mixp``).
  5. Per-token FFN mHC + Sinkhorn-20 (``J_MIX``) with early ``rs[tok]`` release
     on top ``ceil(M/8)`` CTAs so ``J_XNORM`` + Router + Early SH1 overlap
     completely with Sinkhorn-20!
  6. Single-pass fused Pre-FFN RMSNorm + BF16 ``y_norm`` + dual-layout MXFP8
     quantization (``J_XNORM``, zero HBM bounce).
  7. Full persistent W4A8 MoE + Early MXFP8 Shared Expert + chunk-pipelined
     Push-v2 MLP PCIe AllReduce (``J_XF``, ``which=1``) + optional fused
     Post-FFN mHC & next-layer Pre-Attn RMSNorm + MXFP8 quant (``J_PN``).

FFN-only mode (``mode="ffn_only"``):
  Dead-code-eliminates stages 1..6 at compile time and executes stage 7 directly
  from an external ``y_norm`` BF16 input buffer.

Supports:
  - Both TP=3 (``intermediate=768, oa=3072``) and TP=4 (``intermediate=576, oa=2048``)
  - Both Target (``num_experts=384, top_k=6``) and DSpark Draft (``num_experts=128, top_k=3``)
  - Decode and short prefill ``M = 1..96`` (tiered regimes ``max_rows in {8, 16, 96}``)
  - Dense UE8M0 scales AND branchless predicated inline CSF scales (``csf_inline=True``)
  - CUDA-graph padding skip via ``num_valid_tokens`` and/or ``positions < 0``
"""

from __future__ import annotations

from typing import Any, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import (
    ld_shared_i32,
    st_global_i32,
    st_shared_f32,
    st_shared_i32,
)
from b12x._lib.intrinsics.memory import get_ptr_as_int64, shared_ptr_to_u32
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    normalize_w4a8_weight_pack,
)

from .persistent_layer._attn_tail import (
    run_gate_tile_full_tail,
    run_mix_tile,
    run_owna_slice,
    run_route_token_full_tail,
    run_woa_tile,
    run_wob_tile,
    run_xa_chunk,
    run_xnorm_and_quant_task,
)
from .persistent_layer._csf import CSF_INLINE_SUPPORTS_BRANCHLESS, make_csf_readers
from .persistent_layer._intrinsics import (
    atom_add_acq_rel_gpu_i32,
    ld_global_cg_f32,
    ld_global_cg_i32,
    ld_global_cg_i64,
    ld_relaxed_gpu_u32,
    read_tid_x_barrier,
    spin_wait_ge_u32,
    st_release_gpu_u32,
)
from .persistent_layer._layout import (
    CTRL_ATTN_STEER_DONE,
    CTRL_ATTN_STEER_READY,
    CTRL_CTA_DONE_COUNT,
    CTRL_EPOCH,
    CTRL_FC1_ALL_DONE,
    CTRL_FC1_CURSOR,
    CTRL_FC1_SPLIT_K,
    CTRL_FC2_CURSOR,
    CTRL_MIX_DONE,
    CTRL_MIX_READY,
    CTRL_NUM_GROUPS,
    CTRL_OWNA_CURSOR,
    CTRL_OWNA_DONE,
    CTRL_OWNA_READY,
    CTRL_P0_CURSOR,
    CTRL_PHASE0_ARRIVE,
    CTRL_PHASE0_READY,
    CTRL_PN_CURSOR,
    CTRL_ROUTE_READY,
    CTRL_ROUTE_TGS_DONE,
    CTRL_ROUTER_CURSOR,
    CTRL_SH2_ALL_DONE,
    CTRL_SH_DN_CURSOR,
    CTRL_SH_GU_CURSOR,
    CTRL_SH_GU_READY,
    CTRL_SH_GU_TILES_DONE,
    CTRL_SH_STEER_READY,
    CTRL_TOTAL_FC1_TASKS,
    CTRL_WOA_CURSOR,
    CTRL_WOB_CURSOR,
    CTRL_WORDS,
    CTRL_XF_ALL_DONE,
    LAYER_HC,
    LAYER_HIDDEN,
    LAYER_HIDDEN_K32,
    LAYER_MAX_ROWS,
    LAYER_MAX_WOB_KPARTS,
    LAYER_MIX,
    LAYER_OAK,
    LAYER_ROPE_DIM,
    LAYER_SUPPORTED_INTERS,
    LAYER_SUPPORTED_MAX_ROWS,
    LAYER_SUPPORTED_MODES,
    LAYER_SUPPORTED_OA,
    LAYER_THREADS,
    LAYER_WOA_EVEN_PARTS,
    LAYER_WOA_UNEVEN_PARTS,
    attach_compiled_meta,
    default_oa_for_intermediate,
    materialize_default_executor,
    persistent_layer_workspace_layout,
    persistent_layer_workspace_nbytes,
    require_persistent_min_compute_sms,
    resolve_cuda_device_index,
    resolve_layer_max_rows,
    resolve_persistent_sm_count,
    static_router_min_grid,
    validate_compiled_meta,
    validate_full_tail_attn_inputs,
    validate_positions_tensor,
    validate_rank_and_world_size,
    validate_sh_dn_k_stride,
    validate_steering_inputs,
)
from .persistent_layer._push_v2 import (
    PUSH_V2_CHUNKS,
    PUSH_V2_CTRL_EPOCH_W0_OFF,
    PUSH_V2_CTRL_EPOCH_W1_OFF,
    PUSH_V2_SUPPORTED_WORLD_SIZES,
    PUSH_V2_TWO_SHOT_W0_MIN_M,
    PUSH_V2_TWO_SHOT_W1_MIN_M,
    allocate_push_v2_inbox,
    load_peer_bases,
    pack_peer_ptrs_tensor,
    push_v2_inbox_ctrl_offset,
    push_v2_inbox_nbytes,
    push_v2_slot_nbytes,
    select_peer_base,
)
from .w4a8_persistent_ffn import (
    PERSISTENT_FFN_HIDDEN,
    PERSISTENT_FFN_SH_GU_SPLIT_K,
    PERSISTENT_FFN_WARPS,
    W4A8PersistentFFNMegakernel,
    _ld_global_ef_v8_u32_ordered,
)

persistent_layer_inbox_nbytes = push_v2_inbox_nbytes
allocate_persistent_layer_inbox = allocate_push_v2_inbox


class W4A8PersistentLayerMegakernel(W4A8PersistentFFNMegakernel):
    """Unified SM120 CuTe DSL persistent layer megakernel (full_tail & ffn_only)."""

    def __init__(
        self,
        *,
        mode: str = "full_tail",
        num_experts: int = 384,
        top_k: int = 6,
        hidden: int = LAYER_HIDDEN,
        intermediate: int = 768,
        oa: int | None = None,
        max_rows: int = 96,
        ctas_per_sm: int = 2,
        sm_count: int | None = None,
        use_pdl: bool = True,
        score_func: str = "sqrtsoftplus",
        csf_inline: bool = False,
        world_size: int = 1,
        fuse_post_mhc: bool = False,
        two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
        two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
        inbox_max_rows: int | None = None,
        weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
        steer_enabled: bool = False,
    ):
        if mode not in LAYER_SUPPORTED_MODES:
            raise ValueError(f"mode must be in {LAYER_SUPPORTED_MODES}, got {mode!r}")
        if num_experts not in (128, 384):
            raise ValueError(f"num_experts must be 128 or 384, got {num_experts}")
        if top_k not in (3, 6):
            raise ValueError(f"top_k must be 3 or 6, got {top_k}")
        if hidden != LAYER_HIDDEN or intermediate not in LAYER_SUPPORTED_INTERS:
            raise ValueError(
                f"requires hidden={LAYER_HIDDEN}, intermediate in {LAYER_SUPPORTED_INTERS}, "
                f"got hidden={hidden}, intermediate={intermediate}"
            )
        if max_rows not in LAYER_SUPPORTED_MAX_ROWS:
            raise ValueError(
                f"max_rows must be in {LAYER_SUPPORTED_MAX_ROWS}, got {max_rows}"
            )
        oa_dim = default_oa_for_intermediate(intermediate) if oa is None else int(oa)
        if oa_dim not in LAYER_SUPPORTED_OA:
            raise ValueError(f"oa must be in {LAYER_SUPPORTED_OA}, got {oa_dim}")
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

        self.mode = mode
        self.full_tail = mode == "full_tail"
        self.oa = oa_dim
        self.oa_blocks = oa_dim // 64  # 48 (TP=3) or 32 (TP=4)
        # TP=3 OA=3072: uneven 7 k-parts gives 48*7 = 336 <= 376 CTAs/tg (eliminates 1.02/3.06/4.08-wave tail!).
        self.woa_uneven = oa_dim == 3072
        self.woa_k_parts = (
            LAYER_WOA_UNEVEN_PARTS if self.woa_uneven else LAYER_WOA_EVEN_PARTS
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
        self.dense_tg_size = 8 if max_rows == 8 else (16 if max_rows == 16 else 32)
        self.max_dense_tgs = (max_rows + self.dense_tg_size - 1) // self.dense_tg_size
        self.n64_repack = (intermediate % 128) != 0
        self.inter_half_tiles = intermediate // 64
        self.inter_k32 = intermediate // 32
        self.inter_k128_ceil = (intermediate + 127) // 128
        self.inter_k128_h0 = (self.inter_k128_ceil + 1) // 2
        self.inter_k128_h1 = self.inter_k128_ceil - self.inter_k128_h0
        self.fc1_n256_tiles_per_proj = intermediate // 256
        self.fc1_n256_tiles_total = (2 * intermediate) // 256
        self.fc2_n256_tiles = hidden // 256

        self.world_size = world_size
        self.fuse_post_mhc = bool(fuse_post_mhc)
        self.steer_enabled = bool(steer_enabled)
        self.two_shot_w0_min = int(two_shot_w0_min)
        self.two_shot_w1_min = int(two_shot_w1_min)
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

        ws_layout = persistent_layer_workspace_layout(
            intermediate=intermediate,
            max_rows=max_rows,
            oa=oa_dim,
            full_tail=self.full_tail,
        )

        # Attention-tail workspace offsets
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

        # FFN workspace offsets (same attribute names as W4A8PersistentFFNMegakernel)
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

        # Control word byte offsets (words 0..30 reset on final CTA; word 31 = epoch)
        self._ws_off_woa_cursor = self._ws_off_ctrl + CTRL_WOA_CURSOR * 4
        self._ws_off_wob_cursor = self._ws_off_ctrl + CTRL_WOB_CURSOR * 4
        self._ws_off_owna_cursor = self._ws_off_ctrl + CTRL_OWNA_CURSOR * 4
        self._ws_off_owna_done = self._ws_off_ctrl + CTRL_OWNA_DONE * 4
        self._ws_off_owna_ready = self._ws_off_ctrl + CTRL_OWNA_READY * 4
        self._ws_off_attn_steer_done = self._ws_off_ctrl + CTRL_ATTN_STEER_DONE * 4
        self._ws_off_attn_steer_ready = self._ws_off_ctrl + CTRL_ATTN_STEER_READY * 4
        self._ws_off_mix_done = self._ws_off_ctrl + CTRL_MIX_DONE * 4
        self._ws_off_mix_ready = self._ws_off_ctrl + CTRL_MIX_READY * 4
        self._ws_off_sh_steer_ready = self._ws_off_ctrl + CTRL_SH_STEER_READY * 4
        self._ws_off_p0_cursor = self._ws_off_ctrl + CTRL_P0_CURSOR * 4
        self._ws_off_phase0_arrive = self._ws_off_ctrl + CTRL_PHASE0_ARRIVE * 4
        self._ws_off_phase0_ready = self._ws_off_ctrl + CTRL_PHASE0_READY * 4
        self._ws_off_router_cursor = self._ws_off_ctrl + CTRL_ROUTER_CURSOR * 4
        self._ws_off_route_tgs_done = self._ws_off_ctrl + CTRL_ROUTE_TGS_DONE * 4
        self._ws_off_route_ready = self._ws_off_ctrl + CTRL_ROUTE_READY * 4
        self._ws_off_num_groups = self._ws_off_ctrl + CTRL_NUM_GROUPS * 4
        self._ws_off_fc1_split_k = self._ws_off_ctrl + CTRL_FC1_SPLIT_K * 4
        self._ws_off_total_fc1_tasks = self._ws_off_ctrl + CTRL_TOTAL_FC1_TASKS * 4
        self._ws_off_sh_gu_cursor = self._ws_off_ctrl + CTRL_SH_GU_CURSOR * 4
        self._ws_off_sh_gu_tiles_done = self._ws_off_ctrl + CTRL_SH_GU_TILES_DONE * 4
        self._ws_off_sh_gu_ready = self._ws_off_ctrl + CTRL_SH_GU_READY * 4
        self._ws_off_sh_dn_cursor = self._ws_off_ctrl + CTRL_SH_DN_CURSOR * 4
        self._ws_off_sh2_all_done = self._ws_off_ctrl + CTRL_SH2_ALL_DONE * 4
        self._ws_off_fc1_cursor = self._ws_off_ctrl + CTRL_FC1_CURSOR * 4
        self._ws_off_fc1_all_done = self._ws_off_ctrl + CTRL_FC1_ALL_DONE * 4
        self._ws_off_fc2_cursor = self._ws_off_ctrl + CTRL_FC2_CURSOR * 4
        self._ws_off_xf_all_done = self._ws_off_ctrl + CTRL_XF_ALL_DONE * 4
        self._ws_off_pn_cursor = self._ws_off_ctrl + CTRL_PN_CURSOR * 4
        self._ws_off_cta_done_count = self._ws_off_ctrl + CTRL_CTA_DONE_COUNT * 4
        self._ws_off_epoch = self._ws_off_ctrl + CTRL_EPOCH * 4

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

        if self.full_tail:
            # SMEM union: 20 KiB for full_tail (4 KiB per-stage o_attn + 2x8 KiB double-buffered
            # wo_a, 16 KiB wo_b, 12 KiB J_OWNA fn, Push-v2 self-slot).
            # Total dynamic+static SMEM <= 24.4 KiB -> 2 CTAs/SM fit inside 48 KiB carve-out.
            self._smem_union_bytes = 20480
            self._init_smem_meta_offsets(self._smem_union_bytes)
            self._smem_csf_bounds_p0_off = self._smem_meta_end
            self._smem_csf_bounds_p1_off = self._smem_meta_end + 384
            self._smem_csf_slots_off = self._smem_meta_end + 768
            self._smem_fc1_csf_slots_off = self._smem_csf_slots_off
            self._smem_fc2_csf_slots_off = self._smem_csf_slots_off
            total_smem_bytes = (
                self._smem_csf_slots_off + max(2048, self.inter_k128_ceil * 256)
                if self.csf_inline
                else self._smem_meta_end
            )
            self.smem_total_words = total_smem_bytes // 4
        else:
            self._init_ffn_only_smem_layout()

        if self.csf_inline:
            self.csf_w13_reader, self.csf_down_reader = make_csf_readers(
                num_experts, intermediate, hidden
            )
        else:
            self.csf_w13_reader = None
            self.csf_down_reader = None

        self.gate_n_blocks = num_experts // 64
        self.gate_kp = 20 if self.max_tgs == 1 else 10
        self.gate_tasks_per_tg = self.gate_n_blocks * self.gate_kp
        self.router_n_blocks = num_experts // 16
        if max_rows == 96:
            self.router_split_k = 5
        elif max_rows == 8:
            self.router_split_k = 5 if num_experts == 384 else 10
        else:
            self.router_split_k = (
                10 if (num_experts == 128 or self.grid_ctas >= 280) else 5
            )
        self.router_tasks_per_tg = self.router_n_blocks * self.router_split_k
        self.steps_per_router_warp = 80 // (self.router_split_k * PERSISTENT_FFN_WARPS)
        self.sh_gu_split_k = (
            4
            if (self.full_tail and self.max_tgs > 1)
            else (8 if self.full_tail else PERSISTENT_FFN_SH_GU_SPLIT_K)
        )
        self.phase0_ctas_per_tok = 5
        self.vec_iters = num_experts // 128

        min_grid = static_router_min_grid(num_experts)
        if self.grid_ctas < min_grid:
            raise ValueError(
                f"grid_ctas={self.grid_ctas} must be >= {min_grid} for "
                f"num_experts={num_experts}"
            )
        self.use_static_router_partition = (not self.full_tail) and self.max_tgs == 1
        self.use_cooperative_phase0_router = False
        self.use_low_sm_fc1_split_k = False

    @cute.jit
    def __call__(
        self,
        # Pre-FFN attention-tail pointers (DCE'd when full_tail=False)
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
        # FFN pointers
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
        steer_gain_delta: cute.Pointer,
        # Scalar arguments
        m_tokens: Int32,
        o_stride: Int32,
        ffn_norm_is_bf16: Int32,
        has_vision_bias: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        norm_eps: Float32,
        hc_eps: Float32,
        routed_scaling_factor: Float32,
        swiglu_limit: Float32,
        pm_norm_eps: Float32,
        pm_min_amax: Float32,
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
            cute.make_tensor(steer_gain_delta, flat),
            m_tokens,
            o_stride,
            ffn_norm_is_bf16,
            has_vision_bias,
            has_valid_tokens,
            positions_mode,
            sh_dn_k_stride,
            rank,
            pm_norm_is_bf16,
            pm_emit_mxfp8,
            pm_mma_tile_m_stride,
            norm_eps,
            hc_eps,
            routed_scaling_factor,
            swiglu_limit,
            pm_norm_eps,
            pm_min_amax,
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
        steer_gain_delta: cute.Tensor,
        m_tokens: Int32,
        o_stride: Int32,
        ffn_norm_is_bf16: Int32,
        has_vision_bias: Int32,
        has_valid_tokens: Int32,
        positions_mode: Int32,
        sh_dn_k_stride: Int32,
        rank: Int32,
        pm_norm_is_bf16: Int32,
        pm_emit_mxfp8: Int32,
        pm_mma_tile_m_stride: Int32,
        norm_eps: Float32,
        hc_eps: Float32,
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
        smem_csf_bounds_p0 = smem_base + Int32(self._smem_csf_bounds_p0_off)
        smem_csf_bounds_p1 = smem_base + Int32(self._smem_csf_bounds_p1_off)
        smem_csf_slots = smem_base + Int32(self._smem_csf_slots_off)

        # PDL prologue: prefetch w_router slice 0 only in ffn_only single-TG regime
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
        if cutlass.const_expr((not self.full_tail) and self.max_tgs == 1):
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

        # Load persistent epoch(s) and mutable prologue metadata after PDL wait,
        # then publish all prologue SMEM state.
        if tid == Int32(0):
            if cutlass.const_expr(self.world_size > 1):
                if cutlass.const_expr(self.full_tail):
                    ep_w0 = ld_relaxed_gpu_u32(
                        self_inbox_base
                        + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W0_OFF)
                    )
                    st_shared_i32(smem_epoch, ep_w0.to(Int32))
                ep_w1 = ld_relaxed_gpu_u32(
                    self_inbox_base
                    + Int64(self.inbox_ctrl_off + PUSH_V2_CTRL_EPOCH_W1_OFF)
                )
                st_shared_i32(
                    smem_base + Int32(self._smem_epoch_w1_off), ep_w1.to(Int32)
                )
            else:
                ep_u = ld_relaxed_gpu_u32(ws_base + Int64(self._ws_off_epoch))
                st_shared_i32(smem_epoch, ep_u.to(Int32))
                st_shared_i32(
                    smem_base + Int32(self._smem_epoch_w1_off), ep_u.to(Int32)
                )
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

        # =====================================================================
        # FULL-TAIL PRE-FFN PIPELINE (DCE'd completely when mode == "ffn_only")
        # =====================================================================
        if cutlass.const_expr(self.full_tail):
            # -----------------------------------------------------------------
            # Stage A1: invRoPE + grouped FP16-MMA wo_a + finish_woa (MXFP8)
            # -----------------------------------------------------------------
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
                # Wave 0 uses lock-free bid dispatch (eliminates 376-CTA launch cursor contention!)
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
                            # L2 weight reuse across token groups (tg inner to rb, kp)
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

            # -----------------------------------------------------------------
            # Stage A2 + A3: chunk-major 64-row double-buffered MXFP8 wo_b + J_XA
            # Break LICM live ranges from wo_a before wo_b + direct finish_wob Push-v2!
            # -----------------------------------------------------------------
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
                # TP=3 OA=3072: ks=24 (4 k-parts x 6 K128 stages) all the way up to M<=96!
                wob_kp_b = Int32(4)
                wob_k128_b = Int32(6)
                wob_rbs_b = Int32(12)
            elif cutlass.const_expr(self.oa == 4096):
                # TP=2 OA=4096: 4 k-parts x 8 K128 stages (16 rbs/kp = 64 rbs total)
                wob_kp_b = Int32(4)
                wob_k128_b = Int32(8)
                wob_rbs_b = Int32(16)
            elif cutlass.const_expr(self.oa == 8192):
                # TP=1 OA=8192: 4 k-parts x 16 K128 stages (32 rbs/kp = 128 rbs total)
                wob_kp_b = Int32(4)
                wob_k128_b = Int32(16)
                wob_rbs_b = Int32(32)
            else:
                wob_kp_b = Int32(4)
                wob_k128_b = Int32(4)
                wob_rbs_b = Int32(8)

            per_chunk_b = Int32(2) * wob_kp_b * live_tgs_b
            total_wob = (
                Int32(PUSH_V2_CHUNKS)
                if m_live_b == Int32(0)
                else Int32(PUSH_V2_CHUNKS) * per_chunk_b
            )
            # On r8/r16 (total_wob <= 320 <= grid_ctas): 1-wave lock-free bid dispatch (0 wob_cursor atomics!).
            # On r96 (total_wob = 640): dynamic wob_cursor pipelines chunk 0..39 behind multi-wave J_WOA!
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
                            # L2 weight reuse across token groups (tg inner to chunk, kp, rb_half)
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

            # -----------------------------------------------------------------
            # Stage A4: J_OWNA (160 slices x owna_spans, chunk-pipelined on xa_chunk_done)
            # On r8/r16 (lockfree_wob): circular-shifted lock-free bid puts the 56 idle CTAs
            # (bid >= total_wob) onto slices 0..55 (chunks 0..13) immediately with 0 atomics!
            # Break LICM live ranges from wo_a/wo_b before J_OWNA/J_MIX/J_XNORM.
            # -----------------------------------------------------------------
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
                    if cutlass.const_expr(self.max_rows == 8):
                        s_ow = ow_idx
                        span_ow = Int32(0)
                    else:
                        span_ow = ow_idx % owna_spans
                        s_ow = ow_idx // owna_spans
                    resid0_base = get_ptr_as_int64(resid0, Int64(0))
                    attn_post_base = get_ptr_as_int64(attn_post, Int64(0))
                    attn_comb_base = get_ptr_as_int64(attn_comb, Int64(0))
                    attn_pre_base = get_ptr_as_int64(attn_pre, Int64(0))
                    fn_base = get_ptr_as_int64(fn, Int64(0))
                    resid1_base = get_ptr_as_int64(resid1, Int64(0))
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
                        resid0_base,
                        attn_post_base,
                        attn_comb_base,
                        attn_pre_base,
                        fn_base,
                        resid1_base,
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
                        if cutlass.const_expr(self.max_rows == 8):
                            s_ow = ow_idx
                            span_ow = Int32(0)
                        else:
                            span_ow = ow_idx % owna_spans
                            s_ow = ow_idx // owna_spans
                        resid0_base = get_ptr_as_int64(resid0, Int64(0))
                        attn_post_base = get_ptr_as_int64(attn_post, Int64(0))
                        attn_comb_base = get_ptr_as_int64(attn_comb, Int64(0))
                        attn_pre_base = get_ptr_as_int64(attn_pre, Int64(0))
                        fn_base = get_ptr_as_int64(fn, Int64(0))
                        resid1_base = get_ptr_as_int64(resid1, Int64(0))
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
                            resid0_base,
                            attn_post_base,
                            attn_comb_base,
                            attn_pre_base,
                            fn_base,
                            resid1_base,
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

            # -----------------------------------------------------------------
            # Stage A5 (J_MIX) + Stage A6/A7 (J_XNORM + 64-row J_GATE + 1-CTA/tok J_ROUTE)
            # - r8/r16 (max_tgs==1): J_XNORM is FUSED into J_GATE; J_GATE, SH1, J_ROUTE,
            #   and J_MIX run on completely disjoint lock-free CTA ranges!
            # - r96 (max_tgs>1): lock-free vectorized 2-tok/CTA J_XNORM -> lock-free
            #   64-row L2-cached J_GATE + 1-CTA/tok J_ROUTE!
            # -----------------------------------------------------------------
            if tid_o == Int32(0):
                spin_wait_ge_u32(ws_base + Int64(self._ws_off_owna_ready), Uint32(1))
            cute.arch.sync_threads()
            tid_o = read_tid_x_barrier()
            warp_o = cute.arch.make_warp_uniform(tid_o >> Int32(5))
            lane_o = tid_o & Int32(31)

            num_mix_tiles = (m_tokens + Int32(7)) >> Int32(3)
            mix_slot = Int32(self.grid_ctas - 1) - bid
            if mix_slot < num_mix_tiles:
                hc_scale_base = get_ptr_as_int64(hc_scale, Int64(0))
                hc_base_base = get_ptr_as_int64(hc_base, Int64(0))
                ffn_pre_base = get_ptr_as_int64(ffn_pre, Int64(0))
                ffn_post_base = get_ptr_as_int64(ffn_post, Int64(0))
                ffn_comb_base = get_ptr_as_int64(ffn_comb, Int64(0))
                run_mix_tile(
                    mix_slot,
                    num_mix_tiles,
                    m_tokens,
                    tid_o,
                    warp_o,
                    lane_o,
                    ws_base,
                    hc_scale_base,
                    hc_base_base,
                    ffn_pre_base,
                    ffn_post_base,
                    ffn_comb_base,
                    norm_eps,
                    hc_eps,
                    ws_off_mixp=self._ws_off_mixp,
                    ws_off_mix_done=self._ws_off_mix_done,
                    ws_off_mix_ready=self._ws_off_mix_ready,
                )
            elif cutlass.const_expr(self.max_tgs == 1):
                m_live_g = ld_shared_i32(smem_mlive)
                route_bid0 = (
                    self.gate_tasks_per_tg + self.inter_half_tiles * self.sh_gu_split_k
                )
                disjoint_r8_r16 = self.grid_ctas >= route_bid0 + self.max_rows + 2
                if m_live_g == Int32(0):
                    if bid == Int32(0) and tid_o == Int32(0):
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                        )
                        st_global_i32(
                            ws_base + Int64(self._ws_off_fc1_split_k), Int32(1)
                        )
                        st_global_i32(
                            ws_base + Int64(self._ws_off_total_fc1_tasks), Int32(0)
                        )
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_route_ready), Uint32(1)
                        )
                elif bid < Int32(self.gate_tasks_per_tg):
                    ffn_norm_base = get_ptr_as_int64(ffn_norm, Int64(0))
                    w_router_base = get_ptr_as_int64(w_router, Int64(0))
                    rb_g = bid // Int32(self.gate_kp)
                    kp_g = bid % Int32(self.gate_kp)
                    run_gate_tile_full_tail(
                        rb_g,
                        kp_g,
                        Int32(0),
                        m_live_g,
                        ffn_norm_is_bf16,
                        norm_eps,
                        tid_o,
                        warp_o,
                        lane_o,
                        lane_o >> Int32(2),
                        lane_o & Int32(3),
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
                        emit_y_fp8_b12x=(not self.canonical_presplit),
                    )
                    if cutlass.const_expr(not disjoint_r8_r16):
                        cute.arch.sync_threads()
                        if bid < m_live_g:
                            cb_base = get_ptr_as_int64(correction_bias, Int64(0))
                            vcb_base = get_ptr_as_int64(
                                vision_correction_bias, Int64(0)
                            )
                            im_base = get_ptr_as_int64(image_mask, Int64(0))
                            run_route_token_full_tail(
                                bid,
                                m_live_g,
                                has_vision_bias,
                                routed_scaling_factor,
                                tid_o,
                                warp_o,
                                lane_o,
                                smem_base,
                                smem_tok_valid,
                                ws_base,
                                cb_base,
                                vcb_base,
                                im_base,
                                num_experts=self.num_experts,
                                top_k=self.top_k,
                                max_rows=self.max_rows,
                                max_tgs=self.max_tgs,
                                span=self.span,
                                log2_span=self.log2_span,
                                inter_half_tiles=self.inter_half_tiles,
                                score_func=self.score_func,
                                ws_off_router_logits=self._ws_off_router_logits,
                                ws_off_router_arrive=self._ws_off_router_arrive,
                                ws_off_topk_w=self._ws_off_topk_w,
                                ws_off_ecount=self._ws_off_ecount,
                                ws_off_table_routes=self._ws_off_table_routes,
                                ws_off_num_groups=self._ws_off_num_groups,
                                ws_off_entry_expert=self._ws_off_entry_expert,
                                ws_off_entry_chunk=self._ws_off_entry_chunk,
                                ws_off_route_tgs_done=self._ws_off_route_tgs_done,
                                ws_off_fc1_split_k=self._ws_off_fc1_split_k,
                                ws_off_total_fc1_tasks=self._ws_off_total_fc1_tasks,
                                ws_off_route_ready=self._ws_off_route_ready,
                            )
                elif cutlass.const_expr(disjoint_r8_r16):
                    if bid >= Int32(route_bid0) and bid < Int32(route_bid0) + m_live_g:
                        cb_base = get_ptr_as_int64(correction_bias, Int64(0))
                        vcb_base = get_ptr_as_int64(vision_correction_bias, Int64(0))
                        im_base = get_ptr_as_int64(image_mask, Int64(0))
                        run_route_token_full_tail(
                            bid - Int32(route_bid0),
                            m_live_g,
                            has_vision_bias,
                            routed_scaling_factor,
                            tid_o,
                            warp_o,
                            lane_o,
                            smem_base,
                            smem_tok_valid,
                            ws_base,
                            cb_base,
                            vcb_base,
                            im_base,
                            num_experts=self.num_experts,
                            top_k=self.top_k,
                            max_rows=self.max_rows,
                            max_tgs=self.max_tgs,
                            span=self.span,
                            log2_span=self.log2_span,
                            inter_half_tiles=self.inter_half_tiles,
                            score_func=self.score_func,
                            ws_off_router_logits=self._ws_off_router_logits,
                            ws_off_router_arrive=self._ws_off_router_arrive,
                            ws_off_topk_w=self._ws_off_topk_w,
                            ws_off_ecount=self._ws_off_ecount,
                            ws_off_table_routes=self._ws_off_table_routes,
                            ws_off_num_groups=self._ws_off_num_groups,
                            ws_off_entry_expert=self._ws_off_entry_expert,
                            ws_off_entry_chunk=self._ws_off_entry_chunk,
                            ws_off_route_tgs_done=self._ws_off_route_tgs_done,
                            ws_off_fc1_split_k=self._ws_off_fc1_split_k,
                            ws_off_total_fc1_tasks=self._ws_off_total_fc1_tasks,
                            ws_off_route_ready=self._ws_off_route_ready,
                        )
            else:
                m_live_xn = ld_shared_i32(smem_mlive)
                total_xn = ((m_live_xn + Int32(1)) >> Int32(1)) * Int32(
                    self.phase0_ctas_per_tok
                )
                if total_xn == Int32(0):
                    if bid == Int32(0) and tid_o == Int32(0):
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                        )
                else:
                    ffn_norm_base = get_ptr_as_int64(ffn_norm, Int64(0))
                    xn_stride = Int32(self.grid_ctas) - num_mix_tiles
                    xn_idx = bid
                    while xn_idx < total_xn:
                        run_xnorm_and_quant_task(
                            xn_idx,
                            total_xn,
                            m_live_xn,
                            ffn_norm_is_bf16,
                            norm_eps,
                            tid_o,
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
                            emit_y_fp8_b12x=(not self.canonical_presplit),
                        )
                        xn_idx = xn_idx + xn_stride

            if cutlass.const_expr(self.max_tgs > 1):
                if tid_o == Int32(0):
                    spin_wait_ge_u32(
                        ws_base + Int64(self._ws_off_phase0_ready), Uint32(1)
                    )
                cute.arch.sync_threads()

                m_live_g = ld_shared_i32(smem_mlive)
                if m_live_g == Int32(0):
                    if bid == Int32(0) and tid_o == Int32(0):
                        st_global_i32(
                            ws_base + Int64(self._ws_off_fc1_split_k), Int32(1)
                        )
                        st_global_i32(
                            ws_base + Int64(self._ws_off_total_fc1_tasks), Int32(0)
                        )
                        st_release_gpu_u32(
                            ws_base + Int64(self._ws_off_route_ready), Uint32(1)
                        )
                else:
                    live_tgs_g = (m_live_g + Int32(self.tg_size - 1)) // Int32(
                        self.tg_size
                    )
                    total_gate = live_tgs_g * Int32(self.gate_tasks_per_tg)
                    w_router_base = get_ptr_as_int64(w_router, Int64(0))
                    ffn_norm_base_g = get_ptr_as_int64(ffn_norm, Int64(0))
                    cb_base = get_ptr_as_int64(correction_bias, Int64(0))
                    vcb_base = get_ptr_as_int64(vision_correction_bias, Int64(0))
                    im_base = get_ptr_as_int64(image_mask, Int64(0))
                    if total_gate + m_live_g <= Int32(self.grid_ctas):
                        # Disjoint lock-free dispatch: [0..total_gate) run J_GATE,
                        # [total_gate..total_gate+m_live) run J_ROUTE, rest start SH1 immediately!
                        if bid < total_gate:
                            tg_g = bid % live_tgs_g
                            rem_g = bid // live_tgs_g
                            rb_g = rem_g // Int32(self.gate_kp)
                            kp_g = rem_g % Int32(self.gate_kp)
                            run_gate_tile_full_tail(
                                rb_g,
                                kp_g,
                                tg_g,
                                m_live_g,
                                ffn_norm_is_bf16,
                                norm_eps,
                                tid_o,
                                warp_o,
                                lane_o,
                                lane_o >> Int32(2),
                                lane_o & Int32(3),
                                smem_base,
                                smem_tok_valid,
                                ws_base,
                                ffn_norm_base_g,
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
                                emit_y_fp8_b12x=(not self.canonical_presplit),
                            )
                        elif bid < total_gate + m_live_g:
                            run_route_token_full_tail(
                                bid - total_gate,
                                m_live_g,
                                has_vision_bias,
                                routed_scaling_factor,
                                tid_o,
                                warp_o,
                                lane_o,
                                smem_base,
                                smem_tok_valid,
                                ws_base,
                                cb_base,
                                vcb_base,
                                im_base,
                                num_experts=self.num_experts,
                                top_k=self.top_k,
                                max_rows=self.max_rows,
                                max_tgs=self.max_tgs,
                                span=self.span,
                                log2_span=self.log2_span,
                                inter_half_tiles=self.inter_half_tiles,
                                score_func=self.score_func,
                                ws_off_router_logits=self._ws_off_router_logits,
                                ws_off_router_arrive=self._ws_off_router_arrive,
                                ws_off_topk_w=self._ws_off_topk_w,
                                ws_off_ecount=self._ws_off_ecount,
                                ws_off_table_routes=self._ws_off_table_routes,
                                ws_off_num_groups=self._ws_off_num_groups,
                                ws_off_entry_expert=self._ws_off_entry_expert,
                                ws_off_entry_chunk=self._ws_off_entry_chunk,
                                ws_off_route_tgs_done=self._ws_off_route_tgs_done,
                                ws_off_fc1_split_k=self._ws_off_fc1_split_k,
                                ws_off_total_fc1_tasks=self._ws_off_total_fc1_tasks,
                                ws_off_route_ready=self._ws_off_route_ready,
                            )
                    else:
                        g_idx = bid
                        while g_idx < total_gate:
                            tg_g = g_idx % live_tgs_g
                            rem_g = g_idx // live_tgs_g
                            rb_g = rem_g // Int32(self.gate_kp)
                            kp_g = rem_g % Int32(self.gate_kp)
                            run_gate_tile_full_tail(
                                rb_g,
                                kp_g,
                                tg_g,
                                m_live_g,
                                ffn_norm_is_bf16,
                                norm_eps,
                                tid_o,
                                warp_o,
                                lane_o,
                                lane_o >> Int32(2),
                                lane_o & Int32(3),
                                smem_base,
                                smem_tok_valid,
                                ws_base,
                                ffn_norm_base_g,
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
                                emit_y_fp8_b12x=(not self.canonical_presplit),
                            )
                            g_idx = g_idx + Int32(self.grid_ctas)
                            if g_idx < total_gate:
                                cute.arch.sync_threads()
                        tok_r = bid
                        while tok_r < m_live_g:
                            run_route_token_full_tail(
                                tok_r,
                                m_live_g,
                                has_vision_bias,
                                routed_scaling_factor,
                                tid_o,
                                warp_o,
                                lane_o,
                                smem_base,
                                smem_tok_valid,
                                ws_base,
                                cb_base,
                                vcb_base,
                                im_base,
                                num_experts=self.num_experts,
                                top_k=self.top_k,
                                max_rows=self.max_rows,
                                max_tgs=self.max_tgs,
                                span=self.span,
                                log2_span=self.log2_span,
                                inter_half_tiles=self.inter_half_tiles,
                                score_func=self.score_func,
                                ws_off_router_logits=self._ws_off_router_logits,
                                ws_off_router_arrive=self._ws_off_router_arrive,
                                ws_off_topk_w=self._ws_off_topk_w,
                                ws_off_ecount=self._ws_off_ecount,
                                ws_off_table_routes=self._ws_off_table_routes,
                                ws_off_num_groups=self._ws_off_num_groups,
                                ws_off_entry_expert=self._ws_off_entry_expert,
                                ws_off_entry_chunk=self._ws_off_entry_chunk,
                                ws_off_route_tgs_done=self._ws_off_route_tgs_done,
                                ws_off_fc1_split_k=self._ws_off_fc1_split_k,
                                ws_off_total_fc1_tasks=self._ws_off_total_fc1_tasks,
                                ws_off_route_ready=self._ws_off_route_ready,
                            )
                            tok_r = tok_r + Int32(self.grid_ctas)
                            if tok_r < m_live_g:
                                cute.arch.sync_threads()

        # =====================================================================
        # FFN TAIL (Router + Early SH1 + SH2 + FC1 + FC2 + Push-v2 J_XF + J_PN)
        # Re-read %tid.x via compiler barrier when full_tail=True so LICM never
        # stretches attention-tail lane-index derivatives across all FFN phases.
        # =====================================================================
        tid_f = read_tid_x_barrier() if cutlass.const_expr(self.full_tail) else tid
        bid_f = bid
        warp_f = cute.arch.make_warp_uniform(tid_f >> Int32(5))
        lane_f = tid_f & Int32(31)
        g_f = lane_f >> Int32(2)
        q_f = lane_f & Int32(3)
        ws_base_f = ws_base
        smem_base_f = smem_base
        self._run_ffn_body(
            tid_f,
            bid_f,
            warp_f,
            lane_f,
            g_f,
            q_f,
            ws_base_f,
            smem_base_f,
            smem_base_f + Int32(self._smem_flag_off),
            smem_base_f + Int32(self._smem_task0_off),
            smem_base_f + Int32(self._smem_epoch_w1_off),
            smem_base_f + Int32(self._smem_mlive_off),
            smem_base_f + Int32(self._smem_tok_valid_off),
            smem_base_f + Int32(self._smem_csf_bounds_p0_off),
            smem_base_f + Int32(self._smem_csf_bounds_p1_off),
            smem_base_f + Int32(self._smem_csf_slots_off),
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

        # Final CTA Self-Reset + Epoch Advance + PDL Launch Dependents
        self._final_cta_reset(
            tid_f,
            ws_base_f,
            smem_base_f + Int32(self._smem_flag_off),
            smem_base_f + Int32(self._smem_epoch_off),
            smem_base_f + Int32(self._smem_epoch_w1_off),
            peer_ptrs,
            rank,
            ctrl_reset_words=CTRL_WORDS - 1,
        )


# =============================================================================
# Compiled Program Cache & High-Level Strongly-Typed Launcher
# =============================================================================


@program_cache
def _compile_w4a8_persistent_layer_cached(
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
    csf_inline: bool,
    world_size: int,
    fuse_post_mhc: bool,
    two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
    two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
    inbox_max_rows: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    steer_enabled: bool = False,
):
    resolved_inbox_rows = max_rows if inbox_max_rows is None else int(inbox_max_rows)
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    kernel = W4A8PersistentLayerMegakernel(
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
        csf_inline=csf_inline,
        world_size=world_size,
        fuse_post_mhc=fuse_post_mhc,
        two_shot_w0_min=two_shot_w0_min,
        two_shot_w1_min=two_shot_w1_min,
        inbox_max_rows=resolved_inbox_rows,
        weight_pack=resolved_pack,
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
        bool(csf_inline),
        bool(csf_inline and CSF_INLINE_SUPPORTS_BRANCHLESS),
        int(world_size),
        bool(fuse_post_mhc),
        int(two_shot_w0_min),
        int(two_shot_w1_min),
        int(resolved_inbox_rows),
        str(resolved_pack),
        bool(steer_enabled),
    )

    def dummy(align: int = 16):
        return make_ptr(cutlass.Uint8, 128, cute.AddressSpace.gmem, assumed_align=align)

    ptrs = [dummy(16) for _ in range(49)]
    ptrs[22] = dummy(1)  # image_mask
    ptrs[23] = dummy(4)  # num_valid_tokens
    ptrs[24] = dummy(8)  # positions
    ptrs[35] = dummy(8)  # peer_ptrs
    ptrs[45] = dummy(4)  # steer_scale
    ptrs[46] = dummy(4)  # steer_alpha
    ptrs[47] = dummy(16)  # steer_dir
    ptrs[48] = dummy(4)  # steer_gain_delta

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
            Int32(1),  # pm_norm_is_bf16
            Int32(0),  # pm_emit_mxfp8
            Int32(0),  # pm_mma_tile_m_stride
            Float32(1e-6),  # norm_eps
            Float32(1e-6),  # hc_eps
            Float32(1.0),  # routed_scaling_factor
            Float32(7.0),  # swiglu_limit
            Float32(1e-6),  # pm_norm_eps
            Float32(0.0),  # pm_min_amax
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.w4a8.persistent_layer", 42, key
            ),
        )
        # Eagerly materialize CUDA module on this device before multi-GPU collective launch
        # so cuModuleLoadData cannot serialize behind an already-spinning peer Push-v2 kernel.
        if world_size > 1:
            materialize_default_executor(compiled)
    return attach_compiled_meta(
        compiled,
        "w4a8_persistent_layer",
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
            "csf_inline": bool(csf_inline),
            "world_size": int(world_size),
            "fuse_post_mhc": bool(fuse_post_mhc),
            "two_shot_w0_min": int(two_shot_w0_min),
            "two_shot_w1_min": int(two_shot_w1_min),
            "inbox_max_rows": int(resolved_inbox_rows),
            "weight_pack": str(resolved_pack),
            "steer_enabled": bool(steer_enabled),
        },
    )


def compile_w4a8_persistent_layer(
    *,
    mode: str = "full_tail",
    num_experts: int = 384,
    top_k: int = 6,
    hidden: int = LAYER_HIDDEN,
    intermediate: int = 768,
    oa: int | None = None,
    max_rows: int = 96,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    score_func: str = "sqrtsoftplus",
    csf_inline: bool = False,
    world_size: int = 1,
    fuse_post_mhc: bool = False,
    two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
    two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
    inbox_max_rows: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    steer_enabled: bool = False,
    device: torch.device | int | None = None,
):
    """Precompile and cache a specialized W4A8 persistent layer megakernel."""
    device_index = resolve_cuda_device_index(device)
    if sm_count is None:
        sm_count = get_active_sm_count(torch.device(f"cuda:{device_index}"))
    else:
        sm_count = resolve_persistent_sm_count(sm_count)
    oa_dim = default_oa_for_intermediate(intermediate) if oa is None else int(oa)
    resolved_inbox_rows = int(max_rows if inbox_max_rows is None else inbox_max_rows)
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    return _compile_w4a8_persistent_layer_cached(
        device_index,
        str(mode),
        int(num_experts),
        int(top_k),
        int(hidden),
        int(intermediate),
        oa_dim,
        int(max_rows),
        int(ctas_per_sm),
        int(sm_count),
        bool(use_pdl),
        str(score_func),
        bool(csf_inline),
        int(world_size),
        bool(fuse_post_mhc),
        int(two_shot_w0_min),
        int(two_shot_w1_min),
        resolved_inbox_rows,
        resolved_pack,
        bool(steer_enabled),
    )


def _tensor_ptr(tensor: torch.Tensor, align: int = 16) -> cute.Pointer:
    return make_ptr(
        cutlass.Uint8,
        int(tensor.data_ptr()),
        cute.AddressSpace.gmem,
        assumed_align=align,
    )


def launch_w4a8_persistent_layer(
    *,
    mode: str = "full_tail",
    # FFN core tensors (required in both modes)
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
    ws: torch.Tensor,
    combined_out: torch.Tensor,
    # Pre-FFN attention-tail tensors (required when mode="full_tail")
    o_attn: torch.Tensor | None = None,
    o_stride: int | None = None,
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
    # External y_norm input (required when mode="ffn_only")
    y_norm: torch.Tensor | None = None,
    # Optional routing / masking / padding
    vision_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    # Problem parameters
    num_experts: int | None = None,
    top_k: int | None = None,
    intermediate: int | None = None,
    oa: int | None = None,
    max_rows: int | None = None,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: float = 7.0,
    norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    ctas_per_sm: int = 2,
    sm_count: int | None = None,
    use_pdl: bool = True,
    score_func: str = "sqrtsoftplus",
    csf_inline: bool = False,
    # Multi-GPU Push-v2 PCIe AllReduce (J_XA & J_XF)
    allreduce_peer_ptrs: Sequence[int | torch.Tensor] | torch.Tensor | None = None,
    rank: int = 0,
    world_size: int = 1,
    two_shot_w0_min: int = PUSH_V2_TWO_SHOT_W0_MIN_M,
    two_shot_w1_min: int = PUSH_V2_TWO_SHOT_W1_MIN_M,
    inbox_max_rows: int | None = None,
    # Optional fused Post-FFN mHC & next-layer RMSNorm + MXFP8 quant (J_PN)
    pm_resid1: torch.Tensor | None = None,
    pm_ffn_post: torch.Tensor | None = None,
    pm_ffn_comb: torch.Tensor | None = None,
    pm_ffn_pre: torch.Tensor | None = None,
    pm_next_norm: torch.Tensor | None = None,
    pm_next_resid: torch.Tensor | None = None,
    pm_next_norm_out: torch.Tensor | None = None,
    pm_next_a_vals: torch.Tensor | None = None,
    pm_next_a_smma: torch.Tensor | None = None,
    pm_norm_eps: float | None = None,
    pm_min_amax: float = 0.0,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    # Optional inline per-token rank-1 steering (Point 1: y_attn [full_tail], Point 2: shared_out)
    steer_scale: torch.Tensor | None = None,
    steer_alpha: torch.Tensor | None = None,
    steer_dir: torch.Tensor | None = None,
    steer_gain_delta: torch.Tensor | None = None,
    steer_enabled: bool | None = None,
    compiled: Any | None = None,
) -> torch.Tensor:
    """Launch the unified SM120 persistent layer megakernel (full_tail or ffn_only)."""
    if mode not in LAYER_SUPPORTED_MODES:
        raise ValueError(f"mode must be in {LAYER_SUPPORTED_MODES}, got {mode!r}")
    full_tail = mode == "full_tail"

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
    if m_tokens < 1 or m_tokens > LAYER_MAX_ROWS:
        raise ValueError(f"m_tokens must be in 1..{LAYER_MAX_ROWS}, got {m_tokens}")

    if num_experts is None:
        num_experts = int(w_router.shape[0])
    if top_k is None:
        top_k = 6 if num_experts == 384 else 3
    if intermediate is None:
        intermediate = int(sh_gu_vals.shape[0]) // 2
    if intermediate not in LAYER_SUPPORTED_INTERS:
        raise ValueError(
            f"intermediate must be in {LAYER_SUPPORTED_INTERS}, got {intermediate}"
        )
    oa_dim = default_oa_for_intermediate(intermediate) if oa is None else int(oa)
    if oa_dim not in LAYER_SUPPORTED_OA:
        raise ValueError(f"oa must be in {LAYER_SUPPORTED_OA}, got {oa_dim}")
    resolved_max_rows = (
        resolve_layer_max_rows(m_tokens) if max_rows is None else int(max_rows)
    )
    if m_tokens > resolved_max_rows:
        raise ValueError(f"m_tokens={m_tokens} exceeds max_rows={resolved_max_rows}")

    need_ws = persistent_layer_workspace_nbytes(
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
        required_full = {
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
        missing = [k for k, v in required_full.items() if v is None]
        if missing:
            raise ValueError(f"mode='full_tail' requires tensors: {missing}")
        assert o_attn is not None and cos_sin is not None
        assert wo_a_vals is not None and wo_a_scale_mma is not None
        assert wo_b_vals is not None and wo_b_scale_mma is not None
        assert resid0 is not None and attn_post is not None
        assert attn_comb is not None and attn_pre is not None
        assert fn is not None and hc_scale is not None and hc_base is not None
        assert ffn_norm is not None and resid1 is not None
        assert ffn_pre is not None and ffn_post is not None and ffn_comb is not None

        o_stride_val = validate_full_tail_attn_inputs(
            o_attn, cos_sin, m_tokens, oa_dim, o_stride
        )
        if ffn_norm.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"ffn_norm must be bfloat16 or float32, got {ffn_norm.dtype}"
            )
        ffn_norm_is_bf16 = 1 if ffn_norm.dtype == torch.bfloat16 else 0
        y_norm_t = dummy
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
        y_norm_t = y_norm

    rank, world_size = validate_rank_and_world_size(
        rank,
        world_size,
        supported_world_sizes=PUSH_V2_SUPPORTED_WORLD_SIZES,
    )
    if world_size > 1:
        if allreduce_peer_ptrs is None:
            raise ValueError("allreduce_peer_ptrs must be provided when world_size > 1")
        peer_ptrs_t = pack_peer_ptrs_tensor(
            allreduce_peer_ptrs, combined_out.device, world_size=world_size
        )
    else:
        peer_ptrs_t = dummy

    # Post-FFN mHC & J_PN wiring: in full_tail, default pm_{resid1,ffn_post,ffn_comb,ffn_pre}
    # to the in-kernel J_OWNA / J_MIX output buffers!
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
        if full_tail:
            pm_resid1 = resid1 if pm_resid1 is None else pm_resid1
            pm_ffn_post = ffn_post if pm_ffn_post is None else pm_ffn_post
            pm_ffn_comb = ffn_comb if pm_ffn_comb is None else pm_ffn_comb
            pm_ffn_pre = ffn_pre if pm_ffn_pre is None else pm_ffn_pre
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
    eff_pm_norm_eps = norm_eps if pm_norm_eps is None else float(pm_norm_eps)

    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    if compiled is None:
        compiled = compile_w4a8_persistent_layer(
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
            csf_inline=csf_inline,
            world_size=world_size,
            fuse_post_mhc=fuse_post_mhc,
            two_shot_w0_min=two_shot_w0_min,
            two_shot_w1_min=two_shot_w1_min,
            inbox_max_rows=inbox_max_rows,
            weight_pack=resolved_pack,
            steer_enabled=resolved_steer_enabled,
            device=combined_out.device,
        )
    else:
        expected_meta = {
            "device_index": resolve_cuda_device_index(combined_out.device),
            "mode": str(mode),
            "num_experts": int(num_experts),
            "top_k": int(top_k),
            "intermediate": int(intermediate),
            "oa": int(oa_dim),
            "max_rows": int(resolved_max_rows),
            "ctas_per_sm": int(ctas_per_sm),
            "csf_inline": bool(csf_inline),
            "world_size": int(world_size),
            "fuse_post_mhc": bool(fuse_post_mhc),
            "score_func": str(score_func),
            "use_pdl": bool(use_pdl),
            "two_shot_w0_min": int(two_shot_w0_min),
            "two_shot_w1_min": int(two_shot_w1_min),
            "weight_pack": str(resolved_pack),
            "steer_enabled": bool(resolved_steer_enabled),
        }
        if sm_count is not None:
            expected_meta["sm_count"] = resolve_persistent_sm_count(sm_count)
        if inbox_max_rows is not None:
            expected_meta["inbox_max_rows"] = int(inbox_max_rows)
        validate_compiled_meta(compiled, "w4a8_persistent_layer", expected_meta)

    stream = current_cuda_stream()
    require_persistent_min_compute_sms(
        compiled,
        "w4a8_persistent_layer",
        device=combined_out.device,
        stream=stream,
        sm_count=sm_count,
        owner="W4A8PersistentLayerMegakernel",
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
            _tensor_ptr(y_norm_t),
            _tensor_ptr(w_router),
            _tensor_ptr(correction_bias),
            _tensor_ptr(vision_bias_t),
            _tensor_ptr(image_mask_t, 1),
            _tensor_ptr(valid_tokens_t, 4),
            _tensor_ptr(positions_t, 8),
            _tensor_ptr(w13_rp),
            _tensor_ptr(w13_sfb),
            _tensor_ptr(w2_rp),
            _tensor_ptr(w2_sfb),
            _tensor_ptr(sh_gu_vals),
            _tensor_ptr(sh_gu_scale_mma),
            _tensor_ptr(sh_dn_vals),
            _tensor_ptr(sh_dn_scale_mma),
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
            Int32(pm_norm_is_bf16),
            Int32(pm_emit_mxfp8),
            Int32(pm_mma_tile_m_stride),
            Float32(norm_eps),
            Float32(hc_eps),
            Float32(routed_scaling_factor),
            Float32(swiglu_limit),
            Float32(eff_pm_norm_eps),
            Float32(pm_min_amax),
            stream,
        ),
    )
    return combined_out


__all__ = [
    "LAYER_HC",
    "LAYER_HIDDEN",
    "LAYER_MAX_ROWS",
    "LAYER_MIX",
    "LAYER_OAK",
    "LAYER_ROPE_DIM",
    "LAYER_SUPPORTED_INTERS",
    "LAYER_SUPPORTED_MAX_ROWS",
    "LAYER_SUPPORTED_MODES",
    "LAYER_SUPPORTED_OA",
    "W4A8PersistentLayerMegakernel",
    "allocate_persistent_layer_inbox",
    "compile_w4a8_persistent_layer",
    "default_oa_for_intermediate",
    "launch_w4a8_persistent_layer",
    "persistent_layer_inbox_nbytes",
    "persistent_layer_workspace_layout",
    "persistent_layer_workspace_nbytes",
    "resolve_layer_max_rows",
]
