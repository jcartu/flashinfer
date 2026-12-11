# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 single-launch persistent NVFP4 Tensor-Core decode MoE FFN megakernel.

Fuses the entire 4-kernel ``nvfp4_decode_tc`` decode MoE FFN pipeline into a
single persistent SM120 CuTe-DSL launch sized to ``grid_ctas <= active_sms``
at 1 CTA/SM (256 threads / 8 warps per CTA):

1. Phase 0: parallel BF16 output zeroing across all CTAs + SMEM route grouping
   on CTA 0 into <=8-token expert chunks (supporting up to 256 routed rows,
   standard contiguous experts, and indirect slab-pool slot maps).
2. Phase 1: grid-strided per-group FP4 E2M1 + UE4M3 activation quantization
   into L2-resident scratch.
3. Phase 2: grid-strided SM120 TC FC1 (``m16n8k64``) with fused ``silu``,
   ``swigluoai_uninterleave`` (configurable ``alpha``/``beta``/``limit``), or
   ungated ``relu2`` activation and inline 16-element NVFP4 intermediate
   requantization into L2-resident scratch.
4. Phase 3: warp-granularity persistent SM120 TC FC2 (``m16n8k64``) with zero
   intra-CTA synchronization and BF16x2 atomic scatter-add into ``output``.

Between phases, all resident CTAs synchronize via a self-resetting,
wraparound-safe, sense-reversing GPU-scope epoch barrier stored in the first
256 bytes of ``scratch`` (zeroed once at scratch allocation; no per-launch host
``memset`` is needed across consecutive CUDA Graph replays).

Safety & residency contract:
- ``scratch`` MUST be exclusively owned by one in-flight persistent FFN launch
  at a time (serialized launches on one stream or serialized CUDA Graph replays
  reuse ``scratch`` safely without re-zeroing; concurrent launches on distinct
  streams must use separate scratch allocations).
- All ``grid_ctas`` CTAs must be simultaneously resident on the active SM
  partition (``1 <= grid_ctas <= active_sms``, checked via
  ``require_min_compute_sms``; 256 threads/CTA at 1 CTA/SM fits within the
  65,536-register SM120 register file even at the 255 reg/thread ceiling).
  For ``grid_ctas > 1``, callers must serialize persistent launches within an
  SM partition (concurrent persistent launches on separate streams require
  disjoint SM partitions such as CUDA Green Contexts in addition to separate
  scratch buffers).
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import scatter_add_bf16x2
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u8,
    ld_global_nc_u16,
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v4_u32,
    st_global_u64,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import (
    quantize_block_fp4,
    quantize_block_fp4_fast,
    quantize_lane_fp4,
    quantize_lane_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.quant.csf_blocks import BlockStorageLayout, csf_group_bounds_nc
from b12x._lib.utils.device import (
    current_cuda_stream,
    get_active_sm_count,
    require_min_compute_sms,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import _ld_global_nc_evict_v8_u32
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    _LANES,
    _align256,
    _csf_quad_bounds_same_page_nc,
    _decode_csf_inline_sfa_bounded,
    _dtype_to_cute,
    _flat,
    _is_cuda_stream_capturing,
    _load_csf_inline_sfa,
    _pdl_launch,
    _pdl_wait,
    _sfb_addr_f8_128x4,
    _shfl_idx_u32,
    _shfl_xor_f32,
    _shfl_xor_f32_masked,
    _shfl_xor_u32_masked,
    _st_global_u8,
    _tensors_overlap_bytes,
    _transpose4x4_quad,
    _validate_nvfp4_decode_tc_expert_buffer,
    _validate_nvfp4_decode_tc_routing_dtypes,
    validate_nvfp4_decode_tc_csf_storage,
)
from b12x.moe._shared.kernels.persistent_layer._intrinsics import (
    atom_add_acq_rel_gpu_u32,
    ld_relaxed_gpu_u32,
    st_release_gpu_u32,
)

NVFP4_PERSISTENT_FFN_THREADS = 256
NVFP4_PERSISTENT_FFN_WARPS = 8
NVFP4_PERSISTENT_FFN_MAX_M = 16
NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS = 256
NVFP4_PERSISTENT_FFN_MAX_K = 16384
NVFP4_PERSISTENT_FFN_BARRIER_BYTES = 256
NVFP4_PERSISTENT_FFN_SUPPORTED_ACTIVATIONS = (
    "silu",
    "swigluoai_uninterleave",
    "relu2",
)
NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_ALPHA = 1.702
NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_BETA = 1.0
NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_LIMIT = 7.0


@dsl_user_op
def _st_relaxed_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """GPU-scope relaxed u32 store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _spin_wait_ne_gpu_u32(addr: Int64, old_epoch: Uint32, *, loc=None, ip=None) -> None:
    """Relaxed GPU-scope poll until [*addr] != old_epoch, then acquire fence."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(old_epoch).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .u32 v;
            .reg .pred p;
        L_spin_ne:
            ld.relaxed.gpu.global.u32 v, [$0];
            setp.eq.u32 p, v, $1;
            @p bra L_spin_ne;
            fence.acquire.gpu;
        }
        """,
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _normalize_persistent_ffn_activation_params(
    *,
    activation: str = "silu",
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
) -> tuple[str, float, float, float | None, bool]:
    """Validate and canonicalize activation parameters for persistent FFN."""
    if not isinstance(activation, str) or (
        activation not in NVFP4_PERSISTENT_FFN_SUPPORTED_ACTIVATIONS
    ):
        raise ValueError(
            "NVFP4 persistent FFN activation must be one of "
            f"{NVFP4_PERSISTENT_FFN_SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    if type(swiglu_clamp_after_silu) is not bool:
        raise TypeError(
            "NVFP4 persistent FFN swiglu_clamp_after_silu must be a bool, "
            f"got {type(swiglu_clamp_after_silu).__name__}"
        )
    clamp_after = swiglu_clamp_after_silu

    def _check_finite_float(name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"NVFP4 persistent FFN {name} must be a real number, "
                f"got {type(value).__name__}"
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(
                f"NVFP4 persistent FFN {name} must be finite, got {value!r}"
            )
        return fval

    if activation == "relu2":
        if swiglu_alpha is not None or swiglu_beta is not None:
            raise ValueError(
                "NVFP4 persistent FFN relu2 does not accept swiglu_alpha or swiglu_beta"
            )
        if swiglu_limit is not None:
            raise ValueError("NVFP4 persistent FFN relu2 does not accept swiglu_limit")
        if clamp_after:
            raise ValueError(
                "NVFP4 persistent FFN relu2 does not support swiglu_clamp_after_silu=True"
            )
        return ("relu2", 0.0, 0.0, None, False)

    if activation == "silu":
        if swiglu_alpha is not None or swiglu_beta is not None:
            raise ValueError(
                "NVFP4 persistent FFN silu does not accept swiglu_alpha or swiglu_beta"
            )
        norm_limit: float | None = None
        if swiglu_limit is not None:
            f_lim = _check_finite_float("swiglu_limit", swiglu_limit)
            if f_lim <= 0.0:
                raise ValueError(
                    f"NVFP4 persistent FFN swiglu_limit must be > 0, got {swiglu_limit!r}"
                )
            norm_limit = None if f_lim >= 1.0e30 else f_lim
        return ("silu", 1.0, 0.0, norm_limit, clamp_after)

    # activation == "swigluoai_uninterleave"
    if clamp_after:
        raise ValueError(
            "NVFP4 persistent FFN swigluoai_uninterleave does not support "
            "swiglu_clamp_after_silu=True"
        )
    alpha_val = (
        NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_ALPHA
        if swiglu_alpha is None
        else _check_finite_float("swiglu_alpha", swiglu_alpha)
    )
    if alpha_val <= 0.0:
        raise ValueError(
            f"NVFP4 persistent FFN swiglu_alpha must be > 0, got {swiglu_alpha!r}"
        )
    beta_val = (
        NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_BETA
        if swiglu_beta is None
        else _check_finite_float("swiglu_beta", swiglu_beta)
    )
    if swiglu_limit is None:
        limit_val: float | None = NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_LIMIT
    else:
        f_lim = _check_finite_float("swiglu_limit", swiglu_limit)
        if f_lim <= 0.0:
            raise ValueError(
                f"NVFP4 persistent FFN swiglu_limit must be > 0, got {swiglu_limit!r}"
            )
        limit_val = f_lim
    return ("swigluoai_uninterleave", alpha_val, beta_val, limit_val, False)


def _validate_persistent_ffn_geometry(
    *,
    k: int,
    inter: int,
    num_experts: int,
    w13_layout: str,
    activation: str,
) -> None:
    if (
        not _is_valid_int(k)
        or k < 256
        or k > NVFP4_PERSISTENT_FFN_MAX_K
        or k % 256 != 0
    ):
        raise ValueError(
            f"NVFP4 persistent FFN requires 256 <= k <= {NVFP4_PERSISTENT_FFN_MAX_K} "
            f"and k % 256 == 0, got k={k!r}"
        )
    if not _is_valid_int(inter) or inter < 128 or inter % 128 != 0:
        raise ValueError(
            f"NVFP4 persistent FFN requires inter >= 128 and inter % 128 == 0, "
            f"got inter={inter!r}"
        )
    if not _is_valid_int(num_experts) or num_experts < 1:
        raise ValueError(
            f"NVFP4 persistent FFN requires num_experts >= 1, got {num_experts!r}"
        )
    if activation == "relu2":
        if w13_layout != "w13":
            raise ValueError(
                f"NVFP4 persistent FFN relu2 requires w13_layout='w13', got {w13_layout!r}"
            )
    elif w13_layout not in ("w13", "w31"):
        raise ValueError(
            f"NVFP4 persistent FFN requires w13_layout in ('w13', 'w31'), got {w13_layout!r}"
        )


def nvfp4_persistent_ffn_supported(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int = 1,
    w13_layout: str = "w13",
    activation: str = "silu",
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    apply_router_weight_on_input: bool = False,
) -> bool:
    """Return True iff the invocation shape and activation are supported."""
    if apply_router_weight_on_input:
        return False
    if (
        not _is_valid_int(m)
        or not _is_valid_int(top_k)
        or m < 1
        or m > NVFP4_PERSISTENT_FFN_MAX_M
        or top_k < 1
        or m * top_k > NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS
    ):
        return False
    try:
        act_name, _, _, _, _ = _normalize_persistent_ffn_activation_params(
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        )
        _validate_persistent_ffn_geometry(
            k=k,
            inter=inter,
            num_experts=num_experts,
            w13_layout=w13_layout,
            activation=act_name,
        )
    except (TypeError, ValueError):
        return False
    return True


def nvfp4_persistent_ffn_scratch_layout(
    m: int, k: int, inter: int, top_k: int
) -> tuple[dict[str, int], int]:
    """Return 256-byte aligned byte offsets and total scratch size in bytes.

    The first 256 bytes (``barrier``) hold the self-resetting GPU-scope epoch
    barrier state (``u32[0] = barrier_count``, ``u32[1] = barrier_epoch``) and
    must be zero-initialized once via :func:`nvfp4_persistent_ffn_init_scratch`
    or allocated via :func:`nvfp4_persistent_ffn_alloc_scratch`.
    """
    if (
        not _is_valid_int(m)
        or not _is_valid_int(top_k)
        or m < 1
        or m > NVFP4_PERSISTENT_FFN_MAX_M
        or top_k < 1
        or m * top_k > NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS
    ):
        raise ValueError(
            f"NVFP4 persistent FFN scratch requires 1 <= m <= {NVFP4_PERSISTENT_FFN_MAX_M} "
            f"and 0 < m * top_k <= {NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS}, "
            f"got m={m!r}, top_k={top_k!r}"
        )
    if (
        not _is_valid_int(k)
        or k < 256
        or k > NVFP4_PERSISTENT_FFN_MAX_K
        or k % 256 != 0
    ):
        raise ValueError(
            f"NVFP4 persistent FFN scratch requires 256 <= k <= {NVFP4_PERSISTENT_FFN_MAX_K} "
            f"and k % 256 == 0, got k={k!r}"
        )
    if not _is_valid_int(inter) or inter < 128 or inter % 128 != 0:
        raise ValueError(
            f"NVFP4 persistent FFN scratch requires inter >= 128 and inter % 128 == 0, "
            f"got inter={inter!r}"
        )
    r_max = int(m) * int(top_k)
    off = 0
    layout: dict[str, int] = {}
    for name, nbytes in (
        ("barrier", NVFP4_PERSISTENT_FFN_BARRIER_BYTES),
        ("u_expert", r_max * 4),
        ("u_slot", r_max * 4),
        ("u_count", r_max * 4),
        ("u_tok", r_max * 8 * 4),
        ("u_wt", r_max * 8 * 4),
        ("u_num", 4),
        ("a_fp4", r_max * 8 * (int(k) // 2)),
        ("a_sf", r_max * 8 * (int(k) // 16)),
        ("inter_fp4", r_max * 8 * (int(inter) // 2)),
        ("inter_sf", r_max * 8 * (int(inter) // 16)),
    ):
        layout[name] = off
        off = _align256(off + nbytes)
    return layout, off


def nvfp4_persistent_ffn_scratch_nbytes(m: int, k: int, inter: int, top_k: int) -> int:
    """Return total required scratch buffer size in bytes."""
    _, total = nvfp4_persistent_ffn_scratch_layout(m, k, inter, top_k)
    return total


def nvfp4_persistent_ffn_init_scratch(scratch: torch.Tensor) -> torch.Tensor:
    """Zero-initialize the 256-byte barrier header at offset 0 of ``scratch``.

    Must be called once on newly allocated uninitialized scratch memory before
    the first persistent FFN launch.  Not needed between subsequent launches or
    CUDA Graph replays because the grid barrier resets ``count`` to 0 and
    advances ``epoch`` monotonically.
    """
    if not scratch.is_contiguous() or int(scratch.data_ptr()) % 16 != 0:
        raise ValueError(
            "NVFP4 persistent FFN scratch must be 16-byte aligned and contiguous"
        )
    if scratch.nbytes < NVFP4_PERSISTENT_FFN_BARRIER_BYTES:
        raise ValueError(
            f"NVFP4 persistent FFN scratch requires at least "
            f"{NVFP4_PERSISTENT_FFN_BARRIER_BYTES} bytes, got {scratch.nbytes}"
        )
    scratch.view(-1).view(torch.uint8)[:NVFP4_PERSISTENT_FFN_BARRIER_BYTES].zero_()
    return scratch


def nvfp4_persistent_ffn_alloc_scratch(
    m: int,
    k: int,
    inter: int,
    top_k: int,
    *,
    device: torch.device | str | int,
) -> torch.Tensor:
    """Allocate and barrier-initialize a uint8 scratch tensor for persistent FFN."""
    nbytes = nvfp4_persistent_ffn_scratch_nbytes(m, k, inter, top_k)
    scratch = torch.empty(nbytes, dtype=torch.uint8, device=device)
    return nvfp4_persistent_ffn_init_scratch(scratch)


class Nvfp4PersistentFfnKernel:
    """Single-launch persistent SM120 NVFP4 MoE FFN megakernel (M=1..16)."""

    def __init__(
        self,
        *,
        m: int,
        k: int,
        inter: int,
        top_k: int,
        num_experts: int,
        grid_ctas: int,
        activation: str = "silu",
        w13_layout: str = "w13",
        per_expert_a1: bool = True,
        per_expert_a2: bool = True,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        swiglu_limit: float | None = None,
        swiglu_clamp_after_silu: bool = False,
        fast_math: bool = False,
        use_slot_map: bool = False,
        use_pdl: bool = True,
        csf_inline_scales: bool = False,
    ):
        act_name, alpha_val, beta_val, limit_val, clamp_after = (
            _normalize_persistent_ffn_activation_params(
                activation=activation,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            )
        )
        _validate_persistent_ffn_geometry(
            k=k,
            inter=inter,
            num_experts=num_experts,
            w13_layout=w13_layout,
            activation=act_name,
        )
        if (
            not _is_valid_int(m)
            or not _is_valid_int(top_k)
            or m < 1
            or m > NVFP4_PERSISTENT_FFN_MAX_M
            or top_k < 1
            or m * top_k > NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS
        ):
            raise ValueError(
                f"NVFP4 persistent FFN requires 1 <= m <= {NVFP4_PERSISTENT_FFN_MAX_M} "
                f"and 0 < m * top_k <= {NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS}, "
                f"got m={m!r}, top_k={top_k!r}"
            )
        if not _is_valid_int(grid_ctas) or grid_ctas < 1:
            raise ValueError(
                f"NVFP4 persistent FFN requires grid_ctas >= 1, got {grid_ctas!r}"
            )

        self.m = int(m)
        self.k = int(k)
        self.inter = int(inter)
        self.top_k = int(top_k)
        self.r_max = self.m * self.top_k
        self.num_experts = int(num_experts)
        self.grid_ctas = int(grid_ctas)
        self.threads = NVFP4_PERSISTENT_FFN_THREADS
        self.warps = NVFP4_PERSISTENT_FFN_WARPS

        self.activation = act_name
        self.is_gated = act_name != "relu2"
        self.w13_layout = str(w13_layout)
        self.w1_rows = 2 * self.inter if self.is_gated else self.inter
        self.up_row_offset = (
            0 if (not self.is_gated or self.w13_layout == "w13") else self.inter
        )
        self.gt_row_offset = self.inter if self.w13_layout == "w13" else 0
        self.per_expert_a1 = bool(per_expert_a1)
        self.per_expert_a2 = bool(per_expert_a2)
        self.swiglu_alpha = float(alpha_val)
        self.swiglu_beta = float(beta_val)
        self.has_limit = limit_val is not None
        self.limit_val = float(limit_val) if limit_val is not None else 0.0
        self.clamp_after_silu = bool(clamp_after)
        self.fast_math = bool(fast_math)
        self.use_slot_map = bool(use_slot_map)
        self.use_pdl = bool(use_pdl)
        self.csf_inline_scales = bool(csf_inline_scales)

        # Phase 1 / Phase 2 / Phase 3 geometry
        self.k_blocks = self.k // 16
        self.k_block_chunks = (self.k_blocks + 255) // 256
        self.k64 = self.k // 64
        self.k_blocks256 = self.k // 256
        self.active_fc1_warps = min(self.warps, self.k_blocks256)
        self.fc1_even_k_steps = (
            self.k_blocks256 // self.warps if self.k_blocks256 % self.warps == 0 else 0
        )
        self.n_tiles_fc1 = self.inter // 16
        self.red_stride = 256 if self.is_gated else 128
        self.smem_red_elems = self.active_fc1_warps * self.red_stride

        self.i64 = self.inter // 64
        self.full_v8_steps = self.i64 // 4
        self.tail_k64 = self.i64 % 4
        self.k_tiles16 = self.k // 16

        self.w13_row_bytes = self.k // 2
        self.sfb13_atom_bytes = self.k64 * 512
        self.w2_row_bytes = self.inter // 2
        self.sfb2_atom_bytes = self.i64 * 512

        if self.csf_inline_scales:
            csf13 = BlockStorageLayout(
                self.w1_rows,
                self.k // 16,
                self.num_experts,
                "nvfp4",
                group_records=True,
            )
            self.csf13_rows = csf13.rows
            self.csf13_col_groups = csf13.column_groups
            self.csf13_code_bytes = csf13.code_bytes
            self.csf13_bases = csf13.bases
            self.csf13_codes = csf13.codes
            self.csf13_page_bases = csf13.page_bases
            self.csf13_offsets = csf13.offsets
            self.csf13_source_records = csf13.source_records
            self.csf13_pages = csf13.pages
            self.csf13_prefixes = csf13.prefixes

            csf2 = BlockStorageLayout(
                self.k,
                self.inter // 16,
                self.num_experts,
                "nvfp4",
                group_records=True,
            )
            self.csf2_rows = csf2.rows
            self.csf2_col_groups = csf2.column_groups
            self.csf2_code_bytes = csf2.code_bytes
            self.csf2_bases = csf2.bases
            self.csf2_codes = csf2.codes
            self.csf2_page_bases = csf2.page_bases
            self.csf2_offsets = csf2.offsets
            self.csf2_source_records = csf2.source_records
            self.csf2_pages = csf2.pages
            self.csf2_prefixes = csf2.prefixes
        else:
            self.csf13_rows = 0
            self.csf13_col_groups = 0
            self.csf13_code_bytes = 0
            self.csf13_bases = 0
            self.csf13_codes = 0
            self.csf13_page_bases = 0
            self.csf13_offsets = 0
            self.csf13_source_records = 0
            self.csf13_pages = 0
            self.csf13_prefixes = 0

            self.csf2_rows = 0
            self.csf2_col_groups = 0
            self.csf2_code_bytes = 0
            self.csf2_bases = 0
            self.csf2_codes = 0
            self.csf2_page_bases = 0
            self.csf2_offsets = 0
            self.csf2_source_records = 0
            self.csf2_pages = 0
            self.csf2_prefixes = 0

    def smem_bytes(self) -> int:
        """Return static shared memory footprint in bytes."""
        route_bytes = 5 * 256 * 4 if self.m > 1 else 0
        return route_bytes + self.smem_red_elems * 4

    def _smem_cls(self):
        class S:
            pass

        ann = {
            "red": cute.struct.Align[
                cute.struct.MemRange[Float32, self.smem_red_elems], 16
            ],
        }
        if self.m > 1:
            ann["eids"] = cute.struct.Align[cute.struct.MemRange[Int32, 256], 16]
            ann["wts"] = cute.struct.Align[cute.struct.MemRange[Float32, 256], 16]
            ann["leader"] = cute.struct.Align[cute.struct.MemRange[Int32, 256], 16]
            ann["u_of_r"] = cute.struct.Align[cute.struct.MemRange[Int32, 256], 16]
            ann["cnt_of_r"] = cute.struct.Align[cute.struct.MemRange[Int32, 256], 16]
        S.__annotations__ = ann
        return cute.struct(S)

    @cute.jit
    def _grid_barrier(
        self,
        barrier_count_addr: Int64,
        barrier_epoch_addr: Int64,
        tid: Int32,
    ):
        cute.arch.sync_threads()
        if cutlass.const_expr(self.grid_ctas > 1):
            if tid == Int32(0):
                old_epoch = ld_relaxed_gpu_u32(barrier_epoch_addr)
                arrived = atom_add_acq_rel_gpu_u32(barrier_count_addr, Uint32(1))
                if arrived == Uint32(self.grid_ctas - 1):
                    _st_relaxed_gpu_u32(barrier_count_addr, Uint32(0))
                    st_release_gpu_u32(barrier_epoch_addr, old_epoch + Uint32(1))
                else:
                    _spin_wait_ne_gpu_u32(barrier_epoch_addr, old_epoch)
            cute.arch.sync_threads()

    @cute.jit
    def _apply_activation(
        self, alpha: Float32, up_v: Float32, gt_v: Float32
    ) -> Float32:
        if cutlass.const_expr(self.activation == "relu2"):
            up_a = cutlass.max(alpha * up_v, Float32(0.0))
            return Float32(BFloat16(up_a * up_a))
        elif cutlass.const_expr(self.activation == "swigluoai_uninterleave"):
            gt_a = alpha * gt_v
            up_a = alpha * up_v
            if cutlass.const_expr(self.has_limit):
                lim = Float32(self.limit_val)
                gt_a = cutlass.min(gt_a, lim)
                up_a = cutlass.max(-lim, cutlass.min(up_a, lim))
            sig = cute.arch.rcp_approx(
                Float32(1.0)
                + cute.math.exp(-(Float32(self.swiglu_alpha) * gt_a), fastmath=False)
            )
            return Float32(BFloat16((gt_a * sig) * (up_a + Float32(self.swiglu_beta))))
        else:
            gt_a = alpha * gt_v
            up_a = alpha * up_v
            if cutlass.const_expr(self.has_limit and not self.clamp_after_silu):
                lim = Float32(self.limit_val)
                gt_a = cutlass.min(gt_a, lim)
                up_a = cutlass.max(-lim, cutlass.min(up_a, lim))
            sig = cute.arch.rcp_approx(
                Float32(1.0) + cute.math.exp(-gt_a, fastmath=False)
            )
            silu_gt = gt_a * sig
            if cutlass.const_expr(self.has_limit and self.clamp_after_silu):
                lim = Float32(self.limit_val)
                silu_gt = cutlass.min(silu_gt, lim)
                up_a = cutlass.max(-lim, cutlass.min(up_a, lim))
            return Float32(BFloat16(silu_gt * up_a))

    @cute.jit
    def _phase0_route_and_zero(
        self,
        bid: Int32,
        tid: Int32,
        storage,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_u32: cute.Pointer,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
        slot_map_len: Int32,
        max_slot_count: Int32,
    ):
        # All CTAs cooperate on grid-strided BF16 output zeroing (2 BF16 per u32).
        total_out_u32 = runtime_m * Int32(self.k // 2)
        grid_threads = Int32(self.grid_ctas * self.threads)
        idx = bid * Int32(self.threads) + tid
        out_t = _flat(out_u32)
        while idx < total_out_u32:
            out_t[Int64(idx)] = Uint32(0)
            idx += grid_threads

        # CTA 0 groups routed rows into <=8-token expert chunks.
        if bid == Int32(0):
            ids_t = _flat(topk_ids)
            wts_t = _flat(topk_weights)
            ac_t = _flat(active_count_ptr)
            ae_t = _flat(active_expert_ids)
            smap_t = _flat(slot_map)
            ue_t = _flat(u_expert)
            us_t = _flat(u_slot)
            uc_t = _flat(u_count)
            ut_t = _flat(u_tok)
            uw_t = _flat(u_wt)
            un_t = _flat(u_num)

            if cutlass.const_expr(self.use_slot_map):
                raw_ac = Int32(ac_t[Int64(0)])
                ac_pos = raw_ac if raw_ac > Int32(0) else Int32(0)
                id_limit = ac_pos if ac_pos < slot_map_len else slot_map_len
            else:
                id_limit = Int32(self.num_experts)

            if cutlass.const_expr(self.m == 1):
                if tid < runtime_routed_rows:
                    raw_id = Int64(ids_t[Int64(tid)])
                    wt = Float32(wts_t[Int64(tid)])
                    in_range = (
                        raw_id >= Int64(0)
                        and raw_id < Int64(id_limit)
                        and wt != Float32(0.0)
                    )
                    loc_or_eid = Int32(raw_id) if in_range else Int32(-1)
                    resolved_eid = Int32(0)
                    resolved_slot = Int32(0)
                    valid = in_range
                    if in_range:
                        if cutlass.const_expr(self.use_slot_map):
                            resolved_eid = Int32(ae_t[Int64(loc_or_eid)])
                            resolved_slot = Int32(smap_t[Int64(loc_or_eid)])
                            valid = (
                                resolved_eid >= Int32(0)
                                and resolved_eid < Int32(self.num_experts)
                                and resolved_slot >= Int32(0)
                                and resolved_slot < max_slot_count
                            )
                        else:
                            resolved_eid = loc_or_eid
                            resolved_slot = loc_or_eid
                    if valid:
                        ue_t[Int64(tid)] = resolved_eid
                        us_t[Int64(tid)] = resolved_slot
                        uc_t[Int64(tid)] = Int32(1)
                        ut_t[Int64(tid * Int32(8))] = Int32(0)
                        uw_t[Int64(tid * Int32(8))] = wt
                    else:
                        ue_t[Int64(tid)] = Int32(0)
                        us_t[Int64(tid)] = Int32(0)
                        uc_t[Int64(tid)] = Int32(0)
                        ut_t[Int64(tid * Int32(8))] = Int32(0)
                        uw_t[Int64(tid * Int32(8))] = Float32(0.0)
                if tid == Int32(0):
                    un_t[Int64(0)] = runtime_routed_rows
            else:
                s_eids = storage.eids.get_tensor(cute.make_layout((256,)))
                s_wts = storage.wts.get_tensor(cute.make_layout((256,)))
                s_leader = storage.leader.get_tensor(cute.make_layout((256,)))
                s_u = storage.u_of_r.get_tensor(cute.make_layout((256,)))
                s_cnt = storage.cnt_of_r.get_tensor(cute.make_layout((256,)))

                if tid < runtime_routed_rows:
                    raw_id = Int64(ids_t[Int64(tid)])
                    wt = Float32(wts_t[Int64(tid)])
                    in_range = (
                        raw_id >= Int64(0)
                        and raw_id < Int64(id_limit)
                        and wt != Float32(0.0)
                    )
                    loc_or_eid = Int32(raw_id) if in_range else Int32(-1)
                    valid = in_range
                    if in_range:
                        if cutlass.const_expr(self.use_slot_map):
                            r_eid = Int32(ae_t[Int64(loc_or_eid)])
                            r_slot = Int32(smap_t[Int64(loc_or_eid)])
                            valid = (
                                r_eid >= Int32(0)
                                and r_eid < Int32(self.num_experts)
                                and r_slot >= Int32(0)
                                and r_slot < max_slot_count
                            )
                    s_eids[tid] = loc_or_eid if valid else Int32(-1)
                    s_wts[tid] = wt if valid else Float32(0.0)
                cute.arch.sync_threads()

                my_leader = Int32(-1)
                my_pos_in_chunk = Int32(0)
                my_chunk_cnt = Int32(0)
                if tid < runtime_routed_rows:
                    my_e = s_eids[tid]
                    if my_e >= Int32(0):
                        seen_before = Int32(0)
                        my_tot = Int32(0)
                        j = Int32(0)
                        while j < runtime_routed_rows:
                            if s_eids[j] == my_e:
                                if j < tid:
                                    if (seen_before & Int32(7)) == Int32(0):
                                        my_leader = j
                                    seen_before += Int32(1)
                                my_tot += Int32(1)
                            j += Int32(1)
                        my_pos_in_chunk = seen_before & Int32(7)
                        if my_pos_in_chunk == Int32(0):
                            my_leader = tid
                            rem = my_tot - seen_before
                            my_chunk_cnt = rem if rem < Int32(8) else Int32(8)
                    s_leader[tid] = my_leader
                    s_cnt[tid] = my_chunk_cnt
                cute.arch.sync_threads()

                if tid == Int32(0):
                    num_u = Int32(0)
                    r = Int32(0)
                    while r < runtime_routed_rows:
                        if s_leader[r] == r:
                            s_u[r] = num_u
                            num_u += Int32(1)
                        else:
                            s_u[r] = Int32(-1)
                        r += Int32(1)
                    un_t[Int64(0)] = num_u
                cute.arch.sync_threads()

                if tid < runtime_routed_rows:
                    if my_leader >= Int32(0):
                        u = s_u[my_leader]
                        if my_leader == tid:
                            loc_or_eid = s_eids[tid]
                            if cutlass.const_expr(self.use_slot_map):
                                ue_t[Int64(u)] = Int32(ae_t[Int64(loc_or_eid)])
                                us_t[Int64(u)] = Int32(smap_t[Int64(loc_or_eid)])
                            else:
                                ue_t[Int64(u)] = loc_or_eid
                                us_t[Int64(u)] = loc_or_eid
                            uc_t[Int64(u)] = s_cnt[tid]
                        ut_t[Int64(u * Int32(8) + my_pos_in_chunk)] = tid // Int32(
                            self.top_k
                        )
                        uw_t[Int64(u * Int32(8) + my_pos_in_chunk)] = s_wts[tid]

    @cute.jit
    def _phase1_quant_a(
        self,
        bid: Int32,
        tid: Int32,
        num_u: Int32,
        x_bf16: cute.Pointer,
        a1_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        a_fp4: cute.Pointer,
        a_sf_u8: cute.Pointer,
    ):
        total_tasks = num_u * Int32(self.k_block_chunks)
        x_base = Int64(x_bf16.toint())
        a_base = Int64(a_fp4.toint())
        sf_base = Int64(a_sf_u8.toint())
        ut_t = _flat(u_tok)
        uc_t = _flat(u_count)
        ue_t = _flat(u_expert)
        gs_t = _flat(a1_gscale)

        task = bid
        while task < total_tasks:
            u = task // Int32(self.k_block_chunks)
            k_chunk = task - u * Int32(self.k_block_chunks)
            k_blk = k_chunk * Int32(self.threads) + tid
            if k_blk < Int32(self.k_blocks):
                cnt = Int32(uc_t[Int64(u)])
                if cnt > Int32(0):
                    eid = (
                        Int32(ue_t[Int64(u)])
                        if cutlass.const_expr(self.per_expert_a1)
                        else Int32(0)
                    )
                    gs = Float32(gs_t[Int64(eid)])
                    j = Int32(0)
                    while j < cnt:
                        tok = Int32(ut_t[Int64(u * Int32(8) + j)])
                        px = x_base + (
                            Int64(tok) * Int64(self.k) + Int64(k_blk * Int32(16))
                        ) * Int64(2)
                        w0, w1, w2, w3 = ld_global_v4_u32(px)
                        w4, w5, w6, w7 = ld_global_v4_u32(px + Int64(16))
                        ws = (w0, w1, w2, w3, w4, w5, w6, w7)
                        vals = cute.make_rmem_tensor((16,), Float32)
                        amax = Float32(0.0)
                        for i in cutlass.range_constexpr(8):
                            v0, v1 = bfloat2_to_float2_scaled(ws[i], Float32(1.0))
                            vals[2 * i] = v0
                            vals[2 * i + 1] = v1
                            a0 = fabs_f32(v0)
                            a1 = fabs_f32(v1)
                            if a0 > amax:
                                amax = a0
                            if a1 > amax:
                                amax = a1
                        if cutlass.const_expr(self.fast_math):
                            packed64, scale_b = quantize_block_fp4_fast(vals, amax, gs)
                        else:
                            packed64, scale_b = quantize_block_fp4(vals, amax, gs)
                        dst_idx = Int64(u * Int32(8) + j) * Int64(
                            self.k_blocks
                        ) + Int64(k_blk)
                        st_global_u64(a_base + dst_idx * Int64(8), packed64)
                        _st_global_u8(sf_base + dst_idx, scale_b)
                        j += Int32(1)
            task += Int32(self.grid_ctas)

    @cute.jit
    def _fc1_k256_step(
        self,
        step: Int32,
        c: Int32,
        lane: Int32,
        tok_valid,
        eid: Int32,
        slot: Int32,
        w_slot_base: Int64,
        sfb_base: Int64,
        sfb13_expert_stride: Int64,
        sfb_atom: Int64,
        a_row_addr: Int64,
        asf_row_addr: Int64,
        up_r0: Int32,
        up_r1: Int32,
        gt_r0: Int32,
        gt_r1: Int32,
        sf_up_n: Int32,
        sf_gt_n: Int32,
        csf_val_off: Int64,
        csf_up_rg: Int32,
        csf_gt_rg: Int32,
        csf_up_sub: Int32,
        csf_gt_sub: Int32,
        csf_tile_in_128: Int32,
        csf_up_base_u32: Uint32,
        csf_gt_base_u32: Uint32,
        csf_up_code_row: Int64,
        csf_gt_code_row: Int64,
        u0: Float32,
        u1: Float32,
        u2: Float32,
        u3: Float32,
        g0: Float32,
        g1: Float32,
        g2: Float32,
        g3: Float32,
    ):
        k64_base = step * Int32(4)
        k_byte = Int64(k64_base * Int32(32) + c * Int32(32))
        wu0 = _ld_global_nc_evict_v8_u32(
            w_slot_base + Int64(up_r0) * Int64(self.w13_row_bytes) + k_byte
        )
        wu1 = _ld_global_nc_evict_v8_u32(
            w_slot_base + Int64(up_r1) * Int64(self.w13_row_bytes) + k_byte
        )
        if cutlass.const_expr(self.is_gated):
            wg0 = _ld_global_nc_evict_v8_u32(
                w_slot_base + Int64(gt_r0) * Int64(self.w13_row_bytes) + k_byte
            )
            wg1 = _ld_global_nc_evict_v8_u32(
                w_slot_base + Int64(gt_r1) * Int64(self.w13_row_bytes) + k_byte
            )
        if cutlass.const_expr(self.csf_inline_scales):
            up_code_step = csf_up_code_row + Int64(k64_base) * Int64(256)
            up_codes = (
                ld_global_nc_u16(up_code_step).to(Uint32),
                ld_global_nc_u16(up_code_step + Int64(256)).to(Uint32),
                ld_global_nc_u16(up_code_step + Int64(512)).to(Uint32),
                ld_global_nc_u16(up_code_step + Int64(768)).to(Uint32),
            )
            if cutlass.const_expr(self.is_gated):
                gt_code_step = csf_gt_code_row + Int64(k64_base) * Int64(256)
                gt_codes = (
                    ld_global_nc_u16(gt_code_step).to(Uint32),
                    ld_global_nc_u16(gt_code_step + Int64(256)).to(Uint32),
                    ld_global_nc_u16(gt_code_step + Int64(512)).to(Uint32),
                    ld_global_nc_u16(gt_code_step + Int64(768)).to(Uint32),
                )
        ua0 = _transpose4x4_quad(wu0[0], wu0[1], wu0[2], wu0[3], c)
        ua2 = _transpose4x4_quad(wu0[4], wu0[5], wu0[6], wu0[7], c)
        ua1 = _transpose4x4_quad(wu1[0], wu1[1], wu1[2], wu1[3], c)
        ua3 = _transpose4x4_quad(wu1[4], wu1[5], wu1[6], wu1[7], c)
        if cutlass.const_expr(self.is_gated):
            ga0 = _transpose4x4_quad(wg0[0], wg0[1], wg0[2], wg0[3], c)
            ga2 = _transpose4x4_quad(wg0[4], wg0[5], wg0[6], wg0[7], c)
            ga1 = _transpose4x4_quad(wg1[0], wg1[1], wg1[2], wg1[3], c)
            ga3 = _transpose4x4_quad(wg1[4], wg1[5], wg1[6], wg1[7], c)

        if cutlass.const_expr(self.csf_inline_scales):
            up_grp0 = csf_up_rg * Int32(self.csf13_col_groups) + k64_base
            up_bounds = _csf_quad_bounds_same_page_nc(
                sfb_base,
                eid,
                up_grp0,
                page_bases_off=self.csf13_page_bases,
                offsets_off=self.csf13_offsets,
                pages=self.csf13_pages,
                prefixes=self.csf13_prefixes,
            )
            if cutlass.const_expr(self.is_gated):
                gt_grp0 = csf_gt_rg * Int32(self.csf13_col_groups) + k64_base
                gt_bounds = _csf_quad_bounds_same_page_nc(
                    sfb_base,
                    eid,
                    gt_grp0,
                    page_bases_off=self.csf13_page_bases,
                    offsets_off=self.csf13_offsets,
                    pages=self.csf13_pages,
                    prefixes=self.csf13_prefixes,
                )

        for s in cutlass.range_constexpr(4):
            ks = k64_base + Int32(s)
            b0 = Uint32(0)
            b1 = Uint32(0)
            sfb = Uint32(0)
            if tok_valid:
                b_off = Int64(ks * Int32(32) + c * Int32(4))
                b0 = ld_global_u32(a_row_addr + b_off)
                b1 = ld_global_u32(a_row_addr + b_off + Int64(16))
                sfb = ld_global_u32(asf_row_addr + Int64(ks * Int32(4)))
            if cutlass.const_expr(self.csf_inline_scales):
                sfa_up = _decode_csf_inline_sfa_bounded(
                    sfb_base,
                    up_codes[s],
                    csf_up_base_u32,
                    csf_val_off,
                    up_bounds[s],
                    up_bounds[s + 1],
                    csf_up_sub,
                    csf_tile_in_128,
                    lane,
                    source_records_off=self.csf13_source_records,
                )
            else:
                sfa_up = ld_global_nc_u32(
                    _sfb_addr_f8_128x4(
                        sfb_base,
                        slot,
                        sfb13_expert_stride,
                        sfb_atom,
                        sf_up_n,
                        ks,
                    )
                )
            u0, u1, u2, u3 = nvfp4_mma_m16n8k64_f32_e2m1(
                u0,
                u1,
                u2,
                u3,
                ua0[s],
                ua1[s],
                ua2[s],
                ua3[s],
                b0,
                b1,
                sfa_up,
                sfb,
            )
            if cutlass.const_expr(self.is_gated):
                if cutlass.const_expr(self.csf_inline_scales):
                    sfa_gt = _decode_csf_inline_sfa_bounded(
                        sfb_base,
                        gt_codes[s],
                        csf_gt_base_u32,
                        csf_val_off,
                        gt_bounds[s],
                        gt_bounds[s + 1],
                        csf_gt_sub,
                        csf_tile_in_128,
                        lane,
                        source_records_off=self.csf13_source_records,
                    )
                else:
                    sfa_gt = ld_global_nc_u32(
                        _sfb_addr_f8_128x4(
                            sfb_base,
                            slot,
                            sfb13_expert_stride,
                            sfb_atom,
                            sf_gt_n,
                            ks,
                        )
                    )
                g0, g1, g2, g3 = nvfp4_mma_m16n8k64_f32_e2m1(
                    g0,
                    g1,
                    g2,
                    g3,
                    ga0[s],
                    ga1[s],
                    ga2[s],
                    ga3[s],
                    b0,
                    b1,
                    sfa_gt,
                    sfb,
                )
        return u0, u1, u2, u3, g0, g1, g2, g3

    @cute.jit
    def _phase2_fc1_act_quant(
        self,
        bid: Int32,
        tid: Int32,
        num_u: Int32,
        smem_red,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        g1_alphas: cute.Pointer,
        a2_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        inter_fp4: cute.Pointer,
        inter_sf_u8: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
    ):
        warp = tid // Int32(_LANES)
        lane = tid % Int32(_LANES)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        sfb_atom = Int64(self.sfb13_atom_bytes)
        sfb_base = Int64(sfb13.toint()) + sfb13_base_off
        w13_root = Int64(w13.toint()) + w13_base_off
        a_root = Int64(a_fp4_u32.toint())
        asf_root = Int64(a_sf_u32.toint())
        inter_fp4_root = Int64(inter_fp4.toint())
        inter_sf_root = Int64(inter_sf_u8.toint())
        uc_t = _flat(u_count)
        ue_t = _flat(u_expert)
        us_t = _flat(u_slot)
        g1_t = _flat(g1_alphas)
        a2_t = _flat(a2_gscale)

        csf_val_off = Int64(0)
        if cutlass.const_expr(self.csf_inline_scales):
            csf_val_off = ld_global_nc_u64(sfb_base).to(Int64)

        total_tiles = num_u * Int32(self.n_tiles_fc1)
        tile = bid
        while tile < total_tiles:
            u = tile // Int32(self.n_tiles_fc1)
            n_tile = tile - u * Int32(self.n_tiles_fc1)
            cnt = Int32(uc_t[Int64(u)])
            if cnt > Int32(0):
                eid = Int32(ue_t[Int64(u)])
                slot = Int32(us_t[Int64(u)])
                w_slot_base = w13_root + Int64(slot) * w13_expert_stride
                a_base = a_root + Int64(u * Int32(8)) * Int64(self.k // 2)
                asf_base = asf_root + Int64(u * Int32(8)) * Int64(self.k64 * 4)
                tok_valid = q < cnt
                a_row_addr = a_base + Int64(q) * Int64(self.k // 2)
                asf_row_addr = asf_base + Int64(q) * Int64(self.k64 * 4)

                ch_base = n_tile * Int32(16)
                up_r0 = Int32(self.up_row_offset) + ch_base + q
                up_r1 = up_r0 + Int32(8)
                gt_r0 = Int32(self.gt_row_offset) + ch_base + q
                gt_r1 = gt_r0 + Int32(8)
                sf_up_n = (
                    Int32(self.up_row_offset) + ch_base + q + Int32(8) * (c & Int32(1))
                )
                sf_gt_n = (
                    Int32(self.gt_row_offset) + ch_base + q + Int32(8) * (c & Int32(1))
                )

                csf_up_rg = Int32(0)
                csf_gt_rg = Int32(0)
                csf_up_sub = Int32(0)
                csf_gt_sub = Int32(0)
                csf_tile_in_128 = Int32(0)
                csf_up_base_u32 = Uint32(0)
                csf_gt_base_u32 = Uint32(0)
                csf_up_code_row = Int64(0)
                csf_gt_code_row = Int64(0)
                if cutlass.const_expr(self.csf_inline_scales):
                    csf_up_rg = sf_up_n >> Int32(7)
                    csf_up_sub = sf_up_n & Int32(127)
                    csf_tile_in_128 = (ch_base & Int32(127)) >> Int32(4)
                    up_lane32 = csf_up_sub & Int32(31)
                    up_quarter = csf_up_sub >> Int32(5)
                    eid_bases_base = (
                        sfb_base
                        + Int64(self.csf13_bases)
                        + Int64(eid) * Int64(self.csf13_rows)
                    )
                    csf_up_base_u32 = ld_global_nc_u8(
                        eid_bases_base
                        + Int64(
                            csf_up_rg * Int32(128) + up_lane32 * Int32(4) + up_quarter
                        )
                    ).to(Uint32) * Uint32(0x01010101)
                    eid_codes_base = (
                        sfb_base
                        + Int64(self.csf13_codes)
                        + Int64(eid) * Int64(self.csf13_code_bytes)
                    )
                    csf_up_code_row = (
                        eid_codes_base
                        + Int64(csf_up_rg * Int32(self.csf13_col_groups)) * Int64(256)
                        + Int64(up_lane32 * Int32(8) + up_quarter * Int32(2))
                    )
                    if cutlass.const_expr(self.is_gated):
                        csf_gt_rg = sf_gt_n >> Int32(7)
                        csf_gt_sub = sf_gt_n & Int32(127)
                        gt_lane32 = csf_gt_sub & Int32(31)
                        gt_quarter = csf_gt_sub >> Int32(5)
                        csf_gt_base_u32 = ld_global_nc_u8(
                            eid_bases_base
                            + Int64(
                                csf_gt_rg * Int32(128)
                                + gt_lane32 * Int32(4)
                                + gt_quarter
                            )
                        ).to(Uint32) * Uint32(0x01010101)
                        csf_gt_code_row = (
                            eid_codes_base
                            + Int64(csf_gt_rg * Int32(self.csf13_col_groups))
                            * Int64(256)
                            + Int64(gt_lane32 * Int32(8) + gt_quarter * Int32(2))
                        )

                u0 = Float32(0.0)
                u1 = Float32(0.0)
                u2 = Float32(0.0)
                u3 = Float32(0.0)
                g0 = Float32(0.0)
                g1 = Float32(0.0)
                g2 = Float32(0.0)
                g3 = Float32(0.0)

                if cutlass.const_expr(self.fc1_even_k_steps > 0):
                    for local_step in cutlass.range_constexpr(self.fc1_even_k_steps):
                        step = warp * Int32(self.fc1_even_k_steps) + Int32(local_step)
                        u0, u1, u2, u3, g0, g1, g2, g3 = self._fc1_k256_step(
                            step,
                            c,
                            lane,
                            tok_valid,
                            eid,
                            slot,
                            w_slot_base,
                            sfb_base,
                            sfb13_expert_stride,
                            sfb_atom,
                            a_row_addr,
                            asf_row_addr,
                            up_r0,
                            up_r1,
                            gt_r0,
                            gt_r1,
                            sf_up_n,
                            sf_gt_n,
                            csf_val_off,
                            csf_up_rg,
                            csf_gt_rg,
                            csf_up_sub,
                            csf_gt_sub,
                            csf_tile_in_128,
                            csf_up_base_u32,
                            csf_gt_base_u32,
                            csf_up_code_row,
                            csf_gt_code_row,
                            u0,
                            u1,
                            u2,
                            u3,
                            g0,
                            g1,
                            g2,
                            g3,
                        )
                else:
                    step = warp
                    while step < Int32(self.k_blocks256):
                        u0, u1, u2, u3, g0, g1, g2, g3 = self._fc1_k256_step(
                            step,
                            c,
                            lane,
                            tok_valid,
                            eid,
                            slot,
                            w_slot_base,
                            sfb_base,
                            sfb13_expert_stride,
                            sfb_atom,
                            a_row_addr,
                            asf_row_addr,
                            up_r0,
                            up_r1,
                            gt_r0,
                            gt_r1,
                            sf_up_n,
                            sf_gt_n,
                            csf_val_off,
                            csf_up_rg,
                            csf_gt_rg,
                            csf_up_sub,
                            csf_gt_sub,
                            csf_tile_in_128,
                            csf_up_base_u32,
                            csf_gt_base_u32,
                            csf_up_code_row,
                            csf_gt_code_row,
                            u0,
                            u1,
                            u2,
                            u3,
                            g0,
                            g1,
                            g2,
                            g3,
                        )
                        step += Int32(self.warps)

                if warp < Int32(self.active_fc1_warps):
                    m0 = c * Int32(2)
                    m1 = m0 + Int32(1)
                    wb = warp * Int32(self.red_stride)
                    smem_red[wb + m0 * Int32(16) + q] = u0
                    smem_red[wb + m1 * Int32(16) + q] = u1
                    smem_red[wb + m0 * Int32(16) + q + Int32(8)] = u2
                    smem_red[wb + m1 * Int32(16) + q + Int32(8)] = u3
                    if cutlass.const_expr(self.is_gated):
                        smem_red[wb + Int32(128) + m0 * Int32(16) + q] = g0
                        smem_red[wb + Int32(128) + m1 * Int32(16) + q] = g1
                        smem_red[wb + Int32(128) + m0 * Int32(16) + q + Int32(8)] = g2
                        smem_red[wb + Int32(128) + m1 * Int32(16) + q + Int32(8)] = g3
                cute.arch.sync_threads()

                # Half-warp parallel epilogue: 16 threads per token x up to 8 tokens.
                tok_idx = tid >> Int32(4)
                ch_idx = tid & Int32(15)
                half_mask = Uint32(0x0000FFFF) << Uint32(lane & Int32(16))
                if tok_idx < cnt:
                    alpha = Float32(g1_t[Int64(eid)])
                    a2_idx = eid if cutlass.const_expr(self.per_expert_a2) else Int32(0)
                    a2_gs = Float32(a2_t[Int64(a2_idx)])
                    up_v = Float32(0.0)
                    gt_v = Float32(0.0)
                    for ww in cutlass.range_constexpr(self.active_fc1_warps):
                        off = Int32(ww * self.red_stride) + tok_idx * Int32(16) + ch_idx
                        up_v += smem_red[off]
                        if cutlass.const_expr(self.is_gated):
                            gt_v += smem_red[off + Int32(128)]
                    act = self._apply_activation(alpha, up_v, gt_v)
                    amax = fabs_f32(act)
                    for shift in cutlass.range_constexpr(4):
                        other = _shfl_xor_f32_masked(amax, 8 >> shift, half_mask)
                        if other > amax:
                            amax = other
                    if cutlass.const_expr(self.fast_math):
                        nib, scale_b = quantize_lane_fp4_fast(act, amax, a2_gs)
                    else:
                        nib, scale_b = quantize_lane_fp4(act, amax, a2_gs)
                    word = nib << Uint32((ch_idx & Int32(7)) * Int32(4))
                    word = word | _shfl_xor_u32_masked(word, 1, half_mask)
                    word = word | _shfl_xor_u32_masked(word, 2, half_mask)
                    word = word | _shfl_xor_u32_masked(word, 4, half_mask)
                    word_hi = _shfl_xor_u32_masked(word, 8, half_mask)
                    if ch_idx == Int32(0):
                        packed64 = (Uint64(word_hi) << Uint64(32)) | Uint64(word)
                        dst = Int64(u * Int32(8) + tok_idx) * Int64(
                            self.n_tiles_fc1
                        ) + Int64(n_tile)
                        st_global_u64(inter_fp4_root + dst * Int64(8), packed64)
                        _st_global_u8(inter_sf_root + dst, scale_b)

                # Prevent warps 4..7 from overwriting smem_red on the next tile
                # while warps 0..3 finish reading smem_red in the epilogue.
                cute.arch.sync_threads()
            tile += Int32(self.grid_ctas)

    @cute.jit
    def _phase3_fc2_scatter(
        self,
        bid: Int32,
        tid: Int32,
        num_u: Int32,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g2_alphas: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        out_bf16: cute.Pointer,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
    ):
        warp = tid // Int32(_LANES)
        lane = tid % Int32(_LANES)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        sfb_atom = Int64(self.sfb2_atom_bytes)
        w2_root = Int64(w2.toint()) + w2_base_off
        sfb_base = Int64(sfb2.toint()) + sfb2_base_off
        inter_fp4_root = Int64(inter_fp4_u32.toint())
        inter_sf_root = Int64(inter_sf_u32.toint())
        out_base = Int64(out_bf16.toint())
        uc_t = _flat(u_count)
        ue_t = _flat(u_expert)
        us_t = _flat(u_slot)
        ut_t = _flat(u_tok)
        uw_t = _flat(u_wt)
        g2_t = _flat(g2_alphas)

        csf_val_off = Int64(0)
        if cutlass.const_expr(self.csf_inline_scales):
            csf_val_off = ld_global_nc_u64(sfb_base).to(Int64)

        total_wtasks = num_u * Int32(self.k_tiles16)
        grid_warps = Int32(self.grid_ctas * self.warps)
        wtask = bid * Int32(self.warps) + warp
        while wtask < total_wtasks:
            u = wtask // Int32(self.k_tiles16)
            k_tile16 = wtask - u * Int32(self.k_tiles16)
            cnt = Int32(uc_t[Int64(u)])
            if cnt > Int32(0):
                eid = Int32(ue_t[Int64(u)])
                slot = Int32(us_t[Int64(u)])
                w_slot_base = w2_root + Int64(slot) * w2_expert_stride
                a_base = inter_fp4_root + Int64(u * Int32(8)) * Int64(self.inter // 2)
                asf_base = inter_sf_root + Int64(u * Int32(8)) * Int64(self.i64 * 4)
                row_base = k_tile16 * Int32(16)
                r0 = row_base + q
                r1 = r0 + Int32(8)
                r0_addr = w_slot_base + Int64(r0) * Int64(self.w2_row_bytes)
                r1_addr = w_slot_base + Int64(r1) * Int64(self.w2_row_bytes)
                sf_n = row_base + q + Int32(8) * (c & Int32(1))
                tok_valid = q < cnt
                a_row_addr = a_base + Int64(q) * Int64(self.inter // 2)
                asf_row_addr = asf_base + Int64(q) * Int64(self.i64 * 4)

                csf_rg = Int32(0)
                csf_sub = Int32(0)
                csf_tile_in_128 = Int32(0)
                csf_base_u32 = Uint32(0)
                csf_code_row = Int64(0)
                if cutlass.const_expr(self.csf_inline_scales):
                    csf_rg = row_base >> Int32(7)
                    csf_sub = sf_n & Int32(127)
                    csf_tile_in_128 = (row_base & Int32(127)) >> Int32(4)
                    w2_lane32 = csf_sub & Int32(31)
                    w2_quarter = csf_sub >> Int32(5)
                    csf_base_u32 = ld_global_nc_u8(
                        sfb_base
                        + Int64(self.csf2_bases)
                        + Int64(eid) * Int64(self.csf2_rows)
                        + Int64(csf_rg * Int32(128) + w2_lane32 * Int32(4) + w2_quarter)
                    ).to(Uint32) * Uint32(0x01010101)
                    csf_code_row = (
                        sfb_base
                        + Int64(self.csf2_codes)
                        + Int64(eid) * Int64(self.csf2_code_bytes)
                        + Int64(csf_rg * Int32(self.csf2_col_groups)) * Int64(256)
                        + Int64(w2_lane32 * Int32(8) + w2_quarter * Int32(2))
                    )

                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)

                if cutlass.const_expr(self.full_v8_steps > 0):
                    for step in cutlass.range_constexpr(self.full_v8_steps):
                        k64_base = Int32(step * 4)
                        k_byte = Int64(k64_base * Int32(32) + c * Int32(32))
                        w0 = _ld_global_nc_evict_v8_u32(r0_addr + k_byte)
                        w1 = _ld_global_nc_evict_v8_u32(r1_addr + k_byte)
                        if cutlass.const_expr(self.csf_inline_scales):
                            code_step = csf_code_row + Int64(k64_base) * Int64(256)
                            w2_codes = (
                                ld_global_nc_u16(code_step).to(Uint32),
                                ld_global_nc_u16(code_step + Int64(256)).to(Uint32),
                                ld_global_nc_u16(code_step + Int64(512)).to(Uint32),
                                ld_global_nc_u16(code_step + Int64(768)).to(Uint32),
                            )
                        a0 = _transpose4x4_quad(w0[0], w0[1], w0[2], w0[3], c)
                        a2 = _transpose4x4_quad(w0[4], w0[5], w0[6], w0[7], c)
                        a1 = _transpose4x4_quad(w1[0], w1[1], w1[2], w1[3], c)
                        a3 = _transpose4x4_quad(w1[4], w1[5], w1[6], w1[7], c)
                        if cutlass.const_expr(
                            self.csf_inline_scales and self.csf2_col_groups % 4 == 0
                        ):
                            grp0 = csf_rg * Int32(self.csf2_col_groups) + k64_base
                            w2_bounds = _csf_quad_bounds_same_page_nc(
                                sfb_base,
                                eid,
                                grp0,
                                page_bases_off=self.csf2_page_bases,
                                offsets_off=self.csf2_offsets,
                                pages=self.csf2_pages,
                                prefixes=self.csf2_prefixes,
                            )
                        for s in cutlass.range_constexpr(4):
                            ks = k64_base + Int32(s)
                            b0 = Uint32(0)
                            b1 = Uint32(0)
                            sfb = Uint32(0)
                            if tok_valid:
                                b_off = Int64(ks * Int32(32) + c * Int32(4))
                                b0 = ld_global_u32(a_row_addr + b_off)
                                b1 = ld_global_u32(a_row_addr + b_off + Int64(16))
                                sfb = ld_global_u32(asf_row_addr + Int64(ks * Int32(4)))
                            if cutlass.const_expr(self.csf_inline_scales):
                                if cutlass.const_expr(self.csf2_col_groups % 4 == 0):
                                    sfa = _decode_csf_inline_sfa_bounded(
                                        sfb_base,
                                        w2_codes[s],
                                        csf_base_u32,
                                        csf_val_off,
                                        w2_bounds[s],
                                        w2_bounds[s + 1],
                                        csf_sub,
                                        csf_tile_in_128,
                                        lane,
                                        source_records_off=self.csf2_source_records,
                                    )
                                else:
                                    grp = csf_rg * Int32(self.csf2_col_groups) + ks
                                    f_s, e_s = csf_group_bounds_nc(
                                        sfb_base,
                                        eid,
                                        grp,
                                        page_bases_off=self.csf2_page_bases,
                                        offsets_off=self.csf2_offsets,
                                        pages=self.csf2_pages,
                                        prefixes=self.csf2_prefixes,
                                    )
                                    sfa = _decode_csf_inline_sfa_bounded(
                                        sfb_base,
                                        w2_codes[s],
                                        csf_base_u32,
                                        csf_val_off,
                                        f_s,
                                        e_s,
                                        csf_sub,
                                        csf_tile_in_128,
                                        lane,
                                        source_records_off=self.csf2_source_records,
                                    )
                            else:
                                sfa = ld_global_nc_u32(
                                    _sfb_addr_f8_128x4(
                                        sfb_base,
                                        slot,
                                        sfb2_expert_stride,
                                        sfb_atom,
                                        sf_n,
                                        ks,
                                    )
                                )
                            d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                                d0,
                                d1,
                                d2,
                                d3,
                                a0[s],
                                a1[s],
                                a2[s],
                                a3[s],
                                b0,
                                b1,
                                sfa,
                                sfb,
                            )

                if cutlass.const_expr(self.tail_k64 == 2):
                    k64_base = Int32(self.full_v8_steps * 4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(16))
                    tw0 = ld_global_nc_v4_u32(r0_addr + k_byte)
                    tw1 = ld_global_nc_v4_u32(r1_addr + k_byte)
                    for s in cutlass.range_constexpr(2):
                        ks = k64_base + Int32(s)
                        src_lo = (q << Int32(2)) | Int32(2 * s)
                        src_hi = (q << Int32(2)) | Int32(2 * s + 1)
                        p0_0 = _shfl_idx_u32(tw0[0], src_lo)
                        p0_1 = _shfl_idx_u32(tw0[1], src_lo)
                        p0_2 = _shfl_idx_u32(tw0[2], src_lo)
                        p0_3 = _shfl_idx_u32(tw0[3], src_lo)
                        p2_0 = _shfl_idx_u32(tw0[0], src_hi)
                        p2_1 = _shfl_idx_u32(tw0[1], src_hi)
                        p2_2 = _shfl_idx_u32(tw0[2], src_hi)
                        p2_3 = _shfl_idx_u32(tw0[3], src_hi)
                        p1_0 = _shfl_idx_u32(tw1[0], src_lo)
                        p1_1 = _shfl_idx_u32(tw1[1], src_lo)
                        p1_2 = _shfl_idx_u32(tw1[2], src_lo)
                        p1_3 = _shfl_idx_u32(tw1[3], src_lo)
                        p3_0 = _shfl_idx_u32(tw1[0], src_hi)
                        p3_1 = _shfl_idx_u32(tw1[1], src_hi)
                        p3_2 = _shfl_idx_u32(tw1[2], src_hi)
                        p3_3 = _shfl_idx_u32(tw1[3], src_hi)
                        ta0 = (
                            p0_0
                            if c == Int32(0)
                            else (
                                p0_1
                                if c == Int32(1)
                                else (p0_2 if c == Int32(2) else p0_3)
                            )
                        )
                        ta2 = (
                            p2_0
                            if c == Int32(0)
                            else (
                                p2_1
                                if c == Int32(1)
                                else (p2_2 if c == Int32(2) else p2_3)
                            )
                        )
                        ta1 = (
                            p1_0
                            if c == Int32(0)
                            else (
                                p1_1
                                if c == Int32(1)
                                else (p1_2 if c == Int32(2) else p1_3)
                            )
                        )
                        ta3 = (
                            p3_0
                            if c == Int32(0)
                            else (
                                p3_1
                                if c == Int32(1)
                                else (p3_2 if c == Int32(2) else p3_3)
                            )
                        )
                        b0 = Uint32(0)
                        b1 = Uint32(0)
                        sfb = Uint32(0)
                        if tok_valid:
                            b_off = Int64(ks * Int32(32) + c * Int32(4))
                            b0 = ld_global_u32(a_row_addr + b_off)
                            b1 = ld_global_u32(a_row_addr + b_off + Int64(16))
                            sfb = ld_global_u32(asf_row_addr + Int64(ks * Int32(4)))
                        if cutlass.const_expr(self.csf_inline_scales):
                            sfa = _load_csf_inline_sfa(
                                sfb_base,
                                csf_code_row,
                                csf_base_u32,
                                csf_val_off,
                                eid,
                                csf_rg,
                                csf_sub,
                                csf_tile_in_128,
                                ks,
                                lane,
                                col_groups=self.csf2_col_groups,
                                page_bases_off=self.csf2_page_bases,
                                offsets_off=self.csf2_offsets,
                                source_records_off=self.csf2_source_records,
                                pages=self.csf2_pages,
                                prefixes=self.csf2_prefixes,
                            )
                        else:
                            sfa = ld_global_nc_u32(
                                _sfb_addr_f8_128x4(
                                    sfb_base,
                                    slot,
                                    sfb2_expert_stride,
                                    sfb_atom,
                                    sf_n,
                                    ks,
                                )
                            )
                        d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                            d0, d1, d2, d3, ta0, ta1, ta2, ta3, b0, b1, sfa, sfb
                        )

                alpha2 = Float32(g2_t[Int64(eid)])
                m0 = c * Int32(2)
                m1 = m0 + Int32(1)
                w_m0 = alpha2 * (
                    Float32(uw_t[Int64(u * Int32(8) + m0)])
                    if m0 < cnt
                    else Float32(0.0)
                )
                w_m1 = alpha2 * (
                    Float32(uw_t[Int64(u * Int32(8) + m1)])
                    if m1 < cnt
                    else Float32(0.0)
                )
                d0 = d0 * w_m0
                d1 = d1 * w_m1
                d2 = d2 * w_m0
                d3 = d3 * w_m1
                d0_p = _shfl_xor_f32(d0, 4)
                d1_p = _shfl_xor_f32(d1, 4)
                d2_p = _shfl_xor_f32(d2, 4)
                d3_p = _shfl_xor_f32(d3, 4)
                if (q & Int32(1)) == Int32(0):
                    if m0 < cnt:
                        t0 = Int32(ut_t[Int64(u * Int32(8) + m0)])
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t0) * Int64(self.k) + Int64(r0)) * Int64(2),
                            d0,
                            d0_p,
                        )
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t0) * Int64(self.k) + Int64(r1)) * Int64(2),
                            d2,
                            d2_p,
                        )
                    if m1 < cnt:
                        t1 = Int32(ut_t[Int64(u * Int32(8) + m1)])
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t1) * Int64(self.k) + Int64(r0)) * Int64(2),
                            d1,
                            d1_p,
                        )
                        scatter_add_bf16x2(
                            out_base
                            + (Int64(t1) * Int64(self.k) + Int64(r1)) * Int64(2),
                            d3,
                            d3_p,
                        )
            wtask += grid_warps

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g1_alphas: cute.Pointer,
        g2_alphas: cute.Pointer,
        a1_gscale: cute.Pointer,
        a2_gscale: cute.Pointer,
        barrier_u32: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        out_bf16: cute.Pointer,
        out_u32: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
        slot_map_len: Int32,
        max_slot_count: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16,
            topk_ids,
            topk_weights,
            active_count_ptr,
            active_expert_ids,
            slot_map,
            w13,
            sfb13,
            w2,
            sfb2,
            g1_alphas,
            g2_alphas,
            a1_gscale,
            a2_gscale,
            barrier_u32,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            u_num,
            a_fp4_u32,
            a_sf_u32,
            inter_fp4_u32,
            inter_sf_u32,
            out_bf16,
            out_u32,
            w13_base_off,
            sfb13_base_off,
            w13_expert_stride,
            sfb13_expert_stride,
            w2_base_off,
            sfb2_base_off,
            w2_expert_stride,
            sfb2_expert_stride,
            runtime_m,
            runtime_routed_rows,
            slot_map_len,
            max_slot_count,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g1_alphas: cute.Pointer,
        g2_alphas: cute.Pointer,
        a1_gscale: cute.Pointer,
        a2_gscale: cute.Pointer,
        barrier_u32: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        out_bf16: cute.Pointer,
        out_u32: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
        slot_map_len: Int32,
        max_slot_count: Int32,
    ):
        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        bid = Int32(bid_x)
        tid = Int32(tid_x)

        # Wait for the preceding stream producer (router / previous graph op)
        # before touching barrier state, routing inputs, or aliased output.
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((self.smem_red_elems,)))
        barrier_count_addr = Int64(barrier_u32.toint())
        barrier_epoch_addr = barrier_count_addr + Int64(4)

        # Phase 0: Output zeroing + route grouping -> Grid Barrier 1.
        self._phase0_route_and_zero(
            bid,
            tid,
            storage,
            topk_ids,
            topk_weights,
            active_count_ptr,
            active_expert_ids,
            slot_map,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            u_num,
            out_u32,
            runtime_m,
            runtime_routed_rows,
            slot_map_len,
            max_slot_count,
        )
        self._grid_barrier(barrier_count_addr, barrier_epoch_addr, tid)

        num_u = Int32(_flat(u_num)[Int64(0)])

        # Phase 1: QuantA into L2-resident scratch -> Grid Barrier 2.
        self._phase1_quant_a(
            bid,
            tid,
            num_u,
            x_bf16,
            a1_gscale,
            u_expert,
            u_count,
            u_tok,
            a_fp4_u32,
            a_sf_u32,
        )
        self._grid_barrier(barrier_count_addr, barrier_epoch_addr, tid)

        # Phase 2: Persistent TC FC1 + activation + inline FP4 requant -> Grid Barrier 3.
        self._phase2_fc1_act_quant(
            bid,
            tid,
            num_u,
            smem_red,
            a_fp4_u32,
            a_sf_u32,
            w13,
            sfb13,
            g1_alphas,
            a2_gscale,
            u_expert,
            u_slot,
            u_count,
            inter_fp4_u32,
            inter_sf_u32,
            w13_base_off,
            sfb13_base_off,
            w13_expert_stride,
            sfb13_expert_stride,
        )
        self._grid_barrier(barrier_count_addr, barrier_epoch_addr, tid)

        # Phase 3: Warp-granularity persistent TC FC2 + BF16x2 scatter-add.
        self._phase3_fc2_scatter(
            bid,
            tid,
            num_u,
            inter_fp4_u32,
            inter_sf_u32,
            w2,
            sfb2,
            g2_alphas,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            out_bf16,
            w2_base_off,
            sfb2_base_off,
            w2_expert_stride,
            sfb2_expert_stride,
        )

        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()


def _restore_nvfp4_persistent_ffn_bundle(
    kernels: tuple[object],
    metadata: dict[str, object],
) -> _Nvfp4PersistentFfnBundle:
    return _Nvfp4PersistentFfnBundle(
        kernels,
        max_m=int(metadata["max_m"]),
        k=int(metadata["k"]),
        inter=int(metadata["inter"]),
        top_k=int(metadata["top_k"]),
        num_experts=int(metadata["num_experts"]),
        grid_ctas=int(metadata["grid_ctas"]),
        activation=str(metadata["activation"]),
        w13_layout=str(metadata["w13_layout"]),
        ids_dtype=metadata["ids_dtype"],
        weights_dtype=metadata["weights_dtype"],
        per_expert_a1=bool(metadata["per_expert_a1"]),
        per_expert_a2=bool(metadata["per_expert_a2"]),
        swiglu_alpha=float(metadata["swiglu_alpha"]),
        swiglu_beta=float(metadata["swiglu_beta"]),
        swiglu_limit=metadata["swiglu_limit"],
        swiglu_clamp_after_silu=bool(metadata["swiglu_clamp_after_silu"]),
        fast_math=bool(metadata["fast_math"]),
        use_slot_map=bool(metadata["use_slot_map"]),
        csf_inline_scales=bool(metadata["csf_inline_scales"]),
        use_pdl=bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )


class _Nvfp4PersistentFfnBundle(tuple):
    """Compiled persistent NVFP4 FFN bundle carrying validated compile metadata."""

    def __new__(
        cls,
        kernels: tuple[object],
        *,
        max_m: int,
        k: int,
        inter: int,
        top_k: int,
        num_experts: int,
        grid_ctas: int,
        activation: str,
        w13_layout: str,
        ids_dtype: torch.dtype,
        weights_dtype: torch.dtype,
        per_expert_a1: bool,
        per_expert_a2: bool,
        swiglu_alpha: float,
        swiglu_beta: float,
        swiglu_limit: float | None,
        swiglu_clamp_after_silu: bool,
        fast_math: bool,
        use_slot_map: bool,
        csf_inline_scales: bool,
        use_pdl: bool,
        device_ordinal: int,
    ):
        obj = super().__new__(cls, kernels)
        obj.max_m = int(max_m)
        obj.k = int(k)
        obj.inter = int(inter)
        obj.top_k = int(top_k)
        obj.num_experts = int(num_experts)
        obj.grid_ctas = int(grid_ctas)
        obj.activation = str(activation)
        obj.w13_layout = str(w13_layout)
        obj.ids_dtype = ids_dtype
        obj.weights_dtype = weights_dtype
        obj.per_expert_a1 = bool(per_expert_a1)
        obj.per_expert_a2 = bool(per_expert_a2)
        obj.swiglu_alpha = float(swiglu_alpha)
        obj.swiglu_beta = float(swiglu_beta)
        obj.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        obj.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        obj.fast_math = bool(fast_math)
        obj.use_slot_map = bool(use_slot_map)
        obj.csf_inline_scales = bool(csf_inline_scales)
        obj.use_pdl = bool(use_pdl)
        obj.device_ordinal = int(device_ordinal)
        return obj

    def _metadata(self) -> dict[str, object]:
        return {
            "max_m": self.max_m,
            "k": self.k,
            "inter": self.inter,
            "top_k": self.top_k,
            "num_experts": self.num_experts,
            "grid_ctas": self.grid_ctas,
            "activation": self.activation,
            "w13_layout": self.w13_layout,
            "ids_dtype": self.ids_dtype,
            "weights_dtype": self.weights_dtype,
            "per_expert_a1": self.per_expert_a1,
            "per_expert_a2": self.per_expert_a2,
            "swiglu_alpha": self.swiglu_alpha,
            "swiglu_beta": self.swiglu_beta,
            "swiglu_limit": self.swiglu_limit,
            "swiglu_clamp_after_silu": self.swiglu_clamp_after_silu,
            "fast_math": self.fast_math,
            "use_slot_map": self.use_slot_map,
            "csf_inline_scales": self.csf_inline_scales,
            "use_pdl": self.use_pdl,
            "device_ordinal": self.device_ordinal,
        }

    def __reduce__(self):
        return (_restore_nvfp4_persistent_ffn_bundle, (tuple(self), self._metadata()))

    def __copy__(self):
        return _restore_nvfp4_persistent_ffn_bundle(tuple(self), self._metadata())

    def __deepcopy__(self, memo):
        return _restore_nvfp4_persistent_ffn_bundle(tuple(self), dict(self._metadata()))


_COMPILED_CACHE: dict[tuple, _Nvfp4PersistentFfnBundle] = {}
register_program_cache(_COMPILED_CACHE)


def compile_nvfp4_persistent_ffn(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    ids_dtype: torch.dtype = torch.int32,
    weights_dtype: torch.dtype = torch.float32,
    activation: str = "silu",
    w13_layout: str = "w13",
    per_expert_a1: bool = True,
    per_expert_a2: bool = True,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = False,
    use_slot_map: bool = False,
    csf_inline_scales: bool = False,
    grid_ctas: int | None = None,
    device_ordinal: int | None = None,
) -> _Nvfp4PersistentFfnBundle:
    """Compile (or retrieve cached) single-launch persistent NVFP4 FFN megakernel."""
    act_name, alpha_val, beta_val, limit_val, clamp_after = (
        _normalize_persistent_ffn_activation_params(
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        )
    )
    _validate_persistent_ffn_geometry(
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout=w13_layout,
        activation=act_name,
    )
    if (
        not _is_valid_int(m)
        or not _is_valid_int(top_k)
        or m < 1
        or m > NVFP4_PERSISTENT_FFN_MAX_M
        or top_k < 1
        or m * top_k > NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS
    ):
        raise ValueError(
            f"NVFP4 persistent FFN requires 1 <= m <= {NVFP4_PERSISTENT_FFN_MAX_M} "
            f"and 0 < m * top_k <= {NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS}, "
            f"got m={m!r}, top_k={top_k!r}"
        )
    _validate_nvfp4_decode_tc_routing_dtypes(ids_dtype, weights_dtype)
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    dev = torch.device("cuda", dev_idx)
    if grid_ctas is None:
        eff_grid_ctas = int(get_active_sm_count(dev))
    else:
        if not _is_valid_int(grid_ctas) or grid_ctas < 1:
            raise ValueError(
                f"NVFP4 persistent FFN requires grid_ctas >= 1, got {grid_ctas!r}"
            )
        eff_grid_ctas = int(grid_ctas)
    require_min_compute_sms(
        eff_grid_ctas,
        device=dev,
        owner="NVFP4 persistent FFN",
    )

    use_pdl = sm120_consumer_pdl_enabled(dev, default=True)
    spec_key = (
        int(m),
        int(k),
        int(inter),
        int(top_k),
        int(num_experts),
        int(eff_grid_ctas),
        str(ids_dtype),
        str(weights_dtype),
        str(act_name),
        str(w13_layout),
        bool(per_expert_a1),
        bool(per_expert_a2),
        float(alpha_val),
        float(beta_val),
        limit_val,
        bool(clamp_after),
        bool(fast_math),
        bool(use_slot_map),
        bool(use_pdl),
        bool(csf_inline_scales),
    )
    key = (dev_idx, *spec_key)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    gmem = cute.AddressSpace.gmem
    c_id = _dtype_to_cute(ids_dtype)
    c_wt = _dtype_to_cute(weights_dtype)
    id_align = 8 if ids_dtype == torch.int64 else 4
    wt_align = 4 if weights_dtype == torch.float32 else 2
    p_id = make_ptr(c_id, 16, gmem, assumed_align=id_align)
    p_wt = make_ptr(c_wt, 16, gmem, assumed_align=wt_align)
    p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, gmem, assumed_align=16)
    p_u32_out = make_ptr(Uint32, 16, gmem, assumed_align=4)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)
    p_bf = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    p_bf_out = make_ptr(BFloat16, 16, gmem, assumed_align=4)

    w1_rows = 2 * int(inter) if act_name != "relu2" else int(inter)
    fake_w1_stride = Int64(w1_rows * (int(k) // 2))
    fake_w1s_stride = Int64(w1_rows * (int(k) // 16))
    fake_w2_stride = Int64(int(k) * (int(inter) // 2))
    fake_w2s_stride = Int64(int(k) * (int(inter) // 16))
    r_max = int(m) * int(top_k)

    device_ctx = (
        torch.cuda.device(dev_idx) if torch.cuda.is_available() else nullcontext()
    )
    with device_ctx:
        stream = current_cuda_stream()
        fused_kernel = Nvfp4PersistentFfnKernel(
            m=int(m),
            k=int(k),
            inter=int(inter),
            top_k=int(top_k),
            num_experts=int(num_experts),
            grid_ctas=eff_grid_ctas,
            activation=act_name,
            w13_layout=w13_layout,
            per_expert_a1=per_expert_a1,
            per_expert_a2=per_expert_a2,
            swiglu_alpha=(alpha_val if act_name == "swigluoai_uninterleave" else None),
            swiglu_beta=(beta_val if act_name == "swigluoai_uninterleave" else None),
            swiglu_limit=limit_val,
            swiglu_clamp_after_silu=clamp_after,
            fast_math=fast_math,
            use_slot_map=use_slot_map,
            use_pdl=use_pdl,
            csf_inline_scales=csf_inline_scales,
        )
        c_fused = b12x_compile(
            fused_kernel,
            p_bf,
            p_id,
            p_wt,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_f32,
            p_f32,
            p_f32,
            p_f32,
            p_u32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_i32,
            p_u32,
            p_u32,
            p_u32,
            p_u32,
            p_bf_out,
            p_u32_out,
            Int64(0),
            Int64(0),
            fake_w1_stride,
            fake_w1s_stride,
            Int64(0),
            Int64(0),
            fake_w2_stride,
            fake_w2s_stride,
            Int32(m),
            Int32(r_max),
            Int32(num_experts),
            Int32(num_experts),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_persistent_ffn.fused",
                1,
                spec_key,
                labels=(
                    "m",
                    "k",
                    "inter",
                    "top_k",
                    "num_experts",
                    "grid_ctas",
                    "ids_dtype",
                    "weights_dtype",
                    "activation",
                    "w13_layout",
                    "per_expert_a1",
                    "per_expert_a2",
                    "swiglu_alpha",
                    "swiglu_beta",
                    "swiglu_limit",
                    "swiglu_clamp_after_silu",
                    "fast_math",
                    "use_slot_map",
                    "use_pdl",
                    "csf_inline_scales",
                ),
            ),
        )

    bundle = _Nvfp4PersistentFfnBundle(
        (c_fused,),
        max_m=int(m),
        k=int(k),
        inter=int(inter),
        top_k=int(top_k),
        num_experts=int(num_experts),
        grid_ctas=eff_grid_ctas,
        activation=act_name,
        w13_layout=w13_layout,
        ids_dtype=ids_dtype,
        weights_dtype=weights_dtype,
        per_expert_a1=per_expert_a1,
        per_expert_a2=per_expert_a2,
        swiglu_alpha=alpha_val,
        swiglu_beta=beta_val,
        swiglu_limit=limit_val,
        swiglu_clamp_after_silu=clamp_after,
        fast_math=fast_math,
        use_slot_map=use_slot_map,
        csf_inline_scales=csf_inline_scales,
        use_pdl=use_pdl,
        device_ordinal=dev_idx,
    )
    _COMPILED_CACHE[key] = bundle
    return bundle


def launch_nvfp4_persistent_ffn(
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_base: torch.Tensor,
    w1s_base: torch.Tensor,
    w2_base: torch.Tensor,
    w2s_base: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = False,
    off_w1: int = 0,
    off_w1s: int = 0,
    off_w2: int = 0,
    off_w2s: int = 0,
    w1_expert_stride: int = 0,
    w1s_expert_stride: int = 0,
    w2_expert_stride: int = 0,
    w2s_expert_stride: int = 0,
    active_count: torch.Tensor | None = None,
    active_expert_ids: torch.Tensor | None = None,
    gather_src_slots: torch.Tensor | None = None,
    csf_inline_scales: bool = False,
    csf_scales_validated: bool = False,
    grid_ctas: int | None = None,
    compiled: _Nvfp4PersistentFfnBundle | None = None,
    max_tokens: int | None = None,
) -> torch.Tensor:
    """Validate inputs and launch the single-launch persistent NVFP4 MoE FFN kernel."""
    if a.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2 or output.ndim != 2:
        raise ValueError(
            "NVFP4 persistent FFN requires 2D tensors for a, topk_ids, topk_weights, and output"
        )
    if a.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise TypeError(
            f"NVFP4 persistent FFN requires bfloat16 a and output, "
            f"got a={a.dtype}, output={output.dtype}"
        )
    _validate_nvfp4_decode_tc_routing_dtypes(topk_ids.dtype, topk_weights.dtype)
    if (
        not a.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError(
            "NVFP4 persistent FFN requires contiguous a, topk_ids, topk_weights, and output"
        )
    if (
        topk_ids.device != a.device
        or topk_weights.device != a.device
        or output.device != a.device
        or scratch.device != a.device
    ):
        raise ValueError(
            f"NVFP4 persistent FFN requires all tensors on the same device ({a.device})"
        )

    m, k = int(a.shape[0]), int(a.shape[1])
    top_k = int(topk_ids.shape[1])
    if (
        int(topk_ids.shape[0]) != m
        or tuple(topk_weights.shape) != (m, top_k)
        or tuple(output.shape) != (m, k)
    ):
        raise ValueError(
            f"NVFP4 persistent FFN shape mismatch: a={tuple(a.shape)}, "
            f"topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}, "
            f"output={tuple(output.shape)}"
        )

    act_name, alpha_val, beta_val, limit_val, clamp_after = (
        _normalize_persistent_ffn_activation_params(
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        )
    )
    _validate_persistent_ffn_geometry(
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout=w13_layout,
        activation=act_name,
    )

    for scale_name, scale_t in (
        ("a1_gscale", a1_gscale),
        ("a2_gscale", a2_gscale),
        ("w1_alphas", w1_alphas),
        ("w2_alphas", w2_alphas),
    ):
        if scale_t.dtype != torch.float32:
            raise TypeError(
                f"NVFP4 persistent FFN requires float32 {scale_name}, got {scale_t.dtype}"
            )
        if (
            not scale_t.is_contiguous()
            or scale_t.device != a.device
            or int(scale_t.data_ptr()) % 4 != 0
        ):
            raise ValueError(
                f"NVFP4 persistent FFN requires 4-byte aligned contiguous {scale_name} on {a.device}"
            )
    a1_numel = int(a1_gscale.numel())
    a2_numel = int(a2_gscale.numel())
    per_expert_a1 = a1_numel > 1
    per_expert_a2 = a2_numel > 1
    if a1_numel < 1 or (per_expert_a1 and a1_numel < int(num_experts)):
        raise ValueError(
            f"NVFP4 persistent FFN a1_gscale must have 1 or >= {int(num_experts)} elements, "
            f"got {a1_numel}"
        )
    if a2_numel < 1 or (per_expert_a2 and a2_numel < int(num_experts)):
        raise ValueError(
            f"NVFP4 persistent FFN a2_gscale must have 1 or >= {int(num_experts)} elements, "
            f"got {a2_numel}"
        )
    if int(w1_alphas.numel()) < int(num_experts) or int(w2_alphas.numel()) < int(
        num_experts
    ):
        raise ValueError(
            f"NVFP4 persistent FFN w1_alphas/w2_alphas must have >= {int(num_experts)} elements, "
            f"got w1_alphas={int(w1_alphas.numel())}, w2_alphas={int(w2_alphas.numel())}"
        )

    use_slot_map = gather_src_slots is not None
    if compiled is not None:
        if not isinstance(compiled, _Nvfp4PersistentFfnBundle):
            raise TypeError(
                "NVFP4 persistent FFN compiled must be a bundle returned by "
                "compile_nvfp4_persistent_ffn()"
            )
        if (
            int(compiled.k) != k
            or int(compiled.inter) != int(inter)
            or int(compiled.top_k) != top_k
        ):
            raise ValueError(
                "NVFP4 persistent FFN compiled bundle geometry "
                f"(k={compiled.k}, inter={compiled.inter}, top_k={compiled.top_k}) "
                f"does not match invocation (k={k}, inter={inter}, top_k={top_k})"
            )
        if int(compiled.num_experts) != int(num_experts):
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle num_experts={compiled.num_experts} "
                f"does not match invocation num_experts={int(num_experts)}"
            )
        if str(compiled.activation) != act_name:
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle activation={compiled.activation!r} "
                f"does not match invocation activation={act_name!r}"
            )
        if str(compiled.w13_layout) != str(w13_layout):
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle w13_layout={compiled.w13_layout!r} "
                f"does not match invocation w13_layout={str(w13_layout)!r}"
            )
        if compiled.ids_dtype != topk_ids.dtype:
            raise TypeError(
                f"NVFP4 persistent FFN compiled bundle ids_dtype={compiled.ids_dtype} "
                f"does not match invocation topk_ids.dtype={topk_ids.dtype}"
            )
        if compiled.weights_dtype != topk_weights.dtype:
            raise TypeError(
                f"NVFP4 persistent FFN compiled bundle weights_dtype={compiled.weights_dtype} "
                f"does not match invocation topk_weights.dtype={topk_weights.dtype}"
            )
        if int(num_experts) > 1:
            if bool(compiled.per_expert_a1) != per_expert_a1:
                raise ValueError(
                    f"NVFP4 persistent FFN compiled bundle per_expert_a1={compiled.per_expert_a1} "
                    f"does not match a1_gscale numel={a1_numel}"
                )
            if bool(compiled.per_expert_a2) != per_expert_a2:
                raise ValueError(
                    f"NVFP4 persistent FFN compiled bundle per_expert_a2={compiled.per_expert_a2} "
                    f"does not match a2_gscale numel={a2_numel}"
                )
        if (
            float(compiled.swiglu_alpha) != float(alpha_val)
            or float(compiled.swiglu_beta) != float(beta_val)
            or compiled.swiglu_limit != limit_val
            or bool(compiled.swiglu_clamp_after_silu) != bool(clamp_after)
        ):
            raise ValueError(
                "NVFP4 persistent FFN compiled bundle activation parameters "
                f"(alpha={compiled.swiglu_alpha}, beta={compiled.swiglu_beta}, "
                f"limit={compiled.swiglu_limit}, clamp_after={compiled.swiglu_clamp_after_silu}) "
                f"do not match invocation (alpha={alpha_val}, beta={beta_val}, "
                f"limit={limit_val}, clamp_after={clamp_after})"
            )
        if bool(compiled.fast_math) != bool(fast_math):
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle fast_math={compiled.fast_math} "
                f"does not match invocation fast_math={bool(fast_math)}"
            )
        if bool(compiled.use_slot_map) != use_slot_map:
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle use_slot_map={compiled.use_slot_map} "
                f"does not match invocation use_slot_map={use_slot_map}"
            )
        if bool(compiled.csf_inline_scales) != bool(csf_inline_scales):
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle csf_inline_scales={compiled.csf_inline_scales} "
                f"does not match invocation csf_inline_scales={bool(csf_inline_scales)}"
            )
        if grid_ctas is not None and int(grid_ctas) != int(compiled.grid_ctas):
            raise ValueError(
                f"NVFP4 persistent FFN grid_ctas={int(grid_ctas)} does not match "
                f"compiled bundle grid_ctas={int(compiled.grid_ctas)}"
            )
        if a.device.type == "cuda" and int(compiled.device_ordinal) != int(
            a.device.index
        ):
            raise ValueError(
                f"NVFP4 persistent FFN compiled bundle device_ordinal={compiled.device_ordinal} "
                f"does not match invocation device {a.device}"
            )
        if max_tokens is not None and int(max_tokens) != int(compiled.max_m):
            raise ValueError(
                f"NVFP4 persistent FFN max_tokens={int(max_tokens)} does not match "
                f"compiled capacity {int(compiled.max_m)}"
            )
        plan_m = int(compiled.max_m)
    elif max_tokens is not None:
        if not _is_valid_int(max_tokens):
            raise TypeError(
                f"NVFP4 persistent FFN max_tokens must be an int, got {type(max_tokens).__name__}"
            )
        plan_m = int(max_tokens)
    else:
        plan_m = m

    if m == 0:
        if plan_m > 0:
            _, req_bytes = nvfp4_persistent_ffn_scratch_layout(plan_m, k, inter, top_k)
            if not scratch.is_contiguous() or int(scratch.data_ptr()) % 16 != 0:
                raise ValueError(
                    "NVFP4 persistent FFN scratch must be 16-byte aligned and contiguous"
                )
            if scratch.nbytes < req_bytes:
                raise ValueError(
                    f"NVFP4 persistent FFN scratch requires {req_bytes} bytes, got {scratch.nbytes}"
                )
        return output

    if plan_m < 1 or plan_m > NVFP4_PERSISTENT_FFN_MAX_M or m > plan_m:
        raise ValueError(
            f"NVFP4 persistent FFN requires 1 <= m <= plan_m <= {NVFP4_PERSISTENT_FFN_MAX_M}, "
            f"got m={m}, plan_m={plan_m}"
        )
    if top_k < 1 or int(plan_m) * top_k > NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS:
        raise ValueError(
            f"NVFP4 persistent FFN requires 0 < plan_m * top_k <= {NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS}, "
            f"got plan_m={plan_m}, top_k={top_k}"
        )
    if int(a.data_ptr()) % 16 != 0:
        raise ValueError("NVFP4 persistent FFN requires 16-byte aligned a")
    if int(output.data_ptr()) % 4 != 0:
        raise ValueError("NVFP4 persistent FFN requires 4-byte aligned output")
    if not scratch.is_contiguous() or int(scratch.data_ptr()) % 16 != 0:
        raise ValueError(
            "NVFP4 persistent FFN scratch must be 16-byte aligned and contiguous"
        )

    w1_rows = 2 * int(inter) if act_name != "relu2" else int(inter)
    device_ctx = (
        torch.cuda.device(a.device) if a.device.type == "cuda" else nullcontext()
    )
    with device_ctx:
        if csf_inline_scales:
            if use_slot_map and any(
                _tensors_overlap_bytes(s_buf, w_buf)
                for s_buf in (w1s_base, w2s_base)
                for w_buf in (w1_base, w2_base)
            ):
                raise ValueError(
                    "NVFP4 persistent FFN direct-pool inline CSF scales require dedicated "
                    "CSF scale planes separate from weight slab storage"
                )
            if off_w1s != 0 or off_w2s != 0:
                raise ValueError(
                    "NVFP4 persistent FFN inline CSF scales require zero scale base offsets"
                )
            if not csf_scales_validated and _is_cuda_stream_capturing(a.device):
                raise ValueError(
                    "NVFP4 persistent FFN inline CSF scales must be validated "
                    "before CUDA graph capture"
                )
            check_hdr = not csf_scales_validated
            validate_nvfp4_decode_tc_csf_storage(
                w1s_base,
                rows=w1_rows,
                columns=k // 16,
                num_experts=int(num_experts),
                device=a.device,
                name="w1s_base",
                check_header=check_hdr,
            )
            validate_nvfp4_decode_tc_csf_storage(
                w2s_base,
                rows=k,
                columns=int(inter) // 16,
                num_experts=int(num_experts),
                device=a.device,
                name="w2s_base",
                check_header=check_hdr,
            )

        w1_expert_bytes = w1_rows * (k // 2)
        w2_expert_bytes = k * (int(inter) // 2)
        eff_w1_stride = (
            w1_expert_bytes if w1_expert_stride == 0 else int(w1_expert_stride)
        )
        eff_w2_stride = (
            w2_expert_bytes if w2_expert_stride == 0 else int(w2_expert_stride)
        )
        cap_w1 = _validate_nvfp4_decode_tc_expert_buffer(
            w1_base,
            name="w1_base",
            offset=int(off_w1),
            stride=eff_w1_stride,
            expert_bytes=w1_expert_bytes,
            num_experts=int(num_experts),
            use_slot_map=use_slot_map,
            align_bytes=32,
        )
        cap_w2 = _validate_nvfp4_decode_tc_expert_buffer(
            w2_base,
            name="w2_base",
            offset=int(off_w2),
            stride=eff_w2_stride,
            expert_bytes=w2_expert_bytes,
            num_experts=int(num_experts),
            use_slot_map=use_slot_map,
            align_bytes=32,
        )
        if not csf_inline_scales:
            w1s_expert_bytes = w1_rows * (k // 16)
            w2s_expert_bytes = k * (int(inter) // 16)
            eff_w1s_stride = (
                int(w1s_base.nbytes) // int(num_experts)
                if w1s_expert_stride == 0
                else int(w1s_expert_stride)
            )
            eff_w2s_stride = (
                int(w2s_base.nbytes) // int(num_experts)
                if w2s_expert_stride == 0
                else int(w2s_expert_stride)
            )
            cap_w1s = _validate_nvfp4_decode_tc_expert_buffer(
                w1s_base,
                name="w1s_base",
                offset=int(off_w1s),
                stride=eff_w1s_stride,
                expert_bytes=w1s_expert_bytes,
                num_experts=int(num_experts),
                use_slot_map=use_slot_map,
                align_bytes=16,
            )
            cap_w2s = _validate_nvfp4_decode_tc_expert_buffer(
                w2s_base,
                name="w2s_base",
                offset=int(off_w2s),
                stride=eff_w2s_stride,
                expert_bytes=w2s_expert_bytes,
                num_experts=int(num_experts),
                use_slot_map=use_slot_map,
                align_bytes=16,
            )
            max_slot_count = min(cap_w1, cap_w2, cap_w1s, cap_w2s)
        else:
            eff_w1s_stride = 0
            eff_w2s_stride = 0
            max_slot_count = min(cap_w1, cap_w2)

        layout, req_bytes = nvfp4_persistent_ffn_scratch_layout(plan_m, k, inter, top_k)
        if scratch.nbytes < req_bytes:
            raise ValueError(
                f"NVFP4 persistent FFN scratch requires {req_bytes} bytes, got {scratch.nbytes}"
            )

        if use_slot_map:
            if active_count is None or active_expert_ids is None:
                raise ValueError(
                    "NVFP4 persistent FFN with gather_src_slots requires active_count "
                    "and active_expert_ids"
                )
            for name_t, t in (
                ("active_count", active_count),
                ("active_expert_ids", active_expert_ids),
                ("gather_src_slots", gather_src_slots),
            ):
                if t.dtype != torch.int32:
                    raise TypeError(
                        f"NVFP4 persistent FFN requires int32 {name_t}, got {t.dtype}"
                    )
                if (
                    not t.is_contiguous()
                    or t.device != a.device
                    or int(t.data_ptr()) % 4 != 0
                ):
                    raise ValueError(
                        f"NVFP4 persistent FFN requires 4-byte aligned contiguous {name_t} on {a.device}"
                    )
            if int(active_count.numel()) < 1:
                raise ValueError(
                    "NVFP4 persistent FFN active_count must have at least 1 element"
                )
            if int(active_expert_ids.numel()) != int(gather_src_slots.numel()):
                raise ValueError(
                    "NVFP4 persistent FFN active_expert_ids and gather_src_slots must "
                    f"have equal length, got {int(active_expert_ids.numel())} and "
                    f"{int(gather_src_slots.numel())}"
                )
            ac_addr = int(active_count.data_ptr())
            ae_addr = int(active_expert_ids.data_ptr())
            sm_addr = int(gather_src_slots.data_ptr())
            slot_map_len = int(active_expert_ids.numel())
        else:
            if active_count is not None or active_expert_ids is not None:
                raise ValueError(
                    "NVFP4 persistent FFN active_count/active_expert_ids require gather_src_slots"
                )
            # Unused pointers in non-slot-map mode; pass valid 4-byte aligned scratch base.
            ac_addr = int(scratch.data_ptr()) + layout["u_num"]
            ae_addr = ac_addr
            sm_addr = ac_addr
            slot_map_len = 0

        # Reject destructive byte-range aliasing between writable output/scratch
        # and any live read-only input (and between output and scratch).
        # Note: intentional read-only slab sharing among w1/w1s/w2/w2s is preserved.
        if _tensors_overlap_bytes(output, scratch):
            raise ValueError(
                "NVFP4 persistent FFN output and scratch buffers must not overlap"
            )
        live_inputs = (
            ("a", a),
            ("topk_ids", topk_ids),
            ("topk_weights", topk_weights),
            ("w1_base", w1_base),
            ("w1s_base", w1s_base),
            ("w2_base", w2_base),
            ("w2s_base", w2s_base),
            ("w1_alphas", w1_alphas),
            ("w2_alphas", w2_alphas),
            ("a1_gscale", a1_gscale),
            ("a2_gscale", a2_gscale),
            ("active_count", active_count),
            ("active_expert_ids", active_expert_ids),
            ("gather_src_slots", gather_src_slots),
        )
        for inp_name, inp_t in live_inputs:
            if inp_t is None:
                continue
            if _tensors_overlap_bytes(output, inp_t):
                raise ValueError(
                    f"NVFP4 persistent FFN output must not overlap input {inp_name}"
                )
            if _tensors_overlap_bytes(scratch, inp_t):
                raise ValueError(
                    f"NVFP4 persistent FFN scratch must not overlap input {inp_name}"
                )

        if a.device.type != "cuda":
            raise ValueError(
                f"NVFP4 persistent FFN requires CUDA tensors, got a.device={a.device}"
            )
        for op_name, op_t in (
            ("w1_base", w1_base),
            ("w1s_base", w1s_base),
            ("w2_base", w2_base),
            ("w2s_base", w2s_base),
        ):
            if op_t.device != a.device:
                raise ValueError(
                    f"NVFP4 persistent FFN requires {op_name} on {a.device}, got {op_t.device}"
                )

        stream = current_cuda_stream()
        if compiled is None:
            dev_ord = a.device.index if a.device.type == "cuda" else 0
            bundle = compile_nvfp4_persistent_ffn(
                m=plan_m,
                k=k,
                inter=int(inter),
                top_k=top_k,
                num_experts=int(num_experts),
                ids_dtype=topk_ids.dtype,
                weights_dtype=topk_weights.dtype,
                activation=act_name,
                w13_layout=w13_layout,
                per_expert_a1=per_expert_a1,
                per_expert_a2=per_expert_a2,
                swiglu_alpha=(
                    alpha_val if act_name == "swigluoai_uninterleave" else None
                ),
                swiglu_beta=(
                    beta_val if act_name == "swigluoai_uninterleave" else None
                ),
                swiglu_limit=limit_val,
                swiglu_clamp_after_silu=clamp_after,
                fast_math=fast_math,
                use_slot_map=use_slot_map,
                csf_inline_scales=csf_inline_scales,
                grid_ctas=grid_ctas,
                device_ordinal=dev_ord,
            )
        else:
            bundle = compiled

        require_min_compute_sms(
            int(bundle.grid_ctas),
            device=a.device,
            stream=stream,
            owner="NVFP4 persistent FFN",
        )

        (c_fused,) = bundle
        sb = int(scratch.data_ptr())
        gmem = cute.AddressSpace.gmem
        c_id = _dtype_to_cute(topk_ids.dtype)
        c_wt = _dtype_to_cute(topk_weights.dtype)
        id_align = 8 if topk_ids.dtype == torch.int64 else 4
        wt_align = 4 if topk_weights.dtype == torch.float32 else 2

        run_compiled(
            c_fused,
            (
                make_ptr(BFloat16, int(a.data_ptr()), gmem, assumed_align=16),
                make_ptr(c_id, int(topk_ids.data_ptr()), gmem, assumed_align=id_align),
                make_ptr(
                    c_wt, int(topk_weights.data_ptr()), gmem, assumed_align=wt_align
                ),
                make_ptr(Int32, ac_addr, gmem, assumed_align=4),
                make_ptr(Int32, ae_addr, gmem, assumed_align=4),
                make_ptr(Int32, sm_addr, gmem, assumed_align=4),
                make_ptr(Uint8, int(w1_base.data_ptr()), gmem, assumed_align=16),
                make_ptr(Uint8, int(w1s_base.data_ptr()), gmem, assumed_align=16),
                make_ptr(Uint8, int(w2_base.data_ptr()), gmem, assumed_align=16),
                make_ptr(Uint8, int(w2s_base.data_ptr()), gmem, assumed_align=16),
                make_ptr(Float32, int(w1_alphas.data_ptr()), gmem, assumed_align=4),
                make_ptr(Float32, int(w2_alphas.data_ptr()), gmem, assumed_align=4),
                make_ptr(Float32, int(a1_gscale.data_ptr()), gmem, assumed_align=4),
                make_ptr(Float32, int(a2_gscale.data_ptr()), gmem, assumed_align=4),
                make_ptr(Uint32, sb + layout["barrier"], gmem, assumed_align=16),
                make_ptr(Int32, sb + layout["u_expert"], gmem, assumed_align=4),
                make_ptr(Int32, sb + layout["u_slot"], gmem, assumed_align=4),
                make_ptr(Int32, sb + layout["u_count"], gmem, assumed_align=4),
                make_ptr(Int32, sb + layout["u_tok"], gmem, assumed_align=4),
                make_ptr(Float32, sb + layout["u_wt"], gmem, assumed_align=4),
                make_ptr(Int32, sb + layout["u_num"], gmem, assumed_align=4),
                make_ptr(Uint32, sb + layout["a_fp4"], gmem, assumed_align=16),
                make_ptr(Uint32, sb + layout["a_sf"], gmem, assumed_align=16),
                make_ptr(Uint32, sb + layout["inter_fp4"], gmem, assumed_align=16),
                make_ptr(Uint32, sb + layout["inter_sf"], gmem, assumed_align=16),
                make_ptr(BFloat16, int(output.data_ptr()), gmem, assumed_align=4),
                make_ptr(Uint32, int(output.data_ptr()), gmem, assumed_align=4),
                Int64(off_w1),
                Int64(off_w1s),
                Int64(eff_w1_stride),
                Int64(eff_w1s_stride),
                Int64(off_w2),
                Int64(off_w2s),
                Int64(eff_w2_stride),
                Int64(eff_w2s_stride),
                Int32(m),
                Int32(m * top_k),
                Int32(slot_map_len),
                Int32(max_slot_count),
                stream,
            ),
        )
    return output


__all__ = [
    "NVFP4_PERSISTENT_FFN_BARRIER_BYTES",
    "NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_ALPHA",
    "NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_BETA",
    "NVFP4_PERSISTENT_FFN_DEFAULT_SWIGLUOAI_LIMIT",
    "NVFP4_PERSISTENT_FFN_MAX_K",
    "NVFP4_PERSISTENT_FFN_MAX_M",
    "NVFP4_PERSISTENT_FFN_MAX_ROUTED_ROWS",
    "NVFP4_PERSISTENT_FFN_SUPPORTED_ACTIVATIONS",
    "NVFP4_PERSISTENT_FFN_THREADS",
    "NVFP4_PERSISTENT_FFN_WARPS",
    "Nvfp4PersistentFfnKernel",
    "compile_nvfp4_persistent_ffn",
    "launch_nvfp4_persistent_ffn",
    "nvfp4_persistent_ffn_alloc_scratch",
    "nvfp4_persistent_ffn_init_scratch",
    "nvfp4_persistent_ffn_scratch_layout",
    "nvfp4_persistent_ffn_scratch_nbytes",
    "nvfp4_persistent_ffn_supported",
]
