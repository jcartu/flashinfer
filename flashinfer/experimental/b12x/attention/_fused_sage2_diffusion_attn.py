# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CuTe-DSL Bidirectional Diffusion SageAttention2++ (INT8-QK + FP8-PV).

Implements a standalone, zero-spill, 12-warp warp-specialized SM120 bidirectional
attention pipeline tailored for Diffusion Transformers (FLUX, Z-Image-Turbo,
Qwen-Image-2.1-Turbo, Cosmos3):

1. Stage 1A (``_Sage2KVStatsKernel``): Single-pass coalesced per-head ``mu_k``
   (K channel mean), ``mu_v`` (V channel mean), and exact per-channel E4M3 V
   scale ``s_v = max(max(V) - mu_v, mu_v - min(V)) / 448.0`` over valid keys.
2. Stage 1B (``_Sage2QuantKVKernel``): Per-32-row block symmetric INT8
   quantization of ``K - mu_k`` into head-major ``[B, H_kv, S_pad, D]`` with
   per-stage scale ``s_k``, per-channel FP8 E4M3 quantization of ``V - mu_v``
   (factoring ``s_v`` completely out of the inner PV loop), zero-padded tails,
   and optional packed 32-bit ``key_valid`` bitmasks.
3. Stage 2 (``FusedSage2DiffusionAttnKernel``): 12-warp SM120 warp-specialized
   attention (4 producer warps + 8 consumer warps, ``BM=128, BN=32``,
   ``D in {64, 128}``, MHA/GQA, ``S_q != S_kv`` cross-length, optional 1D
   ``key_valid``):
   - Inline per-row symmetric INT8 quantization of ``Q`` directly into registers
     (zero HBM Q round-trip).
   - Full-rate SM120 ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` for
     ``Q @ K^T`` with exact INT32 accumulation and FP32 online softmax.
   - Full-rate SM120 ``mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16``
     (with overflow-free ``P_FP8_SCALE = 4.0`` so ``32 * 4.0 * 448 = 57,344 <
     65,504``) fed by ``ldmatrix.m16n16.x1.trans.b8`` and accumulated into FP32
     cross-tile ``O``.
   - Epilogue ``O = (O / (l * 4.0)) * s_v + mu_v`` stored via coalesced 32-bit
     BF16x2/FP16x2 stores.
"""

from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass
from typing import Any, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u8,
    ld_global_u32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m16n16x1_trans_b8,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

LOG2_E = 1.4426950408889634
WARP_Q_ROWS = 16
NUM_CONSUMER_WARPS = 8
CTA_Q_ROWS = NUM_CONSUMER_WARPS * WARP_Q_ROWS  # 128
STAGE_ROWS = 32
INT8_MAX = 127.0
FP8_E4M3_MAX = 448.0
# Guaranteed overflow-free for FP16 PV MMA over k=32: 32 * 4.0 * 448 = 57,344 < 65,504.
P_FP8_SCALE = 4.0
assert STAGE_ROWS * P_FP8_SCALE * FP8_E4M3_MAX < 65504.0
DEFAULT_NUM_STAGES = 3

SUPPORTED_HEAD_DIMS = (64, 128)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_DTYPE_TO_TAG: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
}
_TAG_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_TAG.items()}
_MAX_DEVICE_ORDINAL = 127
_MAX_SEQ_LEN = 1 << 20

SAGE2_PDL_ENV_VAR = "B12X_FUSED_SAGE2_DIFFUSION_ATTN_PDL"
SAGE2_STATS_COMPILE_ID = "b12x.attention.fused_sage2_diffusion_stats"
SAGE2_QUANT_COMPILE_ID = "b12x.attention.fused_sage2_diffusion_quant_kv"
SAGE2_ATTN_COMPILE_ID = "b12x.attention.fused_sage2_diffusion_attn"
SAGE2_COMPILE_VERSION = 1

_STAGE1_SPEC_LABELS = (
    "head_dim",
    "in_dtype",
    "has_key_valid",
    "use_pdl",
)
_SPEC_LABELS = (
    "head_dim",
    "in_dtype",
    "has_key_valid",
    "num_stages",
    "use_pdl",
)

_PROGRAM_CACHE: dict[tuple[Any, ...], Any] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)

_INVALID_DEVICE = object()


# ---------------------------------------------------------------------------
# Device & Static Validation Helpers
# ---------------------------------------------------------------------------


def _require_strict_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_strict_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _normalize_dtype_tag(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, str):
        if dtype not in _TAG_TO_DTYPE:
            raise ValueError(
                f"in_dtype must be one of {tuple(_TAG_TO_DTYPE)}, got {dtype!r}"
            )
        return dtype
    if dtype not in _DTYPE_TO_TAG:
        raise ValueError(f"in_dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    return _DTYPE_TO_TAG[dtype]


def _parse_cuda_device_arg(device: torch.device | str | int | None):
    if device is None:
        return None
    if isinstance(device, bool):
        return _INVALID_DEVICE
    if isinstance(device, int):
        if device < 0 or device > _MAX_DEVICE_ORDINAL:
            return _INVALID_DEVICE
        return torch.device("cuda", device)
    if isinstance(device, str):
        s = device.strip()
        if s == "cuda":
            return torch.device("cuda")
        if s.startswith("cuda:"):
            suffix = s[5:]
            if not suffix.isdigit():
                return _INVALID_DEVICE
            idx = int(suffix)
            if idx < 0 or idx > _MAX_DEVICE_ORDINAL:
                return _INVALID_DEVICE
            return torch.device("cuda", idx)
        return _INVALID_DEVICE
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return _INVALID_DEVICE
        if device.index is not None and (
            device.index < 0 or device.index > _MAX_DEVICE_ORDINAL
        ):
            return _INVALID_DEVICE
        return device
    return _INVALID_DEVICE


def _resolve_cuda_device_for_compile(
    device: torch.device | str | int | None,
    *,
    is_planning: bool,
) -> tuple[torch.device, int]:
    parsed = _parse_cuda_device_arg(device)
    if parsed is _INVALID_DEVICE:
        raise ValueError(f"Invalid CUDA device specifier: {device!r}")

    if parsed is None or parsed.index is None:
        if not torch.cuda.is_available():
            if is_planning:
                return torch.device("cuda", 0), 0
            raise RuntimeError("CUDA device is unavailable for compilation")
        idx = int(torch.cuda.current_device())
        if idx < 0 or idx > _MAX_DEVICE_ORDINAL:
            raise ValueError(f"CUDA device ordinal {idx} out of signed int8 range")
        return torch.device("cuda", idx), idx

    idx = int(parsed.index)
    if torch.cuda.is_available():
        count = int(torch.cuda.device_count())
        if idx >= count:
            raise ValueError(
                f"CUDA device ordinal {idx} out of range for device_count={count}"
            )
    return torch.device("cuda", idx), idx


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` is a supported SM120/SM121 CUDA device."""
    parsed = _parse_cuda_device_arg(device)
    if parsed is _INVALID_DEVICE:
        return False
    if not torch.cuda.is_available():
        return False
    count = int(torch.cuda.device_count())
    if count <= 0:
        return False
    if isinstance(parsed, torch.device) and parsed.index is not None:
        if parsed.index < 0 or parsed.index >= count:
            return False
    return bool(default_is_supported(parsed))


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(device, env_var=SAGE2_PDL_ENV_VAR, default=False)
        )
    return _require_strict_bool(use_pdl, name="use_pdl")


def validate_sage2_spec(
    *,
    head_dim: int,
    in_dtype: torch.dtype | str = torch.bfloat16,
    has_key_valid: bool = False,
    num_stages: int = DEFAULT_NUM_STAGES,
    use_pdl: bool = False,
) -> tuple[int, str, bool, int, bool]:
    """Validate static compile-time parameters and return pure-POD spec key."""
    d = _require_strict_int(head_dim, name="head_dim")
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {d}")
    dtype_tag = _normalize_dtype_tag(in_dtype)
    kv_mask_flag = _require_strict_bool(has_key_valid, name="has_key_valid")
    stages = _require_strict_int(num_stages, name="num_stages")
    if stages < 2 or stages > 4:
        raise ValueError(f"num_stages must be in [2, 4], got {stages}")
    pdl_flag = _require_strict_bool(use_pdl, name="use_pdl")
    return (d, dtype_tag, kv_mask_flag, stages, pdl_flag)


# ---------------------------------------------------------------------------
# Inline PTX Intrinsics
# ---------------------------------------------------------------------------


@dsl_user_op
def _ptr_to_i64(ptr: cute.Pointer, *, loc=None, ip=None) -> Int64:
    """Convert a CuTe global pointer to an Int64 byte address."""
    return Int64(llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _s32_to_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    """Convert signed Int32 to Float32 using cvt.rn.f32.s32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f32.s32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _exp2_approx_ftz_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_nan_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_f32x4_to_s8x4(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Round-to-nearest-even 4 FP32 values, clamp to [-127, 127], pack as s8x4 u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (f0, f1, f2, f3)],
            """
            {
                .reg .s32 i0, i1, i2, i3;
                .reg .u32 b0, b1, b2, b3;
                cvt.rni.s32.f32 i0, $1;
                cvt.rni.s32.f32 i1, $2;
                cvt.rni.s32.f32 i2, $3;
                cvt.rni.s32.f32 i3, $4;
                min.s32 i0, i0, 127;
                max.s32 i0, i0, -127;
                min.s32 i1, i1, 127;
                max.s32 i1, i1, -127;
                min.s32 i2, i2, 127;
                max.s32 i2, i2, -127;
                min.s32 i3, i3, 127;
                max.s32 i3, i3, -127;
                and.b32 b0, i0, 255;
                and.b32 b1, i1, 255;
                and.b32 b2, i2, 255;
                and.b32 b3, i3, 255;
                shl.b32 b1, b1, 8;
                shl.b32 b2, b2, 16;
                shl.b32 b3, b3, 24;
                or.b32 b0, b0, b1;
                or.b32 b2, b2, b3;
                or.b32 $0, b0, b2;
            }
            """,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_m16n8k32_s32_s8(
    d0: Int32,
    d1: Int32,
    d2: Int32,
    d3: Int32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Int32, Int32, Int32, Int32]:
    """Full-rate SM120 INT8 warp MMA ``m16n8k32`` with exact INT32 accumulators."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Int32(d0).ir_value(loc=loc, ip=ip),
            Int32(d1).ir_value(loc=loc, ip=ip),
            Int32(d2).ir_value(loc=loc, ip=ip),
            Int32(d3).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
        {$0, $1, $2, $3},
        {$4, $5, $6, $7},
        {$8, $9},
        {$10, $11, $12, $13};
        """,
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    r1 = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    r2 = llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)
    r3 = llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)
    return Int32(r0), Int32(r1), Int32(r2), Int32(r3)


@dsl_user_op
def _mma_m16n8k32_f16_e4m3(
    d0: Uint32,
    d1: Uint32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32]:
    """Full-rate SM120 FP8 E4M3 warp MMA ``m16n8k32`` with packed FP16x2 accumulators."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1, d0, d1)],
        """
        mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
        {$0, $1},
        {$2, $3, $4, $5},
        {$6, $7},
        {$0, $1};
        """,
        "=r,=r,r,r,r,r,r,r,0,1",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    r1 = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(r0), Uint32(r1)


@cute.jit
def _unpack_u32_to_f32x2(word: Uint32, in_dtype: cutlass.Constexpr):
    if const_expr(in_dtype == "bf16"):
        return u32_as_f32(word << Uint32(16)), u32_as_f32(word & Uint32(0xFFFF0000))
    return f16x2_to_f32x2(word)


@cute.jit
def _pack_f32x2_to_u32(a: Float32, b: Float32, in_dtype: cutlass.Constexpr) -> Uint32:
    if const_expr(in_dtype == "bf16"):
        return pack_f32x2_to_bf16x2(a, b)
    return pack_f32x2_to_f16x2(a, b)


# ---------------------------------------------------------------------------
# Stage 1A: Per-Head K Mean + V Mean / Per-Channel Scale Kernel
# ---------------------------------------------------------------------------


def _make_stats_smem_cls(rows_per_step: int, head_dim: int):
    total_floats = rows_per_step * head_dim

    class StatsSharedStorage:
        pass

    StatsSharedStorage.__annotations__ = {
        "s_sum": cute.struct.Align[cute.struct.MemRange[Float32, total_floats], 16],
        "s_min": cute.struct.Align[cute.struct.MemRange[Float32, total_floats], 16],
        "s_max": cute.struct.Align[cute.struct.MemRange[Float32, total_floats], 16],
        "s_cnt": cute.struct.Align[cute.struct.MemRange[Int32, rows_per_step], 16],
    }
    return cute.struct(StatsSharedStorage)


class _Sage2KVStatsKernel:
    """Single-pass coalesced per-head K mean and V mean/per-channel-scale reduction."""

    def __init__(
        self,
        *,
        head_dim: int,
        in_dtype: str,
        has_key_valid: bool,
        use_pdl: bool,
    ):
        self.head_dim = int(head_dim)
        self.in_dtype = str(in_dtype)
        self.has_key_valid = bool(has_key_valid)
        self.use_pdl = bool(use_pdl)
        self.pairs_per_row = self.head_dim // 2  # 64 for D=128, 32 for D=64
        self.rows_per_step = 256 // self.pairs_per_row  # 4 for D=128, 8 for D=64
        self._smem_cls = None

    def _get_smem_cls(self):
        if self._smem_cls is None:
            self._smem_cls = _make_stats_smem_cls(self.rows_per_step, self.head_dim)
        return self._smem_cls

    @cute.jit
    def __call__(
        self,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        key_valid_ptr: cute.Pointer,
        mu_k_ptr: cute.Pointer,
        mu_v_ptr: cute.Pointer,
        scale_v_ptr: cute.Pointer,
        inv_scale_v_ptr: cute.Pointer,
        seq_kv: Int32,
        num_kv_heads: Int32,
        batch_size: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            k_ptr,
            v_ptr,
            key_valid_ptr,
            mu_k_ptr,
            mu_v_ptr,
            scale_v_ptr,
            inv_scale_v_ptr,
            seq_kv,
            num_kv_heads,
        ).launch(
            grid=(2, num_kv_heads, batch_size),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        key_valid_ptr: cute.Pointer,
        mu_k_ptr: cute.Pointer,
        mu_v_ptr: cute.Pointer,
        scale_v_ptr: cute.Pointer,
        inv_scale_v_ptr: cute.Pointer,
        seq_kv: Int32,
        num_kv_heads: Int32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid = cute.arch.thread_idx()[0]
        is_v = cute.arch.block_idx()[0]
        kv_head = cute.arch.block_idx()[1]
        batch_idx = cute.arch.block_idx()[2]

        D = const_expr(self.head_dim)
        PPR = const_expr(self.pairs_per_row)
        RPS = const_expr(self.rows_per_step)
        pair_col = tid % Int32(PPR)
        row_slot = tid // Int32(PPR)

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_smem_cls())
        s_sum = storage.s_sum.get_tensor(cute.make_layout((RPS, D), stride=(D, 1)))
        s_min = storage.s_min.get_tensor(cute.make_layout((RPS, D), stride=(D, 1)))
        s_max = storage.s_max.get_tensor(cute.make_layout((RPS, D), stride=(D, 1)))
        s_cnt = storage.s_cnt.get_tensor(cute.make_layout((RPS,), stride=(1,)))

        src_base = cutlass.select_(
            is_v == Int32(0),
            _ptr_to_i64(k_ptr),
            _ptr_to_i64(v_ptr),
        )
        tok_stride_b = Int64(num_kv_heads) * Int64(D * 2)
        head_base_b = (
            Int64(batch_idx) * Int64(seq_kv) * tok_stride_b
            + Int64(kv_head) * Int64(D * 2)
            + Int64(pair_col * 4)
        )
        kv_valid_base = _ptr_to_i64(key_valid_ptr) + Int64(batch_idx) * Int64(seq_kv)

        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        mn0 = Float32(3.402823466e38)
        mn1 = Float32(3.402823466e38)
        mx0 = Float32(-3.402823466e38)
        mx1 = Float32(-3.402823466e38)
        cnt = Int32(0)

        t = row_slot
        while t < seq_kv:
            valid = Int32(1)
            if const_expr(self.has_key_valid):
                valid = Int32(ld_global_u8(kv_valid_base + Int64(t)) != Uint8(0))
            if valid != Int32(0):
                w = ld_global_u32(src_base + head_base_b + Int64(t) * tok_stride_b)
                f0, f1 = _unpack_u32_to_f32x2(w, self.in_dtype)
                acc0 = acc0 + f0
                acc1 = acc1 + f1
                if is_v != Int32(0):
                    mn0 = fmin_f32(mn0, f0)
                    mn1 = fmin_f32(mn1, f1)
                    mx0 = fmax_f32(mx0, f0)
                    mx1 = fmax_f32(mx1, f1)
                cnt = cnt + Int32(1)
            t = t + Int32(RPS)

        c0 = pair_col * Int32(2)
        s_sum[row_slot, c0] = acc0
        s_sum[row_slot, c0 + Int32(1)] = acc1
        if is_v != Int32(0):
            s_min[row_slot, c0] = mn0
            s_min[row_slot, c0 + Int32(1)] = mn1
            s_max[row_slot, c0] = mx0
            s_max[row_slot, c0 + Int32(1)] = mx1
        if pair_col == Int32(0):
            s_cnt[row_slot] = cnt

        cute.arch.sync_threads()

        if tid < Int32(D):
            tot_cnt = Int32(0)
            tot_sum = Float32(0.0)
            tot_min = Float32(3.402823466e38)
            tot_max = Float32(-3.402823466e38)
            for r in cutlass.range_constexpr(RPS):
                tot_cnt = tot_cnt + s_cnt[r]
                tot_sum = tot_sum + s_sum[r, tid]
                if is_v != Int32(0):
                    tot_min = fmin_f32(tot_min, s_min[r, tid])
                    tot_max = fmax_f32(tot_max, s_max[r, tid])

            has_valid = tot_cnt > Int32(0)
            mu = cutlass.select_(
                has_valid,
                tot_sum
                / _s32_to_f32(Int32(cutlass.select_(has_valid, tot_cnt, Int32(1)))),
                Float32(0.0),
            )
            out_off = (
                (Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head)) * Int64(D)
                + Int64(tid)
            ) * Int64(4)
            if is_v == Int32(0):
                st_global_f32(_ptr_to_i64(mu_k_ptr) + out_off, mu)
            else:
                amax = cutlass.select_(
                    has_valid,
                    fmax_f32(tot_max - mu, mu - tot_min),
                    Float32(0.0),
                )
                nz = amax > Float32(0.0)
                sv = cutlass.select_(
                    nz, amax * Float32(1.0 / FP8_E4M3_MAX), Float32(1.0)
                )
                inv_sv = cutlass.select_(nz, Float32(FP8_E4M3_MAX) / amax, Float32(0.0))
                st_global_f32(_ptr_to_i64(mu_v_ptr) + out_off, mu)
                st_global_f32(_ptr_to_i64(scale_v_ptr) + out_off, sv)
                st_global_f32(_ptr_to_i64(inv_scale_v_ptr) + out_off, inv_sv)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Stage 1B: Per-32-Row Tile K-Smooth->INT8 & V-Smooth->FP8 Quantization Kernel
# ---------------------------------------------------------------------------


def _make_quant_smem_cls():
    class QuantSharedStorage:
        pass

    QuantSharedStorage.__annotations__ = {
        "warp_amax": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
        "row_valid": cute.struct.Align[cute.struct.MemRange[Int32, STAGE_ROWS], 16],
    }
    return cute.struct(QuantSharedStorage)


class _Sage2QuantKVKernel:
    """Smooth and quantize 32-row K tiles to INT8 and V tiles to E4M3 FP8."""

    def __init__(
        self,
        *,
        head_dim: int,
        in_dtype: str,
        has_key_valid: bool,
        use_pdl: bool,
    ):
        self.head_dim = int(head_dim)
        self.in_dtype = str(in_dtype)
        self.has_key_valid = bool(has_key_valid)
        self.use_pdl = bool(use_pdl)
        self.chunks_per_lane = self.head_dim // 32  # 4 for D=128, 2 for D=64
        self._smem_cls = None

    def _get_smem_cls(self):
        if self._smem_cls is None:
            self._smem_cls = _make_quant_smem_cls()
        return self._smem_cls

    @cute.jit
    def __call__(
        self,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        key_valid_ptr: cute.Pointer,
        mu_k_ptr: cute.Pointer,
        mu_v_ptr: cute.Pointer,
        inv_scale_v_ptr: cute.Pointer,
        k_int8_ptr: cute.Pointer,
        scale_k_ptr: cute.Pointer,
        v_fp8_ptr: cute.Pointer,
        tile_mask_ptr: cute.Pointer,
        seq_kv: Int32,
        seq_kv_pad: Int32,
        num_k_tiles: Int32,
        num_kv_heads: Int32,
        batch_size: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            k_ptr,
            v_ptr,
            key_valid_ptr,
            mu_k_ptr,
            mu_v_ptr,
            inv_scale_v_ptr,
            k_int8_ptr,
            scale_k_ptr,
            v_fp8_ptr,
            tile_mask_ptr,
            seq_kv,
            seq_kv_pad,
            num_k_tiles,
            num_kv_heads,
        ).launch(
            grid=(num_k_tiles, num_kv_heads, batch_size),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        key_valid_ptr: cute.Pointer,
        mu_k_ptr: cute.Pointer,
        mu_v_ptr: cute.Pointer,
        inv_scale_v_ptr: cute.Pointer,
        k_int8_ptr: cute.Pointer,
        scale_k_ptr: cute.Pointer,
        v_fp8_ptr: cute.Pointer,
        tile_mask_ptr: cute.Pointer,
        seq_kv: Int32,
        seq_kv_pad: Int32,
        num_k_tiles: Int32,
        num_kv_heads: Int32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid = cute.arch.thread_idx()[0]
        tile_idx = cute.arch.block_idx()[0]
        kv_head = cute.arch.block_idx()[1]
        batch_idx = cute.arch.block_idx()[2]

        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        row_in_tile = tid >> Int32(2)  # 0..31
        quad_lane = tid & Int32(3)  # 0..3
        row_abs = tile_idx * Int32(STAGE_ROWS) + row_in_tile

        D = const_expr(self.head_dim)
        CPL = const_expr(self.chunks_per_lane)

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_smem_cls())
        s_warp_amax = storage.warp_amax.get_tensor(cute.make_layout((4,), stride=(1,)))
        s_row_valid = storage.row_valid.get_tensor(
            cute.make_layout((STAGE_ROWS,), stride=(1,))
        )

        row_valid = Int32(row_abs < seq_kv)
        if const_expr(self.has_key_valid):
            if row_valid != Int32(0):
                kv_flag = ld_global_u8(
                    _ptr_to_i64(key_valid_ptr)
                    + Int64(batch_idx) * Int64(seq_kv)
                    + Int64(row_abs)
                )
                row_valid = Int32(kv_flag != Uint8(0))
            if quad_lane == Int32(0):
                s_row_valid[row_in_tile] = row_valid

        tok_stride_b = Int64(num_kv_heads) * Int64(D * 2)
        src_row_off = (
            Int64(batch_idx) * Int64(seq_kv) + Int64(row_abs)
        ) * tok_stride_b + Int64(kv_head) * Int64(D * 2)
        k_src_base = _ptr_to_i64(k_ptr) + src_row_off
        v_src_base = _ptr_to_i64(v_ptr) + src_row_off

        stat_head_off = (
            Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head)
        ) * Int64(D * 4)
        mu_k_base = _ptr_to_i64(mu_k_ptr) + stat_head_off
        mu_v_base = _ptr_to_i64(mu_v_ptr) + stat_head_off
        inv_sv_base = _ptr_to_i64(inv_scale_v_ptr) + stat_head_off

        dst_row_off = (
            (Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head))
            * Int64(seq_kv_pad)
            + Int64(row_abs)
        ) * Int64(D)
        k_dst_base = _ptr_to_i64(k_int8_ptr) + dst_row_off
        v_dst_base = _ptr_to_i64(v_fp8_ptr) + dst_row_off

        # Step A: Load K, subtract mu_k, compute per-32-row tile amax.
        k_buf = cute.make_rmem_tensor(
            cute.make_layout((CPL * 8,), stride=(1,)), Float32
        )
        local_amax = Float32(0.0)
        for c in cutlass.range_constexpr(CPL):
            col = Int32(c * 32) + quad_lane * Int32(8)
            if row_valid != Int32(0):
                w0, w1, w2, w3 = ld_global_v4_u32(k_src_base + Int64(col * Int32(2)))
                m0, m1, m2, m3 = ld_global_v4_f32(mu_k_base + Int64(col * Int32(4)))
                m4, m5, m6, m7 = ld_global_v4_f32(
                    mu_k_base + Int64((col + Int32(4)) * Int32(4))
                )
                f0, f1 = _unpack_u32_to_f32x2(w0, self.in_dtype)
                f2, f3 = _unpack_u32_to_f32x2(w1, self.in_dtype)
                f4, f5 = _unpack_u32_to_f32x2(w2, self.in_dtype)
                f6, f7 = _unpack_u32_to_f32x2(w3, self.in_dtype)
                f0 = f0 - m0
                f1 = f1 - m1
                f2 = f2 - m2
                f3 = f3 - m3
                f4 = f4 - m4
                f5 = f5 - m5
                f6 = f6 - m6
                f7 = f7 - m7
                k_buf[c * 8 + 0] = f0
                k_buf[c * 8 + 1] = f1
                k_buf[c * 8 + 2] = f2
                k_buf[c * 8 + 3] = f3
                k_buf[c * 8 + 4] = f4
                k_buf[c * 8 + 5] = f5
                k_buf[c * 8 + 6] = f6
                k_buf[c * 8 + 7] = f7
                a01 = fmax_f32(fabs_f32(f0), fabs_f32(f1))
                a23 = fmax_f32(fabs_f32(f2), fabs_f32(f3))
                a45 = fmax_f32(fabs_f32(f4), fabs_f32(f5))
                a67 = fmax_f32(fabs_f32(f6), fabs_f32(f7))
                local_amax = fmax_f32(
                    local_amax, fmax_f32(fmax_f32(a01, a23), fmax_f32(a45, a67))
                )
            else:
                for i in cutlass.range_constexpr(8):
                    k_buf[c * 8 + i] = Float32(0.0)

        wmax = local_amax
        wmax = fmax_f32(wmax, cute.arch.shuffle_sync_bfly(wmax, offset=16))
        wmax = fmax_f32(wmax, cute.arch.shuffle_sync_bfly(wmax, offset=8))
        wmax = fmax_f32(wmax, cute.arch.shuffle_sync_bfly(wmax, offset=4))
        wmax = fmax_f32(wmax, cute.arch.shuffle_sync_bfly(wmax, offset=2))
        wmax = fmax_f32(wmax, cute.arch.shuffle_sync_bfly(wmax, offset=1))
        if lane == Int32(0):
            s_warp_amax[warp] = wmax

        cute.arch.sync_threads()

        tile_amax = fmax_f32(
            fmax_f32(s_warp_amax[0], s_warp_amax[1]),
            fmax_f32(s_warp_amax[2], s_warp_amax[3]),
        )
        nz = tile_amax > Float32(0.0)
        k_scale = cutlass.select_(nz, tile_amax * Float32(1.0 / INT8_MAX), Float32(1.0))
        inv_ks = cutlass.select_(nz, Float32(INT8_MAX) / tile_amax, Float32(0.0))

        if tid == Int32(0):
            sk_off = (
                (Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head))
                * Int64(num_k_tiles)
                + Int64(tile_idx)
            ) * Int64(4)
            st_global_f32(_ptr_to_i64(scale_k_ptr) + sk_off, k_scale)
            if const_expr(self.has_key_valid):
                if kv_head == Int32(0):
                    mask_bits = Uint32(0)
                    for r in cutlass.range_constexpr(STAGE_ROWS):
                        if s_row_valid[r] != Int32(0):
                            mask_bits = mask_bits | (Uint32(1) << Uint32(r))
                    mk_off = (
                        Int64(batch_idx) * Int64(num_k_tiles) + Int64(tile_idx)
                    ) * Int64(4)
                    st_global_u32(_ptr_to_i64(tile_mask_ptr) + mk_off, mask_bits)

        for c in cutlass.range_constexpr(CPL):
            col = Int32(c * 32) + quad_lane * Int32(8)
            if row_valid != Int32(0):
                q0 = _cvt_f32x4_to_s8x4(
                    k_buf[c * 8 + 0] * inv_ks,
                    k_buf[c * 8 + 1] * inv_ks,
                    k_buf[c * 8 + 2] * inv_ks,
                    k_buf[c * 8 + 3] * inv_ks,
                )
                q1 = _cvt_f32x4_to_s8x4(
                    k_buf[c * 8 + 4] * inv_ks,
                    k_buf[c * 8 + 5] * inv_ks,
                    k_buf[c * 8 + 6] * inv_ks,
                    k_buf[c * 8 + 7] * inv_ks,
                )
                st_global_v2_u32(k_dst_base + Int64(col), q0, q1)
            else:
                st_global_v2_u32(k_dst_base + Int64(col), Uint32(0), Uint32(0))

        # Step B: Smooth V by mu_v and quantize per-channel to E4M3 FP8.
        for c in cutlass.range_constexpr(CPL):
            col = Int32(c * 32) + quad_lane * Int32(8)
            if row_valid != Int32(0):
                w0, w1, w2, w3 = ld_global_v4_u32(v_src_base + Int64(col * Int32(2)))
                mv0, mv1, mv2, mv3 = ld_global_v4_f32(mu_v_base + Int64(col * Int32(4)))
                mv4, mv5, mv6, mv7 = ld_global_v4_f32(
                    mu_v_base + Int64((col + Int32(4)) * Int32(4))
                )
                is0, is1, is2, is3 = ld_global_v4_f32(
                    inv_sv_base + Int64(col * Int32(4))
                )
                is4, is5, is6, is7 = ld_global_v4_f32(
                    inv_sv_base + Int64((col + Int32(4)) * Int32(4))
                )
                v0, v1 = _unpack_u32_to_f32x2(w0, self.in_dtype)
                v2, v3 = _unpack_u32_to_f32x2(w1, self.in_dtype)
                v4, v5 = _unpack_u32_to_f32x2(w2, self.in_dtype)
                v6, v7 = _unpack_u32_to_f32x2(w3, self.in_dtype)
                e0 = cvt_f32x4_to_e4m3x4(
                    (v0 - mv0) * is0,
                    (v1 - mv1) * is1,
                    (v2 - mv2) * is2,
                    (v3 - mv3) * is3,
                )
                e1 = cvt_f32x4_to_e4m3x4(
                    (v4 - mv4) * is4,
                    (v5 - mv5) * is5,
                    (v6 - mv6) * is6,
                    (v7 - mv7) * is7,
                )
                st_global_v2_u32(v_dst_base + Int64(col), e0, e1)
            else:
                st_global_v2_u32(v_dst_base + Int64(col), Uint32(0), Uint32(0))

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Stage 2: 12-Warp SM120 Warp-Specialized SageAttention2++ Main Kernel
# ---------------------------------------------------------------------------


def _make_attn_smem_cls(num_stages: int, head_dim: int):
    stage_half_bytes = STAGE_ROWS * head_dim
    stage_bytes = 2 * stage_half_bytes
    payload_bytes = num_stages * stage_bytes

    class AttnSharedStorage:
        pass

    AttnSharedStorage.__annotations__ = {
        "full_k": cute.struct.MemRange[cutlass.Int64, num_stages],
        "full_v": cute.struct.MemRange[cutlass.Int64, num_stages],
        "empty_k": cute.struct.MemRange[cutlass.Int64, num_stages],
        "empty_v": cute.struct.MemRange[cutlass.Int64, num_stages],
        "payload": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, payload_bytes], 16
        ],
    }
    return cute.struct(AttnSharedStorage)


@cute.jit
def _swiz_for_row(row: Int32, head_dim: cutlass.Constexpr) -> Int32:
    if const_expr(head_dim == 128):
        return row & Int32(7)
    return (row >> Int32(1)) & Int32(3)


@cute.jit
def _run_kv_producer_half(
    lane: Int32,
    warp_sub: Int32,  # 0 -> stage rows 0..15, 1 -> stage rows 16..31
    src_head_base: Int64,  # byte address of [S_pad, D] plane for (b, kv_head)
    ntiles: Int32,
    num_stages: cutlass.Constexpr,
    head_dim: cutlass.Constexpr,
    plane_offset_bytes: cutlass.Constexpr,
    payload_base_addr: Int32,
    full_mbar,
    empty_mbar,
):
    """Stream 16 contiguous K-INT8 or V-FP8 rows per warp into XOR-swizzled SMEM."""
    D = const_expr(head_dim)
    chunks_per_row = const_expr(D // 16)  # 8 for D=128, 4 for D=64
    chunks_per_lane = const_expr(chunks_per_row // 2)  # 4 for D=128, 2 for D=64
    stage_bytes = const_expr(2 * STAGE_ROWS * D)

    local_row = lane >> Int32(1)  # 0..15
    half = lane & Int32(1)  # 0 or 1
    row_in_stage = warp_sub * Int32(16) + local_row
    row_swiz = _swiz_for_row(row_in_stage, D)
    chunk_base = half * Int32(chunks_per_lane)
    lane_col_off = Int64(half) * Int64(D // 2)

    t = Int32(0)
    while t < ntiles:
        buf = t % Int32(num_stages)
        use = t // Int32(num_stages)
        if t >= Int32(num_stages):
            cute.arch.mbarrier_wait(empty_mbar + buf, phase=(use - Int32(1)) & Int32(1))

        row_abs = t * Int32(STAGE_ROWS) + row_in_stage
        g_row_ptr = src_head_base + Int64(row_abs) * Int64(D) + lane_col_off
        stage_base = (
            payload_base_addr + buf * Int32(stage_bytes) + Int32(plane_offset_bytes)
        )
        for c in cutlass.range_constexpr(chunks_per_lane):
            w0, w1, w2, w3 = ld_global_v4_u32(g_row_ptr + Int64(c * 16))
            st_shared_v4_u32(
                stage_base
                + (
                    row_in_stage * Int32(chunks_per_row)
                    + ((chunk_base + Int32(c)) ^ row_swiz)
                )
                * Int32(16),
                w0,
                w1,
                w2,
                w3,
            )
        cute.arch.mbarrier_arrive(full_mbar + buf)
        t = t + Int32(1)


@cute.jit
def _qk_ldmatrix_i8mma_s32(
    frag_S: cute.Tensor,
    q_i8_regs: cute.Tensor,
    qk_sl0: Float32,
    qk_sl1: Float32,
    sK_base: Int32,
    lane: Int32,
    sub: cutlass.Constexpr,
    head_dim: cutlass.Constexpr,
):
    """Compute ``frag_S[sub, 0..7] = (Q_i8 @ K_i8[sub*16 : sub*16+16]^T) * qk_scale_log2``."""
    D = const_expr(head_dim)
    chunks_per_row = const_expr(D // 16)
    k32_steps = const_expr(D // 32)

    mat = lane // Int32(8)
    k_row = Int32(sub * 16) + (mat & Int32(1)) * Int32(8) + (lane & Int32(7))
    chunk_off = mat >> Int32(1)
    k_swiz = _swiz_for_row(k_row, D)

    s0 = Int32(0)
    s1 = Int32(0)
    s2 = Int32(0)
    s3 = Int32(0)
    s4 = Int32(0)
    s5 = Int32(0)
    s6 = Int32(0)
    s7 = Int32(0)
    for k32 in cutlass.range_constexpr(k32_steps):
        chunk = Int32(k32 * 2) + chunk_off
        r0, r1, r2, r3 = ldmatrix_m8n8x4_b16(
            sK_base + (k_row * Int32(chunks_per_row) + (chunk ^ k_swiz)) * Int32(16)
        )
        s0, s1, s2, s3 = _mma_m16n8k32_s32_s8(
            s0,
            s1,
            s2,
            s3,
            q_i8_regs[k32, 0],
            q_i8_regs[k32, 1],
            q_i8_regs[k32, 2],
            q_i8_regs[k32, 3],
            r0,
            r2,
        )
        s4, s5, s6, s7 = _mma_m16n8k32_s32_s8(
            s4,
            s5,
            s6,
            s7,
            q_i8_regs[k32, 0],
            q_i8_regs[k32, 1],
            q_i8_regs[k32, 2],
            q_i8_regs[k32, 3],
            r1,
            r3,
        )
    sp0 = (qk_sl0, qk_sl0)
    sp1 = (qk_sl1, qk_sl1)
    f0, f1 = cute.arch.mul_packed_f32x2((_s32_to_f32(s0), _s32_to_f32(s1)), sp0)
    f2, f3 = cute.arch.mul_packed_f32x2((_s32_to_f32(s2), _s32_to_f32(s3)), sp1)
    f4, f5 = cute.arch.mul_packed_f32x2((_s32_to_f32(s4), _s32_to_f32(s5)), sp0)
    f6, f7 = cute.arch.mul_packed_f32x2((_s32_to_f32(s6), _s32_to_f32(s7)), sp1)
    frag_S[sub, 0] = f0
    frag_S[sub, 1] = f1
    frag_S[sub, 2] = f2
    frag_S[sub, 3] = f3
    frag_S[sub, 4] = f4
    frag_S[sub, 5] = f5
    frag_S[sub, 6] = f6
    frag_S[sub, 7] = f7


@cute.jit
def _pv_ldmatrix_trans_fp8mma_f16(
    o_frag: cute.Tensor,
    p_fp8_regs: cute.Tensor,
    sV_base: Int32,
    lane: Int32,
    head_dim: cutlass.Constexpr,
):
    """Compute ``O_f32 += fp32(P_e4m3 @ V_e4m3)`` via full-rate FP16-accum SM120 MMA."""
    D = const_expr(head_dim)
    num_mma_d = const_expr(D // 16)  # 8 for D=128, 4 for D=64
    chunks_per_row = const_expr(D // 16)

    lane16 = lane & Int32(15)
    lane_row = (
        (lane16 & Int32(0x1))
        | ((lane16 & Int32(0x4)) >> Int32(1))
        | ((lane16 & Int32(0x8)) >> Int32(1))
        | ((lane16 & Int32(0x2)) << Int32(2))
    )
    v_swiz = _swiz_for_row(lane_row, D)
    row_lo_off = lane_row * Int32(chunks_per_row)
    row_hi_off = (lane_row + Int32(16)) * Int32(chunks_per_row)
    p0 = p_fp8_regs[0]
    p1 = p_fp8_regs[1]
    p2 = p_fp8_regs[2]
    p3 = p_fp8_regs[3]
    z = Uint32(0)
    for mma_d in cutlass.range_constexpr(num_mma_d):
        c_swiz = Int32(mma_d) ^ v_swiz
        b0_lo, b0_hi = ldmatrix_m16n16x1_trans_b8(
            sV_base + (row_lo_off + c_swiz) * Int32(16)
        )
        b1_lo, b1_hi = ldmatrix_m16n16x1_trans_b8(
            sV_base + (row_hi_off + c_swiz) * Int32(16)
        )
        h0, h1 = _mma_m16n8k32_f16_e4m3(z, z, p0, p1, p2, p3, b0_lo, b1_lo)
        h2, h3 = _mma_m16n8k32_f16_e4m3(z, z, p0, p1, p2, p3, b0_hi, b1_hi)
        f0, f1 = f16x2_to_f32x2(h0)
        f2, f3 = f16x2_to_f32x2(h1)
        f4, f5 = f16x2_to_f32x2(h2)
        f6, f7 = f16x2_to_f32x2(h3)
        o_frag[mma_d, 0] = o_frag[mma_d, 0] + f0
        o_frag[mma_d, 1] = o_frag[mma_d, 1] + f1
        o_frag[mma_d, 2] = o_frag[mma_d, 2] + f2
        o_frag[mma_d, 3] = o_frag[mma_d, 3] + f3
        o_frag[mma_d, 4] = o_frag[mma_d, 4] + f4
        o_frag[mma_d, 5] = o_frag[mma_d, 5] + f5
        o_frag[mma_d, 6] = o_frag[mma_d, 6] + f6
        o_frag[mma_d, 7] = o_frag[mma_d, 7] + f7


@cute.jit
def _update_mdo_pack_p_fp8_32(
    s_frag: cute.Tensor,
    o_frag: cute.Tensor,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    p_fp8_regs: cute.Tensor,
    num_mma_d: cutlass.Constexpr,
):
    """Online softmax update over 32 keys + E4M3 packing for PV MMA."""
    p_scale = Float32(P_FP8_SCALE)
    for row_slot in cutlass.range_constexpr(2):
        r0 = row_slot * 2
        r1 = r0 + 1
        r4 = r0 + 4
        r5 = r0 + 5
        m_prev = m_frag[row_slot]
        m_new = m_prev
        for sub in cutlass.range_constexpr(2):
            m_loc = _max_nan_f32(
                _max_nan_f32(s_frag[sub, r0], s_frag[sub, r1]),
                _max_nan_f32(s_frag[sub, r4], s_frag[sub, r5]),
            )
            m_new = _max_nan_f32(m_new, m_loc)
        m_new = _max_nan_f32(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=2))
        m_new = _max_nan_f32(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=1))

        has_mass = m_new != -Float32.inf
        if m_new > m_prev and m_prev != -Float32.inf:
            scale_term = _exp2_approx_ftz_f32(m_prev - m_new)
            d_frag[row_slot] = d_frag[row_slot] * scale_term
            sp = (scale_term, scale_term)
            for mma_d in cutlass.range_constexpr(num_mma_d):
                o0, o1 = cute.arch.mul_packed_f32x2(
                    (o_frag[mma_d, r0], o_frag[mma_d, r1]), sp
                )
                o4, o5 = cute.arch.mul_packed_f32x2(
                    (o_frag[mma_d, r4], o_frag[mma_d, r5]), sp
                )
                o_frag[mma_d, r0] = o0
                o_frag[mma_d, r1] = o1
                o_frag[mma_d, r4] = o4
                o_frag[mma_d, r5] = o5

        d_loc = Float32(0.0)
        for sub in cutlass.range_constexpr(2):
            p0 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r0] - m_new), Float32(0.0)
            )
            p1 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r1] - m_new), Float32(0.0)
            )
            p2 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r4] - m_new), Float32(0.0)
            )
            p3 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r5] - m_new), Float32(0.0)
            )
            d_loc = d_loc + ((p0 + p1) + (p2 + p3))
            p_fp8_regs[row_slot + 2 * sub] = cvt_f32x4_to_e4m3x4(
                p0 * p_scale,
                p1 * p_scale,
                p2 * p_scale,
                p3 * p_scale,
            )
        d_loc = d_loc + cute.arch.shuffle_sync_bfly(d_loc, offset=2)
        d_loc = d_loc + cute.arch.shuffle_sync_bfly(d_loc, offset=1)
        d_frag[row_slot] = d_frag[row_slot] + d_loc
        m_frag[row_slot] = m_new


class FusedSage2DiffusionAttnKernel:
    """SM120 12-warp bidirectional SageAttention2++ (INT8-QK + FP8-PV) kernel."""

    def __init__(
        self,
        *,
        head_dim: int = 128,
        in_dtype: str = "bf16",
        has_key_valid: bool = False,
        num_stages: int = DEFAULT_NUM_STAGES,
        use_pdl: bool = False,
    ):
        self.head_dim = int(head_dim)
        self.in_dtype = str(in_dtype)
        self.has_key_valid = bool(has_key_valid)
        self.num_stages = int(num_stages)
        self.use_pdl = bool(use_pdl)
        self._smem_cls = None

    def _get_smem_cls(self):
        if self._smem_cls is None:
            self._smem_cls = _make_attn_smem_cls(self.num_stages, self.head_dim)
        return self._smem_cls

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        k_int8_ptr: cute.Pointer,
        scale_k_ptr: cute.Pointer,
        v_fp8_ptr: cute.Pointer,
        scale_v_ptr: cute.Pointer,
        mu_v_ptr: cute.Pointer,
        tile_mask_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        seq_q: Int32,
        seq_kv: Int32,
        seq_kv_pad: Int32,
        num_k_tiles: Int32,
        num_q_heads: Int32,
        num_kv_heads: Int32,
        gqa_group_size: Int32,
        batch_size: Int32,
        sm_scale_log2: Float32,
        stream: cuda.CUstream,
    ):
        num_q_tiles = (seq_q + Int32(CTA_Q_ROWS - 1)) // Int32(CTA_Q_ROWS)
        self.kernel(
            q_ptr,
            k_int8_ptr,
            scale_k_ptr,
            v_fp8_ptr,
            scale_v_ptr,
            mu_v_ptr,
            tile_mask_ptr,
            o_ptr,
            seq_q,
            seq_kv,
            seq_kv_pad,
            num_k_tiles,
            num_q_heads,
            num_kv_heads,
            gqa_group_size,
            sm_scale_log2,
        ).launch(
            grid=(num_q_tiles, num_q_heads, batch_size),
            block=((NUM_CONSUMER_WARPS + 4) * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        k_int8_ptr: cute.Pointer,
        scale_k_ptr: cute.Pointer,
        v_fp8_ptr: cute.Pointer,
        scale_v_ptr: cute.Pointer,
        mu_v_ptr: cute.Pointer,
        tile_mask_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        seq_q: Int32,
        seq_kv: Int32,
        seq_kv_pad: Int32,
        num_k_tiles: Int32,
        num_q_heads: Int32,
        num_kv_heads: Int32,
        gqa_group_size: Int32,
        sm_scale_log2: Float32,
    ):
        D = const_expr(self.head_dim)
        S = const_expr(self.num_stages)
        NQW = const_expr(NUM_CONSUMER_WARPS)
        k32_steps = const_expr(D // 32)
        num_mma_d = const_expr(D // 16)
        stage_half_bytes = const_expr(STAGE_ROWS * D)
        stage_bytes = const_expr(2 * stage_half_bytes)

        tidx = cute.arch.thread_idx()[0]
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)

        q_tile_idx = cute.arch.block_idx()[0]
        q_head_idx = cute.arch.block_idx()[1]
        batch_idx = cute.arch.block_idx()[2]
        kv_head_idx = q_head_idx // gqa_group_size

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self._get_smem_cls())
        full_k_mbar = storage.full_k.data_ptr()
        full_v_mbar = storage.full_v.data_ptr()
        empty_k_mbar = storage.empty_k.data_ptr()
        empty_v_mbar = storage.empty_v.data_ptr()
        if tidx < Int32(S):
            cute.arch.mbarrier_init(full_k_mbar + tidx, Int32(64))
            cute.arch.mbarrier_init(full_v_mbar + tidx, Int32(64))
            cute.arch.mbarrier_init(empty_k_mbar + tidx, Int32(NQW * 32))
            cute.arch.mbarrier_init(empty_v_mbar + tidx, Int32(NQW * 32))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # Wait for upstream Stage 1B / external producer BEFORE any global read or write.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        payload_u8 = storage.payload.get_tensor(
            cute.make_layout((S * stage_bytes,), stride=(1,))
        )
        payload_base_addr = shared_ptr_to_u32(payload_u8.iterator)

        kv_plane_off = (
            (Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head_idx))
            * Int64(seq_kv_pad)
            * Int64(D)
        )

        if warp >= Int32(NQW) and warp < Int32(NQW + 2):
            _run_kv_producer_half(
                lane,
                warp - Int32(NQW),
                _ptr_to_i64(k_int8_ptr) + kv_plane_off,
                num_k_tiles,
                S,
                D,
                0,
                payload_base_addr,
                full_k_mbar,
                empty_k_mbar,
            )
        elif warp >= Int32(NQW + 2):
            _run_kv_producer_half(
                lane,
                warp - Int32(NQW + 2),
                _ptr_to_i64(v_fp8_ptr) + kv_plane_off,
                num_k_tiles,
                S,
                D,
                stage_half_bytes,
                payload_base_addr,
                full_v_mbar,
                empty_v_mbar,
            )
        else:
            lane_group = lane >> Int32(2)  # 0..7
            lane_quad = lane & Int32(3)  # 0..3
            lane_pair_base = Int32(2) * lane_quad
            warp_q_base = q_tile_idx * Int32(CTA_Q_ROWS) + warp * Int32(WARP_Q_ROWS)

            o_frag = cute.make_rmem_tensor(
                cute.make_layout((num_mma_d, 8), stride=(8, 1)), Float32
            )
            m_frag = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Float32)
            d_frag = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Float32)
            row_valid = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            q_local = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
            q_scale_log2 = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Float32
            )

            for row_slot in cutlass.range_constexpr(2):
                ql = warp_q_base + lane_group + Int32(8 * row_slot)
                row_valid[row_slot] = Int32(ql < seq_q)
                q_local[row_slot] = ql

            # Inline per-row symmetric INT8 quantization of Q[16, D] into registers.
            q_i8_regs = cute.make_rmem_tensor(
                cute.make_layout((k32_steps, 4), stride=(4, 1)), Uint32
            )
            q_raw_tmp = cute.make_rmem_tensor(
                cute.make_layout((k32_steps, 2, 2), stride=(4, 2, 1)), Uint32
            )
            q_base_addr = _ptr_to_i64(q_ptr)
            q_tok_stride_b = Int64(num_q_heads) * Int64(D * 2)
            q_batch_head_off = Int64(batch_idx) * Int64(seq_q) * q_tok_stride_b + Int64(
                q_head_idx
            ) * Int64(D * 2)

            for row_slot in cutlass.range_constexpr(2):
                row_b = (
                    q_base_addr
                    + q_batch_head_off
                    + Int64(q_local[row_slot]) * q_tok_stride_b
                )
                amax = Float32(0.0)
                for k32 in cutlass.range_constexpr(k32_steps):
                    for half in cutlass.range_constexpr(2):
                        col = Int32(k32 * 32 + half * 16) + Int32(4) * lane_quad
                        w0 = Uint32(0)
                        w1 = Uint32(0)
                        if row_valid[row_slot] != Int32(0):
                            w0, w1 = ld_global_v2_u32(row_b + Int64(col * Int32(2)))
                        q_raw_tmp[k32, half, 0] = w0
                        q_raw_tmp[k32, half, 1] = w1
                        f0, f1 = _unpack_u32_to_f32x2(w0, self.in_dtype)
                        f2, f3 = _unpack_u32_to_f32x2(w1, self.in_dtype)
                        amax = fmax_f32(
                            amax,
                            fmax_f32(
                                fmax_f32(fabs_f32(f0), fabs_f32(f1)),
                                fmax_f32(fabs_f32(f2), fabs_f32(f3)),
                            ),
                        )
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                nz = amax > Float32(0.0)
                q_row_scale = cutlass.select_(
                    nz, amax * Float32(1.0 / INT8_MAX), Float32(1.0)
                )
                q_scale_log2[row_slot] = q_row_scale * sm_scale_log2
                inv_qs = cutlass.select_(nz, Float32(INT8_MAX) / amax, Float32(0.0))
                for k32 in cutlass.range_constexpr(k32_steps):
                    for half in cutlass.range_constexpr(2):
                        w0 = q_raw_tmp[k32, half, 0]
                        w1 = q_raw_tmp[k32, half, 1]
                        f0, f1 = _unpack_u32_to_f32x2(w0, self.in_dtype)
                        f2, f3 = _unpack_u32_to_f32x2(w1, self.in_dtype)
                        q_i8_regs[k32, row_slot + 2 * half] = _cvt_f32x4_to_s8x4(
                            f0 * inv_qs, f1 * inv_qs, f2 * inv_qs, f3 * inv_qs
                        )

            for mma_d in cutlass.range_constexpr(num_mma_d):
                for reg_id in cutlass.range_constexpr(8):
                    o_frag[mma_d, reg_id] = Float32(0.0)
            for row_slot in cutlass.range_constexpr(2):
                m_frag[row_slot] = Float32(-Float32.inf)
                d_frag[row_slot] = Float32(0.0)

            frag_S = cute.make_rmem_tensor(
                cute.make_layout((2, 8), stride=(8, 1)), Float32
            )
            p_fp8_regs = cute.make_rmem_tensor(
                cute.make_layout((4,), stride=(1,)), Uint32
            )

            sk_head_base = _ptr_to_i64(scale_k_ptr) + (
                (Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head_idx))
                * Int64(num_k_tiles)
                * Int64(4)
            )
            mask_batch_base = _ptr_to_i64(tile_mask_ptr) + (
                Int64(batch_idx) * Int64(num_k_tiles) * Int64(4)
            )

            q_sl0 = q_scale_log2[0]
            q_sl1 = q_scale_log2[1]

            t = Int32(0)
            while t < num_k_tiles:
                buf = t % Int32(S)
                phase = (t // Int32(S)) & Int32(1)
                sK_base = payload_base_addr + buf * Int32(stage_bytes)
                sV_base = sK_base + Int32(stage_half_bytes)

                cute.arch.mbarrier_wait(full_k_mbar + buf, phase=phase)

                k_scale = ld_global_f32(sk_head_base + Int64(t) * Int64(4))
                qk_sl0 = q_sl0 * k_scale
                qk_sl1 = q_sl1 * k_scale

                tile_tokens = seq_kv - t * Int32(STAGE_ROWS)
                if tile_tokens > Int32(STAGE_ROWS):
                    tile_tokens = Int32(STAGE_ROWS)

                valid_mask = Uint32(0xFFFFFFFF)
                if const_expr(self.has_key_valid):
                    valid_mask = ld_global_u32(mask_batch_base + Int64(t) * Int64(4))

                for sub in cutlass.range_constexpr(2):
                    _qk_ldmatrix_i8mma_s32(
                        frag_S, q_i8_regs, qk_sl0, qk_sl1, sK_base, lane, sub, D
                    )
                    need_mask = tile_tokens < Int32(STAGE_ROWS)
                    if const_expr(self.has_key_valid):
                        need_mask = need_mask or (valid_mask != Uint32(0xFFFFFFFF))
                    if need_mask:
                        for reg_id in cutlass.range_constexpr(8):
                            key_rel = (
                                Int32(sub * 16)
                                + lane_pair_base
                                + Int32(8 * (reg_id // 4) + (reg_id % 2))
                            )
                            masked = key_rel >= tile_tokens
                            if const_expr(self.has_key_valid):
                                masked = masked or (
                                    ((valid_mask >> Uint32(key_rel)) & Uint32(1))
                                    == Uint32(0)
                                )
                            if masked:
                                frag_S[sub, reg_id] = Float32(-Float32.inf)

                cute.arch.sync_warp()
                cute.arch.mbarrier_arrive(empty_k_mbar + buf)

                _update_mdo_pack_p_fp8_32(
                    frag_S, o_frag, m_frag, d_frag, p_fp8_regs, num_mma_d
                )

                cute.arch.mbarrier_wait(full_v_mbar + buf, phase=phase)
                _pv_ldmatrix_trans_fp8mma_f16(o_frag, p_fp8_regs, sV_base, lane, D)
                cute.arch.sync_warp()
                cute.arch.mbarrier_arrive(empty_v_mbar + buf)

                t = t + Int32(1)

            # Epilogue: O = (O / (l * 4.0)) * s_v + mu_v -> BF16/FP16 coalesced u32 store.
            o_base_addr = _ptr_to_i64(o_ptr) + q_batch_head_off
            hv_off = (
                Int64(batch_idx) * Int64(num_kv_heads) + Int64(kv_head_idx)
            ) * Int64(D * 4)
            sv_base = _ptr_to_i64(scale_v_ptr) + hv_off
            mv_base = _ptr_to_i64(mu_v_ptr) + hv_off

            for row_slot in cutlass.range_constexpr(2):
                if row_valid[row_slot] != Int32(0):
                    m_val = m_frag[row_slot]
                    d_val = d_frag[row_slot]
                    has_finite = (d_val > Float32(0.0)) and (m_val != -Float32.inf)
                    inv_d = cutlass.select_(
                        has_finite,
                        Float32(1.0 / P_FP8_SCALE)
                        / cutlass.select_(has_finite, d_val, Float32(1.0)),
                        Float32(0.0),
                    )
                    o_row_addr = o_base_addr + Int64(q_local[row_slot]) * q_tok_stride_b
                    for mma_d in cutlass.range_constexpr(num_mma_d):
                        c0 = Int32(mma_d * 16) + lane_pair_base
                        c8 = c0 + Int32(8)
                        o0 = Float32(0.0)
                        o1 = Float32(0.0)
                        o2 = Float32(0.0)
                        o3 = Float32(0.0)
                        if has_finite:
                            sv0 = ld_global_f32(sv_base + Int64(c0 * Int32(4)))
                            sv1 = ld_global_f32(
                                sv_base + Int64((c0 + Int32(1)) * Int32(4))
                            )
                            sv2 = ld_global_f32(sv_base + Int64(c8 * Int32(4)))
                            sv3 = ld_global_f32(
                                sv_base + Int64((c8 + Int32(1)) * Int32(4))
                            )
                            mv0 = ld_global_f32(mv_base + Int64(c0 * Int32(4)))
                            mv1 = ld_global_f32(
                                mv_base + Int64((c0 + Int32(1)) * Int32(4))
                            )
                            mv2 = ld_global_f32(mv_base + Int64(c8 * Int32(4)))
                            mv3 = ld_global_f32(
                                mv_base + Int64((c8 + Int32(1)) * Int32(4))
                            )
                            o0 = o_frag[mma_d, row_slot * 2 + 0] * inv_d * sv0 + mv0
                            o1 = o_frag[mma_d, row_slot * 2 + 1] * inv_d * sv1 + mv1
                            o2 = o_frag[mma_d, row_slot * 2 + 4] * inv_d * sv2 + mv2
                            o3 = o_frag[mma_d, row_slot * 2 + 5] * inv_d * sv3 + mv3
                        st_global_u32(
                            o_row_addr + Int64(c0 * Int32(2)),
                            _pack_f32x2_to_u32(o0, o1, self.in_dtype),
                        )
                        st_global_u32(
                            o_row_addr + Int64(c8 * Int32(2)),
                            _pack_f32x2_to_u32(o2, o3, self.in_dtype),
                        )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Workspace, Compilation, Program Cache & Public Launchers
# ---------------------------------------------------------------------------


@dataclass
class Sage2Workspace:
    """Pre-allocated capture-safe scratch buffers for Stage 1 -> Stage 2."""

    mu_k: torch.Tensor  # [B, H_kv, D] f32
    mu_v: torch.Tensor  # [B, H_kv, D] f32
    scale_v: torch.Tensor  # [B, H_kv, D] f32
    inv_scale_v: torch.Tensor  # [B, H_kv, D] f32
    k_int8: torch.Tensor  # [B, H_kv, S_pad, D] int8
    scale_k: torch.Tensor  # [B, H_kv, num_k_tiles] f32
    v_fp8: torch.Tensor  # [B, H_kv, S_pad, D] uint8 (E4M3 bits)
    tile_valid_mask: torch.Tensor  # [B, num_k_tiles] int32 (uint32 bits)
    populated_seq_kv: int | None = None
    populated_has_key_valid: bool | None = None


def allocate_sage2_workspace(
    batch_size: int,
    seq_kv: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    device: torch.device | str = "cuda",
) -> Sage2Workspace:
    """Allocate capture-safe scratch buffers for SageAttention2++."""
    b = _require_strict_int(batch_size, name="batch_size")
    sk = _require_strict_int(seq_kv, name="seq_kv")
    hkv = _require_strict_int(num_kv_heads, name="num_kv_heads")
    d = _require_strict_int(head_dim, name="head_dim")
    if b < 0 or sk < 0 or hkv <= 0:
        raise ValueError(
            f"Invalid workspace dimensions: batch={b}, seq_kv={sk}, num_kv_heads={hkv}"
        )
    if d not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {d}")
    num_k_tiles = (sk + STAGE_ROWS - 1) // STAGE_ROWS if sk > 0 else 0
    seq_kv_pad = num_k_tiles * STAGE_ROWS
    return Sage2Workspace(
        mu_k=torch.empty((b, hkv, d), dtype=torch.float32, device=device),
        mu_v=torch.empty((b, hkv, d), dtype=torch.float32, device=device),
        scale_v=torch.empty((b, hkv, d), dtype=torch.float32, device=device),
        inv_scale_v=torch.empty((b, hkv, d), dtype=torch.float32, device=device),
        k_int8=torch.empty((b, hkv, seq_kv_pad, d), dtype=torch.int8, device=device),
        scale_k=torch.empty((b, hkv, num_k_tiles), dtype=torch.float32, device=device),
        v_fp8=torch.empty((b, hkv, seq_kv_pad, d), dtype=torch.uint8, device=device),
        tile_valid_mask=torch.zeros((b, num_k_tiles), dtype=torch.int32, device=device),
    )


@dataclass
class _CompiledSage2Bundle:
    stats_raw: Any
    quant_raw: Any
    attn_raw: Any
    stats_spec: KernelCompileSpec
    quant_spec: KernelCompileSpec
    attn_spec: KernelCompileSpec
    head_dim: int
    in_dtype: str
    has_key_valid: bool
    num_stages: int
    use_pdl: bool
    device_index: int


def _record_and_retain(carrier: Any) -> None:
    keys = program_keys(carrier)
    for k in keys:
        record_program(k)
    retain_program_carriers(carrier)


def _make_compile_args_stats(stream: cuda.CUstream):
    u8_p = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    u8_1 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=1)
    f32_p = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    return (
        u8_p,
        u8_p,
        u8_1,
        f32_p,
        f32_p,
        f32_p,
        f32_p,
        Int32(0),
        Int32(0),
        Int32(0),
        stream,
    )


def _make_compile_args_quant(stream: cuda.CUstream):
    u8_p = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    u8_1 = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=1)
    f32_p = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    u32_p = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=4)
    return (
        u8_p,
        u8_p,
        u8_1,
        f32_p,
        f32_p,
        f32_p,
        u8_p,
        f32_p,
        u8_p,
        u32_p,
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        stream,
    )


def _make_compile_args_attn(stream: cuda.CUstream):
    u8_p = make_ptr(Uint8, 0, cute.AddressSpace.gmem, assumed_align=16)
    f32_p = make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=16)
    u32_p = make_ptr(Uint32, 0, cute.AddressSpace.gmem, assumed_align=4)
    return (
        u8_p,
        u8_p,
        f32_p,
        u8_p,
        f32_p,
        f32_p,
        u32_p,
        u8_p,
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        Int32(0),
        Float32(0.0),
        stream,
    )


def _compile_device(
    spec_key: tuple[int, str, bool, int, bool],
    dev: torch.device,
    dev_idx: int,
    *,
    is_deferred: bool,
    is_planning: bool,
    stream: cuda.CUstream | None = None,
):
    head_dim, dtype_tag, has_key_valid, num_stages, use_pdl = spec_key
    raise_if_kernel_resolution_frozen("fused_sage2_diffusion_attn")
    if not is_planning and not is_supported(dev):
        raise RuntimeError(
            f"fused_sage2_diffusion_attn requires an SM120/SM121 CUDA device, got {dev!r}"
        )

    # Pure-POD KernelCompileSpec with ZERO device ordinal (cross-rank disk-cache invariant).
    # Stage 1A/1B do not depend on num_stages, so they use a 4-tuple spec key.
    stage1_spec_key = (head_dim, dtype_tag, has_key_valid, use_pdl)
    stats_spec = KernelCompileSpec.from_key(
        SAGE2_STATS_COMPILE_ID,
        SAGE2_COMPILE_VERSION,
        stage1_spec_key,
        labels=_STAGE1_SPEC_LABELS,
    )
    quant_spec = KernelCompileSpec.from_key(
        SAGE2_QUANT_COMPILE_ID,
        SAGE2_COMPILE_VERSION,
        stage1_spec_key,
        labels=_STAGE1_SPEC_LABELS,
    )
    attn_spec = KernelCompileSpec.from_key(
        SAGE2_ATTN_COMPILE_ID,
        SAGE2_COMPILE_VERSION,
        spec_key,
        labels=_SPEC_LABELS,
    )

    has_cuda = torch.cuda.is_available()
    dev_ctx = (
        torch.cuda.device(dev)
        if (not is_deferred or has_cuda)
        else contextlib.nullcontext()
    )
    with dev_ctx:
        if not is_deferred and has_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Cold compilation of fused_sage2_diffusion_attn is forbidden during "
                "CUDA graph capture; pre-compile via compile_fused_sage2_diffusion_attn()"
            )
        cu_stream = (
            stream
            if stream is not None
            else (
                current_cuda_stream()
                if (not is_deferred or has_cuda)
                else cute.runtime.make_fake_stream()
            )
        )
        stats_kernel = _Sage2KVStatsKernel(
            head_dim=head_dim,
            in_dtype=dtype_tag,
            has_key_valid=has_key_valid,
            use_pdl=use_pdl,
        )
        quant_kernel = _Sage2QuantKVKernel(
            head_dim=head_dim,
            in_dtype=dtype_tag,
            has_key_valid=has_key_valid,
            use_pdl=use_pdl,
        )
        attn_kernel = FusedSage2DiffusionAttnKernel(
            head_dim=head_dim,
            in_dtype=dtype_tag,
            has_key_valid=has_key_valid,
            num_stages=num_stages,
            use_pdl=use_pdl,
        )
        stats_raw = b12x_compile(
            stats_kernel,
            *_make_compile_args_stats(cu_stream),
            compile_spec=stats_spec,
        )
        quant_raw = b12x_compile(
            quant_kernel,
            *_make_compile_args_quant(cu_stream),
            compile_spec=quant_spec,
        )
        attn_raw = b12x_compile(
            attn_kernel,
            *_make_compile_args_attn(cu_stream),
            compile_spec=attn_spec,
        )
        carrier = _CompiledSage2Bundle(
            stats_raw=stats_raw,
            quant_raw=quant_raw,
            attn_raw=attn_raw,
            stats_spec=stats_spec,
            quant_spec=quant_spec,
            attn_spec=attn_spec,
            head_dim=head_dim,
            in_dtype=dtype_tag,
            has_key_valid=has_key_valid,
            num_stages=num_stages,
            use_pdl=use_pdl,
            device_index=dev_idx,
        )
        attach_programs(carrier, stats_raw, quant_raw, attn_raw)
        if not is_deferred:
            load_programs(carrier)
        return carrier


def _compile_or_get_cached(
    spec_key: tuple[int, str, bool, int, bool],
    dev: torch.device,
    dev_idx: int,
    *,
    is_deferred: bool,
    is_planning: bool,
    stream: cuda.CUstream | None = None,
):
    if is_deferred:
        carrier = _compile_device(
            spec_key,
            dev,
            dev_idx,
            is_deferred=True,
            is_planning=is_planning,
            stream=stream,
        )
        _record_and_retain(carrier)
        return carrier

    cache_key = (dev_idx, *spec_key)
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(cache_key)
    if cached is not None:
        _record_and_retain(cached)
        return cached

    carrier = _compile_device(
        spec_key,
        dev,
        dev_idx,
        is_deferred=False,
        is_planning=False,
        stream=stream,
    )
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE[cache_key] = carrier
    _record_and_retain(carrier)
    return carrier


def compile_fused_sage2_diffusion_attn(
    *,
    head_dim: int = 128,
    in_dtype: torch.dtype | str = torch.bfloat16,
    has_key_valid: bool = False,
    num_stages: int = DEFAULT_NUM_STAGES,
    use_pdl: bool | None = None,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
):
    """Pre-compile and cache the 3-kernel SageAttention2++ bundle for a static spec."""
    is_planning = planning()
    is_deferred = is_planning or compile_only_launches_enabled()
    dev, dev_idx = _resolve_cuda_device_for_compile(device, is_planning=is_planning)
    pdl_flag = _resolve_use_pdl(use_pdl, dev)
    spec_key = validate_sage2_spec(
        head_dim=head_dim,
        in_dtype=in_dtype,
        has_key_valid=has_key_valid,
        num_stages=num_stages,
        use_pdl=pdl_flag,
    )
    return _compile_or_get_cached(
        spec_key,
        dev,
        dev_idx,
        is_deferred=is_deferred,
        is_planning=is_planning,
        stream=stream,
    )


def _byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    nbytes = t.numel() * t.element_size()
    if nbytes == 0:
        return None
    base = int(t.data_ptr())
    return (base, base + nbytes)


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _validate_contiguous(
    t: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    expected_shape: tuple[int, ...],
    align_bytes: int = 16,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must be on {device!r}, got {t.device!r}")
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {tuple(t.shape)}"
        )
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if align_bytes > 1 and t.numel() > 0 and (int(t.data_ptr()) % align_bytes) != 0:
        raise ValueError(
            f"{name} data pointer must be {align_bytes}-byte aligned for vectorized I/O"
        )


def _validate_workspace(
    ws: Sage2Workspace,
    *,
    batch_size: int,
    seq_kv: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
) -> tuple[int, int]:
    if not isinstance(ws, Sage2Workspace):
        raise TypeError(f"workspace must be a Sage2Workspace, got {type(ws).__name__}")
    num_k_tiles = (seq_kv + STAGE_ROWS - 1) // STAGE_ROWS if seq_kv > 0 else 0
    seq_kv_pad = num_k_tiles * STAGE_ROWS
    _validate_contiguous(
        ws.mu_k,
        name="workspace.mu_k",
        device=device,
        dtypes=(torch.float32,),
        expected_shape=(batch_size, num_kv_heads, head_dim),
    )
    _validate_contiguous(
        ws.mu_v,
        name="workspace.mu_v",
        device=device,
        dtypes=(torch.float32,),
        expected_shape=(batch_size, num_kv_heads, head_dim),
    )
    _validate_contiguous(
        ws.scale_v,
        name="workspace.scale_v",
        device=device,
        dtypes=(torch.float32,),
        expected_shape=(batch_size, num_kv_heads, head_dim),
    )
    _validate_contiguous(
        ws.inv_scale_v,
        name="workspace.inv_scale_v",
        device=device,
        dtypes=(torch.float32,),
        expected_shape=(batch_size, num_kv_heads, head_dim),
    )
    _validate_contiguous(
        ws.k_int8,
        name="workspace.k_int8",
        device=device,
        dtypes=(torch.int8,),
        expected_shape=(batch_size, num_kv_heads, seq_kv_pad, head_dim),
    )
    _validate_contiguous(
        ws.scale_k,
        name="workspace.scale_k",
        device=device,
        dtypes=(torch.float32,),
        expected_shape=(batch_size, num_kv_heads, num_k_tiles),
        align_bytes=16,
    )
    _validate_contiguous(
        ws.v_fp8,
        name="workspace.v_fp8",
        device=device,
        dtypes=(torch.uint8,),
        expected_shape=(batch_size, num_kv_heads, seq_kv_pad, head_dim),
    )
    _validate_contiguous(
        ws.tile_valid_mask,
        name="workspace.tile_valid_mask",
        device=device,
        dtypes=(torch.int32,),
        expected_shape=(batch_size, num_k_tiles),
        align_bytes=4,
    )
    return num_k_tiles, seq_kv_pad


def _validate_softmax_scale(softmax_scale: float | None, head_dim: int) -> float:
    if softmax_scale is None:
        return 1.0 / math.sqrt(head_dim)
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise TypeError(
            f"softmax_scale must be a finite float or None, got {type(softmax_scale).__name__}"
        )
    s = float(softmax_scale)
    if not math.isfinite(s):
        raise ValueError(f"softmax_scale must be finite, got {softmax_scale!r}")
    return s


def _check_workspace_aliasing(
    ws: Sage2Workspace,
    *,
    inputs: tuple[tuple[str, torch.Tensor | None], ...],
    out: torch.Tensor | None = None,
) -> None:
    out_span = _byte_span(out) if out is not None else None
    input_spans = [(name, _byte_span(t)) for name, t in inputs if t is not None]
    for wname, wt in (
        ("workspace.mu_k", ws.mu_k),
        ("workspace.mu_v", ws.mu_v),
        ("workspace.scale_v", ws.scale_v),
        ("workspace.inv_scale_v", ws.inv_scale_v),
        ("workspace.k_int8", ws.k_int8),
        ("workspace.scale_k", ws.scale_k),
        ("workspace.v_fp8", ws.v_fp8),
        ("workspace.tile_valid_mask", ws.tile_valid_mask),
    ):
        wspan = _byte_span(wt)
        if out_span is not None and _spans_overlap(out_span, wspan):
            raise ValueError(f"out must not alias {wname}")
        for in_name, in_span in input_spans:
            if _spans_overlap(in_span, wspan):
                raise ValueError(f"{wname} must not alias {in_name}")


def _launch_stage1(
    carrier: _CompiledSage2Bundle,
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: torch.Tensor | None,
    ws: Sage2Workspace,
    bsz: int,
    seq_kv: int,
    seq_kv_pad: int,
    num_k_tiles: int,
    h_kv: int,
    stream: cuda.CUstream,
) -> None:
    kv_mask_addr = (
        int(key_valid.data_ptr()) if key_valid is not None else int(k.data_ptr())
    )
    k_p = make_ptr(Uint8, int(k.data_ptr()), cute.AddressSpace.gmem, assumed_align=16)
    v_p = make_ptr(Uint8, int(v.data_ptr()), cute.AddressSpace.gmem, assumed_align=16)
    kv_m_p = make_ptr(Uint8, kv_mask_addr, cute.AddressSpace.gmem, assumed_align=1)
    mu_k_p = make_ptr(
        Float32, int(ws.mu_k.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    mu_v_p = make_ptr(
        Float32, int(ws.mu_v.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    sv_p = make_ptr(
        Float32, int(ws.scale_v.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    inv_sv_p = make_ptr(
        Float32,
        int(ws.inv_scale_v.data_ptr()),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    ki8_p = make_ptr(
        Uint8, int(ws.k_int8.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    sk_p = make_ptr(
        Float32, int(ws.scale_k.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    vf8_p = make_ptr(
        Uint8, int(ws.v_fp8.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    tm_p = make_ptr(
        Uint32,
        int(ws.tile_valid_mask.data_ptr()),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )

    run_compiled(
        carrier.stats_raw,
        (
            k_p,
            v_p,
            kv_m_p,
            mu_k_p,
            mu_v_p,
            sv_p,
            inv_sv_p,
            Int32(seq_kv),
            Int32(h_kv),
            Int32(bsz),
            stream,
        ),
    )
    run_compiled(
        carrier.quant_raw,
        (
            k_p,
            v_p,
            kv_m_p,
            mu_k_p,
            mu_v_p,
            inv_sv_p,
            ki8_p,
            sk_p,
            vf8_p,
            tm_p,
            Int32(seq_kv),
            Int32(seq_kv_pad),
            Int32(num_k_tiles),
            Int32(h_kv),
            Int32(bsz),
            stream,
        ),
    )


def _launch_stage2(
    carrier: _CompiledSage2Bundle,
    *,
    q: torch.Tensor,
    ws: Sage2Workspace,
    out_t: torch.Tensor,
    bsz: int,
    seq_q: int,
    seq_kv: int,
    seq_kv_pad: int,
    num_k_tiles: int,
    h_q: int,
    h_kv: int,
    scale: float,
    stream: cuda.CUstream,
) -> None:
    q_p = make_ptr(Uint8, int(q.data_ptr()), cute.AddressSpace.gmem, assumed_align=16)
    ki8_p = make_ptr(
        Uint8, int(ws.k_int8.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    sk_p = make_ptr(
        Float32, int(ws.scale_k.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    vf8_p = make_ptr(
        Uint8, int(ws.v_fp8.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    sv_p = make_ptr(
        Float32, int(ws.scale_v.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    mu_v_p = make_ptr(
        Float32, int(ws.mu_v.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )
    tm_p = make_ptr(
        Uint32,
        int(ws.tile_valid_mask.data_ptr()),
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    o_p = make_ptr(
        Uint8, int(out_t.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
    )

    run_compiled(
        carrier.attn_raw,
        (
            q_p,
            ki8_p,
            sk_p,
            vf8_p,
            sv_p,
            mu_v_p,
            tm_p,
            o_p,
            Int32(seq_q),
            Int32(seq_kv),
            Int32(seq_kv_pad),
            Int32(num_k_tiles),
            Int32(h_q),
            Int32(h_kv),
            Int32(h_q // h_kv),
            Int32(bsz),
            Float32(scale * LOG2_E),
            stream,
        ),
    )


def fused_sage2_diffusion_attn_stage1(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
    workspace: Sage2Workspace | None = None,
    num_stages: int = DEFAULT_NUM_STAGES,
    use_pdl: bool | None = None,
) -> Sage2Workspace:
    """Run Stage 1A+1B (per-head K/V smoothing + INT8 K / E4M3 V quantization)."""
    if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
        raise TypeError("k and v must be torch.Tensor instances")
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"k and v must be 4D [B, S_kv, H_kv, D], got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    bsz, seq_kv, h_kv, head_dim = (int(x) for x in k.shape)
    if bsz < 0 or seq_kv < 0 or seq_kv > _MAX_SEQ_LEN or h_kv <= 0:
        raise ValueError(f"Invalid K/V dimensions: B={bsz}, S_kv={seq_kv}, H_kv={h_kv}")
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {head_dim}"
        )
    device = k.device
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")
    _validate_contiguous(
        k,
        name="k",
        device=device,
        dtypes=SUPPORTED_DTYPES,
        expected_shape=(bsz, seq_kv, h_kv, head_dim),
    )
    _validate_contiguous(
        v,
        name="v",
        device=device,
        dtypes=(k.dtype,),
        expected_shape=(bsz, seq_kv, h_kv, head_dim),
    )
    if key_valid is not None:
        _validate_contiguous(
            key_valid,
            name="key_valid",
            device=device,
            dtypes=(torch.bool, torch.uint8),
            expected_shape=(bsz, seq_kv),
            align_bytes=1,
        )

    ws = (
        allocate_sage2_workspace(bsz, seq_kv, h_kv, head_dim, device=device)
        if workspace is None
        else workspace
    )
    num_k_tiles, seq_kv_pad = _validate_workspace(
        ws,
        batch_size=bsz,
        seq_kv=seq_kv,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        device=device,
    )
    _check_workspace_aliasing(
        ws,
        inputs=(("k", k), ("v", v), ("key_valid", key_valid)),
    )
    has_kv_mask = key_valid is not None
    pdl_flag = _resolve_use_pdl(use_pdl, device)
    spec_key = validate_sage2_spec(
        head_dim=head_dim,
        in_dtype=k.dtype,
        has_key_valid=has_kv_mask,
        num_stages=num_stages,
        use_pdl=pdl_flag,
    )

    is_planning = planning()
    is_deferred = is_planning or compile_only_launches_enabled()
    if (bsz == 0 or seq_kv == 0) and not is_deferred:
        ws.populated_seq_kv = seq_kv
        ws.populated_has_key_valid = has_kv_mask
        return ws

    dev = (
        device
        if device.index is not None
        else _resolve_cuda_device_for_compile(device, is_planning=is_planning)[0]
    )
    dev_idx = int(dev.index) if dev.index is not None else 0
    carrier = _compile_or_get_cached(
        spec_key, dev, dev_idx, is_deferred=is_deferred, is_planning=is_planning
    )
    if is_deferred or isinstance(carrier, DeferredCuTeKernel):
        return ws

    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        _launch_stage1(
            carrier,
            k=k,
            v=v,
            key_valid=key_valid,
            ws=ws,
            bsz=bsz,
            seq_kv=seq_kv,
            seq_kv_pad=seq_kv_pad,
            num_k_tiles=num_k_tiles,
            h_kv=h_kv,
            stream=stream,
        )
    ws.populated_seq_kv = seq_kv
    ws.populated_has_key_valid = has_kv_mask
    return ws


def fused_sage2_diffusion_attn_stage2(
    q: torch.Tensor,
    workspace: Sage2Workspace,
    *,
    seq_kv: int | None = None,
    has_key_valid: bool | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    num_stages: int = DEFAULT_NUM_STAGES,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """Run Stage 2 (12-warp INT8-QK + FP8-PV attention) against a pre-quantized workspace."""
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"q must be a torch.Tensor, got {type(q).__name__}")
    if q.ndim != 4:
        raise ValueError(f"q must be 4D [B, S_q, H_q, D], got {tuple(q.shape)}")
    if not isinstance(workspace, Sage2Workspace):
        raise TypeError(
            f"workspace must be a Sage2Workspace, got {type(workspace).__name__}"
        )
    if not isinstance(workspace.mu_k, torch.Tensor):
        raise TypeError(
            f"workspace.mu_k must be a torch.Tensor, got {type(workspace.mu_k).__name__}"
        )
    if workspace.mu_k.ndim != 3:
        raise ValueError(
            f"workspace.mu_k must be 3D [B, H_kv, D], got {tuple(workspace.mu_k.shape)}"
        )

    if seq_kv is None:
        if workspace.populated_seq_kv is None:
            raise ValueError(
                "seq_kv must be provided when workspace was not populated by "
                "fused_sage2_diffusion_attn_stage1()"
            )
        sk = workspace.populated_seq_kv
    else:
        sk = _require_strict_int(seq_kv, name="seq_kv")
        if workspace.populated_seq_kv is not None and workspace.populated_seq_kv != sk:
            raise ValueError(
                f"workspace was populated by stage1 for seq_kv={workspace.populated_seq_kv}, "
                f"got seq_kv={sk}"
            )

    if has_key_valid is None:
        kv_mask_flag = (
            bool(workspace.populated_has_key_valid)
            if workspace.populated_has_key_valid is not None
            else False
        )
    else:
        kv_mask_flag = _require_strict_bool(has_key_valid, name="has_key_valid")
        if (
            workspace.populated_has_key_valid is not None
            and workspace.populated_has_key_valid != kv_mask_flag
        ):
            raise ValueError(
                f"workspace was populated by stage1 with "
                f"has_key_valid={workspace.populated_has_key_valid}, "
                f"got has_key_valid={kv_mask_flag}"
            )

    bsz, seq_q, h_q, head_dim = (int(x) for x in q.shape)
    if (
        bsz < 0
        or seq_q < 0
        or seq_q > _MAX_SEQ_LEN
        or sk < 0
        or sk > _MAX_SEQ_LEN
        or h_q <= 0
    ):
        raise ValueError(
            f"Invalid Q/KV dims: B={bsz}, S_q={seq_q}, S_kv={sk}, H_q={h_q}"
        )
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {head_dim}"
        )
    device = q.device
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")
    _validate_contiguous(
        q,
        name="q",
        device=device,
        dtypes=SUPPORTED_DTYPES,
        expected_shape=(bsz, seq_q, h_q, head_dim),
    )
    h_kv = int(workspace.mu_k.shape[1])
    if h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"H_q={h_q} must be a positive multiple of H_kv={h_kv}")
    num_k_tiles, seq_kv_pad = _validate_workspace(
        workspace,
        batch_size=bsz,
        seq_kv=sk,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        device=device,
    )
    scale = _validate_softmax_scale(softmax_scale, head_dim)
    pdl_flag = _resolve_use_pdl(use_pdl, device)
    spec_key = validate_sage2_spec(
        head_dim=head_dim,
        in_dtype=q.dtype,
        has_key_valid=kv_mask_flag,
        num_stages=num_stages,
        use_pdl=pdl_flag,
    )

    out_t = (
        torch.empty((bsz, seq_q, h_q, head_dim), dtype=q.dtype, device=device)
        if out is None
        else out
    )
    _validate_contiguous(
        out_t,
        name="out",
        device=device,
        dtypes=(q.dtype,),
        expected_shape=(bsz, seq_q, h_q, head_dim),
    )
    out_span = _byte_span(out_t)
    for name, t in (
        ("q", q),
        ("workspace.k_int8", workspace.k_int8),
        ("workspace.scale_k", workspace.scale_k),
        ("workspace.v_fp8", workspace.v_fp8),
        ("workspace.scale_v", workspace.scale_v),
        ("workspace.mu_v", workspace.mu_v),
        ("workspace.tile_valid_mask", workspace.tile_valid_mask),
    ):
        if _spans_overlap(out_span, _byte_span(t)):
            raise ValueError(f"out must not alias {name}")

    is_planning = planning()
    is_deferred = is_planning or compile_only_launches_enabled()
    if (bsz == 0 or seq_q == 0) and not is_deferred:
        return out_t
    if sk == 0 and not is_deferred:
        out_t.zero_()
        return out_t

    dev = (
        device
        if device.index is not None
        else _resolve_cuda_device_for_compile(device, is_planning=is_planning)[0]
    )
    dev_idx = int(dev.index) if dev.index is not None else 0
    carrier = _compile_or_get_cached(
        spec_key, dev, dev_idx, is_deferred=is_deferred, is_planning=is_planning
    )
    if is_deferred or isinstance(carrier, DeferredCuTeKernel):
        return out_t

    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        _launch_stage2(
            carrier,
            q=q,
            ws=workspace,
            out_t=out_t,
            bsz=bsz,
            seq_q=seq_q,
            seq_kv=sk,
            seq_kv_pad=seq_kv_pad,
            num_k_tiles=num_k_tiles,
            h_q=h_q,
            h_kv=h_kv,
            scale=scale,
            stream=stream,
        )
    return out_t


def fused_sage2_diffusion_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    workspace: Sage2Workspace | None = None,
    num_stages: int = DEFAULT_NUM_STAGES,
    use_pdl: bool | None = None,
) -> torch.Tensor:
    """SM120/SM121 Bidirectional Diffusion SageAttention2++ (INT8-QK + FP8-PV).

    Supports:
      - ``q``: ``[B, S_q, H_q, D]`` contiguous ``bf16`` or ``fp16`` on CUDA
      - ``k``, ``v``: ``[B, S_kv, H_kv, D]`` contiguous matching ``q.dtype``
        with ``H_q % H_kv == 0`` and ``D in {64, 128}``
      - ``key_valid`` (optional): ``[B, S_kv]`` contiguous ``bool`` or ``uint8``
        (non-zero = valid key, zero = masked key). All-masked rows yield finite 0.
      - ``workspace`` (optional): pre-allocated ``Sage2Workspace`` for
        allocation-free CUDA Graph capture / replay.
      - ``use_pdl`` (optional): ``None`` resolves via ``B12X_FUSED_SAGE2_DIFFUSION_ATTN_PDL``
        (default ``False``).
    """
    if (
        not isinstance(q, torch.Tensor)
        or not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
    ):
        raise TypeError("q, k, and v must be torch.Tensor instances")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D [B, S, H, D], got {tuple(q.shape)}, "
            f"{tuple(k.shape)}, {tuple(v.shape)}"
        )
    bsz, seq_q, h_q, head_dim = (int(x) for x in q.shape)
    bsz_k, seq_kv, h_kv, head_dim_k = (int(x) for x in k.shape)
    if bsz_k != bsz or head_dim_k != head_dim:
        raise ValueError(
            f"q and k must match in batch and head_dim, got {tuple(q.shape)} vs {tuple(k.shape)}"
        )
    if (
        bsz < 0
        or seq_q < 0
        or seq_q > _MAX_SEQ_LEN
        or seq_kv < 0
        or seq_kv > _MAX_SEQ_LEN
        or h_q <= 0
        or h_kv <= 0
    ):
        raise ValueError(
            f"Invalid dimensions: B={bsz}, S_q={seq_q}, S_kv={seq_kv}, H_q={h_q}, H_kv={h_kv}"
        )
    if (h_q % h_kv) != 0:
        raise ValueError(f"H_q={h_q} must be a multiple of H_kv={h_kv}")
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {head_dim}"
        )
    device = q.device
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")

    _validate_contiguous(
        q,
        name="q",
        device=device,
        dtypes=SUPPORTED_DTYPES,
        expected_shape=(bsz, seq_q, h_q, head_dim),
    )
    _validate_contiguous(
        k,
        name="k",
        device=device,
        dtypes=(q.dtype,),
        expected_shape=(bsz, seq_kv, h_kv, head_dim),
    )
    _validate_contiguous(
        v,
        name="v",
        device=device,
        dtypes=(q.dtype,),
        expected_shape=(bsz, seq_kv, h_kv, head_dim),
    )
    if key_valid is not None:
        _validate_contiguous(
            key_valid,
            name="key_valid",
            device=device,
            dtypes=(torch.bool, torch.uint8),
            expected_shape=(bsz, seq_kv),
            align_bytes=1,
        )

    has_kv_mask = key_valid is not None
    scale = _validate_softmax_scale(softmax_scale, head_dim)
    pdl_flag = _resolve_use_pdl(use_pdl, device)
    spec_key = validate_sage2_spec(
        head_dim=head_dim,
        in_dtype=q.dtype,
        has_key_valid=has_kv_mask,
        num_stages=num_stages,
        use_pdl=pdl_flag,
    )

    out_t = (
        torch.empty((bsz, seq_q, h_q, head_dim), dtype=q.dtype, device=device)
        if out is None
        else out
    )
    _validate_contiguous(
        out_t,
        name="out",
        device=device,
        dtypes=(q.dtype,),
        expected_shape=(bsz, seq_q, h_q, head_dim),
    )

    out_span = _byte_span(out_t)
    for name, t in (("q", q), ("k", k), ("v", v)):
        if _spans_overlap(out_span, _byte_span(t)):
            raise ValueError(f"out must not alias {name}")
    if key_valid is not None and _spans_overlap(out_span, _byte_span(key_valid)):
        raise ValueError("out must not alias key_valid")

    is_planning = planning()
    is_deferred = is_planning or compile_only_launches_enabled()
    if (bsz == 0 or seq_q == 0) and not is_deferred:
        return out_t
    if seq_kv == 0 and not is_deferred:
        out_t.zero_()
        return out_t

    ws = (
        allocate_sage2_workspace(bsz, seq_kv, h_kv, head_dim, device=device)
        if workspace is None
        else workspace
    )
    num_k_tiles, seq_kv_pad = _validate_workspace(
        ws,
        batch_size=bsz,
        seq_kv=seq_kv,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        device=device,
    )
    _check_workspace_aliasing(
        ws,
        inputs=(("q", q), ("k", k), ("v", v), ("key_valid", key_valid)),
        out=out_t,
    )

    dev = (
        device
        if device.index is not None
        else _resolve_cuda_device_for_compile(device, is_planning=is_planning)[0]
    )
    dev_idx = int(dev.index) if dev.index is not None else 0
    carrier = _compile_or_get_cached(
        spec_key, dev, dev_idx, is_deferred=is_deferred, is_planning=is_planning
    )
    if is_deferred or isinstance(carrier, DeferredCuTeKernel):
        return out_t

    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        _launch_stage1(
            carrier,
            k=k,
            v=v,
            key_valid=key_valid,
            ws=ws,
            bsz=bsz,
            seq_kv=seq_kv,
            seq_kv_pad=seq_kv_pad,
            num_k_tiles=num_k_tiles,
            h_kv=h_kv,
            stream=stream,
        )
        ws.populated_seq_kv = seq_kv
        ws.populated_has_key_valid = has_kv_mask
        _launch_stage2(
            carrier,
            q=q,
            ws=ws,
            out_t=out_t,
            bsz=bsz,
            seq_q=seq_q,
            seq_kv=seq_kv,
            seq_kv_pad=seq_kv_pad,
            num_k_tiles=num_k_tiles,
            h_q=h_q,
            h_kv=h_kv,
            scale=scale,
            stream=stream,
        )
    return out_t


def clear_caches() -> None:
    """Clear the module program cache (for isolated tests)."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def cache_size() -> int:
    """Return number of cached compiled kernel bundles."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


__all__ = [
    "CTA_Q_ROWS",
    "DEFAULT_NUM_STAGES",
    "FusedSage2DiffusionAttnKernel",
    "P_FP8_SCALE",
    "SAGE2_PDL_ENV_VAR",
    "STAGE_ROWS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_HEAD_DIMS",
    "Sage2Workspace",
    "allocate_sage2_workspace",
    "cache_size",
    "clear_caches",
    "compile_fused_sage2_diffusion_attn",
    "fused_sage2_diffusion_attn",
    "fused_sage2_diffusion_attn_stage1",
    "fused_sage2_diffusion_attn_stage2",
    "is_supported",
    "validate_sage2_spec",
]
