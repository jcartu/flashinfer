"""Single-launch SM120 CuTe-DSL Fused Gated RMSNorm + Block-32 MXFP8 Quantization kernel.

Fuses the recurrent/linear-attention output normalization boundary (Qwen3.8/Qwen4
GDN, GLM-5.3/Kimi-3 KDA, Nemotron-H Mamba-2 SSD) into a single GPU launch with
one HBM read per row and 0 bytes static shared memory, eliminating the full-width
BF16 intermediate write+read between gated per-head/per-group RMSNorm and MXFP8
quantization before ``o_proj``:

1. Optional device-side ``live_rows`` liveness mask (CUDA-Graph variable-batch
   serving): rows ``row >= live_rows[0]`` bypass reading ``hidden``, ``gate``,
   and ``weight``, override ``min_amax``, and emit deterministic zeros for
   ``normed_out`` (zeroing dead hidden rows when run in-place) and ``q_out``,
   and ``0x7F`` (UE8M0 ``1.0``) for ``scale_out`` and ``scale_rows_out``.
2. Gate activation in FP32 with IEEE RN division:
   - ``silu``: ``gate * sigmoid(gate)``
   - ``sigmoid``: ``sigmoid(gate)``
   Supports contiguous ``gate`` or strided 2D/3D ``gate`` slices (for example
   views into a fused QKVZ projection buffer with 16-byte-aligned base pointer,
   row stride, and 3D head stride).
3. Per-head/per-group IEEE 754 FP64 RMSNorm (``D in {64, 128, 256, 512}``):
   - ``norm_before_gate=True``: ``y = (weight + weight_offset) * rmsnorm(hidden) * act(gate)``
   - ``norm_before_gate=False``: ``y = (weight + weight_offset) * rmsnorm(hidden * act(gate))``
   Supports shared ``[D]`` or per-head ``[H, D]`` weights in BF16 or FP32,
   optional additive ``weight_offset``, and optional ``round_normalized`` (exact
   BF16 rounding of ``rmsnorm(...)`` immediately before weight and post-norm
   gate multiplication). When both the head sum-of-squares and ``eps`` are
   identically zero, inverse RMS is defined as ``0.0`` via exact PTX ``selp.f64``.
4. Exact non-saturating BF16 intermediate rounding (``cvt.rn.bf16x2.f32``,
   preserving ``+/-Inf`` and ``NaN``) always applied before MXFP8 quantization
   so quantized outputs are invariant to whether optional BF16 ``normed_out``
   is requested (inference-only; supports race-free exact in-place
   ``normed_out is hidden``).
5. Inline block-32 MXFP8 E4M3/UE8M0 quantization in registers matching
   ``b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute`` bit-for-bit via the
   shared ``pow2_ceil_ue8m0``, ``ue8m0_to_output_scale``, and
   ``cvt_f32x4_to_e4m3x4`` intrinsics (with optional ``min_amax`` floor).
   Writes 64-bit packed E4M3 payloads to ``q_out`` and 32-bit packed 4-byte
   UE8M0 scales into SM120 ``swizzled_128x4`` MMA layout (with deterministic
   ``0x7F`` padding on padded K-chunks when ``groups_k % 4 != 0`` and on padded
   rows ``[m, align_up(m, 128))``) or compact ``linear`` layout, plus optional
   simultaneous compact ``scale_rows_out``.
6. SM120 Programmatic Dependent Launch (PDL) wait at entry before any global
   access (``cute.arch.griddepcontrol_wait()``) and dependent launch trigger
   after ``sync_threads()`` at exit (``cute.arch.griddepcontrol_launch_dependents()``).

Memory hierarchy (256 threads / 8 warps per CTA, 1 thread = 16 elements,
2 threads = 32 elements = 1 MXFP8 block, 8 threads = 128 elements = 1 k_tile):
- 0 bytes static SMEM and 0 CTA barriers for computation across ALL supported
  shapes ``D in {64, 128, 256, 512}`` and ``64 <= H * D <= 32768`` (one exit
  ``sync_threads()`` when ``use_pdl=True``).
- Per-head FP64 RMSNorm reduction is 100% warp-local via convergent butterfly
  shuffles (2..5 shuffles for D=64..512), block-32 amax uses 1 butterfly
  shuffle, and 4-byte k_tile scale packing uses 2 butterfly shuffles.
"""

from __future__ import annotations

import math
import struct
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    attach_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.gating import default_is_supported, is_b12x
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import (
    align_up,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
)
from b12x._lib.intrinsics.memory import (
    ld_global_u32,
    ld_global_u64,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS = ("silu", "sigmoid")
FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS = (64, 128, 256, 512)
FUSED_GATED_RMSNORM_MXFP8_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
FUSED_GATED_RMSNORM_MXFP8_WEIGHT_DTYPES = ("bfloat16", "float32")
FUSED_GATED_RMSNORM_MXFP8_MIN_K = 64
FUSED_GATED_RMSNORM_MXFP8_MAX_K = 32768
FUSED_GATED_RMSNORM_MXFP8_THREADS = 256
FUSED_GATED_RMSNORM_MXFP8_WARPS = 8
FUSED_GATED_RMSNORM_MXFP8_MAX_GRID_CTAS = 4096
FUSED_GATED_RMSNORM_MXFP8_MAX_M = (
    (1 << 31) - 1 - 128 - FUSED_GATED_RMSNORM_MXFP8_MAX_GRID_CTAS
)

_UE8M0_ONE = 0x7F
_UE8M0_ONE_X2 = 0x7F7F
_UE8M0_ONE_X4 = 0x7F7F7F7F

_CACHE_LOCK = threading.RLock()
_EXEC_CACHE: dict[tuple[Any, ...], object] = {}
_KERNEL_CACHE: dict[tuple[Any, ...], "_FusedGatedRmsNormMxfp8Bundle"] = {}
register_program_cache(_KERNEL_CACHE, lock=_CACHE_LOCK)
register_program_cache(_EXEC_CACHE, lock=_CACHE_LOCK)


# ---------------------------------------------------------------------------
# Pure PTX Helpers (all has_side_effects=False) and Convergent Shuffles
# ---------------------------------------------------------------------------


@dsl_user_op
def _pack_f32x2_to_bf16x2_exact(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two FP32 values to BF16x2 with IEEE RN (preserving +/-Inf and NaN)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_bf16x2_to_f32x2(
    bf2: Uint32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Exact bit-preserving promotion of packed BF16x2 to (f0, f1) in FP32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }""",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    )


@dsl_user_op
def _round_f32_to_bf16_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Round FP32 to BF16 (IEEE RN) and widen back to FP32, preserving Inf/NaN."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 bf;
                .reg .b32 bits;
                cvt.rn.bf16.f32 bf, $1;
                cvt.u32.u16 bits, bf;
                shl.b32 bits, bits, 16;
                mov.b32 $0, bits;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_fma_f32_sq_ptx(h_val: Float32, acc: Float64, *, loc=None, ip=None) -> Float64:
    """Exact FP64 ``acc + float64(h_val)^2``."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float32(h_val).ir_value(loc=loc, ip=ip),
                Float64(acc).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_h;
                cvt.f64.f32 d_h, $1;
                fma.rn.f64 $0, d_h, d_h, $2;
            }""",
            "=d,f,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_add_ptx(a: Float64, b: Float64, *, loc=None, ip=None) -> Float64:
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [Float64(a).ir_value(loc=loc, ip=ip), Float64(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f64 $0, $1, $2;",
            "=d,d,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_lo_u32_ptx(val: Float64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 r_lo, r_hi;
                mov.b64 {r_lo, r_hi}, $1;
                mov.b32 $0, r_lo;
            }""",
            "=r,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_hi_u32_ptx(val: Float64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 r_lo, r_hi;
                mov.b64 {r_lo, r_hi}, $1;
                mov.b32 $0, r_hi;
            }""",
            "=r,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32x2_to_f64_ptx(lo: Uint32, hi: Uint32, *, loc=None, ip=None) -> Float64:
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, {$1, $2};",
            "=d,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_sext_i64_ptx(val: Uint32, *, loc=None, ip=None) -> Int64:
    """Sign-extend a 32-bit two's-complement bit pattern to signed Int64."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "cvt.s64.s32 $0, $1;",
            "=l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u64_as_i64_ptx(val: Uint64, *, loc=None, ip=None) -> Int64:
    """Bit-preserving reinterpret of 64-bit unsigned word as signed Int64."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Uint64(val).ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, $1;",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _inv_rms_from_sum_sq_f64_ptx(
    sum_sq: Float64,
    dim_f32: Float32,
    eps: Float32,
    *,
    loc=None,
    ip=None,
) -> Float64:
    """Exact FP64 ``1.0 / sqrt(sum_sq / dim + eps)`` (returns 0.0 when sum_sq == 0 and eps == 0)."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float64(sum_sq).ir_value(loc=loc, ip=ip),
                Float32(dim_f32).ir_value(loc=loc, ip=ip),
                Float32(eps).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_k, d_e, d_m, d_r, d_inv;
                .reg .pred p_zero;
                cvt.f64.f32 d_k, $2;
                cvt.f64.f32 d_e, $3;
                div.rn.f64 d_m, $1, d_k;
                add.rn.f64 d_m, d_m, d_e;
                setp.eq.f64 p_zero, d_m, 0d0000000000000000;
                sqrt.rn.f64 d_r, d_m;
                div.rn.f64 d_inv, 0d3FF0000000000000, d_r;
                selp.f64 $0, 0d0000000000000000, d_inv, p_zero;
            }""",
            "=d,d,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_f32_f64_to_f32_ptx(
    h_val: Float32,
    inv_rms_f64: Float64,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Single-rounding FP64 ``float32(float64(h_val) * inv_rms_f64)``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(h_val).ir_value(loc=loc, ip=ip),
                Float64(inv_rms_f64).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_h, d_p;
                cvt.f64.f32 d_h, $1;
                mul.rn.f64 d_p, d_h, $2;
                cvt.rn.f32.f64 $0, d_p;
            }""",
            "=f,f,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _shfl_xor_u32(val: Uint32, offset: Int32) -> Uint32:
    """Convergent NVVM full-warp butterfly shuffle on Uint32."""
    return Uint32(
        cute.arch.shuffle_sync_bfly(
            Uint32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31
        )
    )


@cute.jit
def _shfl_xor_f32(val: Float32, offset: Int32) -> Float32:
    """Convergent NVVM full-warp butterfly shuffle on Float32."""
    return Float32(
        cute.arch.shuffle_sync_bfly(
            Float32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31
        )
    )


@cute.jit
def _shfl_xor_f64(val: Float64, offset: Int32) -> Float64:
    """Bit-preserving convergent NVVM butterfly shuffle on Float64 via two 32-bit shuffles."""
    lo = _shfl_xor_u32(_f64_lo_u32_ptx(val), offset)
    hi = _shfl_xor_u32(_f64_hi_u32_ptx(val), offset)
    return _u32x2_to_f64_ptx(lo, hi)


# ---------------------------------------------------------------------------
# Host Validation Helpers
# ---------------------------------------------------------------------------


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_bool_param(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise TypeError(
            f"Fused Gated RMSNorm MXFP8 {name} must be a bool, got {type(val).__name__}"
        )
    return val


def _validate_float_param(
    name: str, val: object, *, require_nonnegative: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Fused Gated RMSNorm MXFP8 {name} must be a real number, got {type(val).__name__}"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"Fused Gated RMSNorm MXFP8 {name} overflows float, got {val!r}"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(
            f"Fused Gated RMSNorm MXFP8 {name} must be finite, got {val!r}"
        )
    if require_nonnegative and fval < 0.0:
        raise ValueError(f"Fused Gated RMSNorm MXFP8 {name} must be >= 0, got {val!r}")
    try:
        narrowed = struct.unpack("f", struct.pack("f", fval))[0]
    except OverflowError as exc:
        raise ValueError(
            f"Fused Gated RMSNorm MXFP8 {name} overflows float32, got {val!r}"
        ) from exc
    if not math.isfinite(narrowed):
        raise ValueError(
            f"Fused Gated RMSNorm MXFP8 {name} is non-finite in float32, got {val!r}"
        )
    return float(narrowed)


def is_supported(device: torch.device | int | None = None) -> bool:
    """Return True iff the target device is Blackwell SM12x with CUTLASS DSL >= 4.6.0."""
    if isinstance(device, bool):
        return False
    if isinstance(device, int):
        if device < 0 or (
            torch.cuda.is_available() and device >= torch.cuda.device_count()
        ):
            return False
        dev: torch.device | None = torch.device("cuda", device)
    else:
        if (
            isinstance(device, torch.device)
            and device.type == "cuda"
            and device.index is not None
            and torch.cuda.is_available()
            and (device.index < 0 or device.index >= torch.cuda.device_count())
        ):
            return False
        dev = device
    try:
        return bool(default_is_supported(device=dev))
    except (RuntimeError, ValueError):
        return False


def _check_blackwell_capability(device_ordinal: int) -> None:
    if torch.cuda.is_available():
        if not is_b12x(torch.device("cuda", device_ordinal)):
            major, minor = torch.cuda.get_device_capability(device_ordinal)
            raise RuntimeError(
                f"FusedGatedRmsNormMxfp8Kernel requires Blackwell SM12x (b12x), "
                f"got sm_{major}{minor} on cuda:{device_ordinal}"
            )


def _validate_params(
    *,
    num_heads: int,
    head_dim: int,
    gate_activation: str,
    scale_layout: str,
    weight_dtype: str,
) -> tuple[int, int, str, str, str]:
    if not _is_valid_int(num_heads) or num_heads < 1:
        raise ValueError(f"num_heads must be a positive int, got {num_heads!r}")
    if (
        not _is_valid_int(head_dim)
        or head_dim not in FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS
    ):
        raise ValueError(
            f"head_dim must be one of {FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS}, got {head_dim!r}"
        )
    total_k = int(num_heads) * int(head_dim)
    if (
        total_k < FUSED_GATED_RMSNORM_MXFP8_MIN_K
        or total_k > FUSED_GATED_RMSNORM_MXFP8_MAX_K
    ):
        raise ValueError(
            f"num_heads * head_dim={total_k} must be in "
            f"[{FUSED_GATED_RMSNORM_MXFP8_MIN_K}, {FUSED_GATED_RMSNORM_MXFP8_MAX_K}]"
        )
    if (
        not isinstance(gate_activation, str)
        or gate_activation not in FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS
    ):
        raise ValueError(
            f"gate_activation must be one of "
            f"{FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS}, got {gate_activation!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_GATED_RMSNORM_MXFP8_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"scale_layout must be one of {FUSED_GATED_RMSNORM_MXFP8_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    if (
        not isinstance(weight_dtype, str)
        or weight_dtype not in FUSED_GATED_RMSNORM_MXFP8_WEIGHT_DTYPES
    ):
        raise ValueError(
            f"weight_dtype must be one of {FUSED_GATED_RMSNORM_MXFP8_WEIGHT_DTYPES}, "
            f"got {weight_dtype!r}"
        )
    return int(num_heads), int(head_dim), gate_activation, scale_layout, weight_dtype


def fused_gated_rmsnorm_mxfp8_supported(
    *,
    m: int,
    num_heads: int,
    head_dim: int,
    gate_activation: str = "silu",
    scale_layout: str = "swizzled_128x4",
    weight_dtype: str = "bfloat16",
) -> bool:
    """Return True iff the fused gated RMSNorm + MXFP8 configuration is supported."""
    if not _is_valid_int(m) or m < 1 or m > FUSED_GATED_RMSNORM_MXFP8_MAX_M:
        return False
    try:
        _validate_params(
            num_heads=num_heads,
            head_dim=head_dim,
            gate_activation=gate_activation,
            scale_layout=scale_layout,
            weight_dtype=weight_dtype,
        )
    except (TypeError, ValueError):
        return False
    return True


def fused_gated_rmsnorm_mxfp8_scale_shape(
    m: int,
    num_heads: int,
    head_dim: int,
    *,
    scale_layout: str = "swizzled_128x4",
) -> tuple[int, int]:
    """Return required 2D UE8M0 scale tensor shape for ``(m, num_heads * head_dim)``."""
    if not _is_valid_int(m) or m < 0 or m > FUSED_GATED_RMSNORM_MXFP8_MAX_M:
        raise ValueError(
            f"m must be an int in [0, {FUSED_GATED_RMSNORM_MXFP8_MAX_M}], got {m!r}"
        )
    nh, hd, _, layout, _ = _validate_params(
        num_heads=num_heads,
        head_dim=head_dim,
        gate_activation="silu",
        scale_layout=scale_layout,
        weight_dtype="bfloat16",
    )
    groups_k = (nh * hd) // 32
    if layout == "swizzled_128x4":
        rows = 0 if m == 0 else align_up(m, 128)
        cols = align_up(groups_k, 4)
        return (rows, cols)
    return (m, groups_k)


# ---------------------------------------------------------------------------
# CuTe-DSL Kernel
# ---------------------------------------------------------------------------


class FusedGatedRmsNormMxfp8Kernel:
    """Single-launch SM120 CuTe-DSL Fused Gated RMSNorm + Block-32 MXFP8 kernel."""

    def __init__(
        self,
        *,
        max_m: int,
        num_heads: int,
        head_dim: int,
        gate_activation: str = "silu",
        norm_before_gate: bool = True,
        per_head_weight: bool = False,
        weight_dtype: str = "bfloat16",
        round_normalized: bool = False,
        scale_layout: str = "swizzled_128x4",
        emit_normed: bool = False,
        emit_scale_rows: bool = False,
        has_live_rows: bool = False,
        live_rows_i64: bool = False,
        fp64_norm: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        if (
            not _is_valid_int(max_m)
            or max_m < 1
            or max_m > FUSED_GATED_RMSNORM_MXFP8_MAX_M
        ):
            raise ValueError(
                f"Fused Gated RMSNorm MXFP8 requires 1 <= max_m <= "
                f"{FUSED_GATED_RMSNORM_MXFP8_MAX_M}, got {max_m!r}"
            )
        nh, hd, act, layout, w_dtype = _validate_params(
            num_heads=num_heads,
            head_dim=head_dim,
            gate_activation=gate_activation,
            scale_layout=scale_layout,
            weight_dtype=weight_dtype,
        )
        self.max_m = int(max_m)
        self.num_heads = nh
        self.head_dim = hd
        self.total_k = nh * hd
        self.groups_k = self.total_k // 32
        self.k_tiles = (self.groups_k + 3) // 4
        self.groups_k_aligned4 = (self.groups_k % 4) == 0

        # 256 threads = 32 k_tiles of 8 threads (16 elems/thread = 4096 elems/pass).
        self.threads = FUSED_GATED_RMSNORM_MXFP8_THREADS
        self.warps = FUSED_GATED_RMSNORM_MXFP8_WARPS
        self.tiles_per_pass = self.threads // 8  # 32
        self.num_passes = (
            self.k_tiles + self.tiles_per_pass - 1
        ) // self.tiles_per_pass

        # Per-head thread count: D=64->4, D=128->8, D=256->16, D=512->32.
        self.head_threads = hd // 16
        self.head_shfl_steps = int(round(math.log2(self.head_threads)))

        self.gate_activation = act
        self.is_silu = act == "silu"
        self.norm_before_gate = _validate_bool_param(
            "norm_before_gate", norm_before_gate
        )
        self.per_head_weight = _validate_bool_param("per_head_weight", per_head_weight)
        self.weight_dtype = w_dtype
        self.weight_is_f32 = w_dtype == "float32"
        self.round_normalized = _validate_bool_param(
            "round_normalized", round_normalized
        )
        self.scale_layout = layout
        self.is_swizzled = layout == "swizzled_128x4"
        self.emit_normed = _validate_bool_param("emit_normed", emit_normed)
        self.emit_scale_rows = _validate_bool_param("emit_scale_rows", emit_scale_rows)
        self.has_live_rows = _validate_bool_param("has_live_rows", has_live_rows)
        self.live_rows_i64 = _validate_bool_param("live_rows_i64", live_rows_i64)
        self.fp64_norm = _validate_bool_param("fp64_norm", fp64_norm)
        self.fast_math = _validate_bool_param("fast_math", fast_math)
        self.use_pdl = _validate_bool_param("use_pdl", use_pdl)

        # Capacity upper bound for max_m; runtime launches pass dynamic grid_x = grid_ctas_for(m).
        self.grid_ctas = self.grid_ctas_for(self.max_m)

    def grid_ctas_for(self, m: int) -> int:
        """Return the exact dynamic CTA count for a runtime batch size ``m``."""
        rows_work = align_up(int(m), 128) if self.is_swizzled else int(m)
        return min(rows_work, FUSED_GATED_RMSNORM_MXFP8_MAX_GRID_CTAS)

    def smem_bytes(self) -> int:
        """Return static shared memory footprint in bytes (always 0 B)."""
        return 0

    @cute.jit
    def _gate_act_f32(self, g: Float32) -> Float32:
        exp_neg = cute.math.exp(-g, fastmath=self.fast_math)
        sig = div_rn_f32(Float32(1.0), Float32(1.0) + exp_neg)
        if cutlass.const_expr(self.is_silu):
            return g * sig
        return sig

    @cute.jit
    def _store_linear_tile_scales(
        self,
        base_ptr: Int64,
        row: Int32,
        tile_k: Int32,
        pair_lo: Uint32,
        packed4: Uint32,
    ) -> None:
        tile_blk_base = tile_k * Int32(4)
        lin_addr = base_ptr + Int64(row) * Int64(self.groups_k) + Int64(tile_blk_base)
        if cutlass.const_expr(self.groups_k_aligned4):
            st_global_u32(lin_addr, packed4)
        else:
            if tile_blk_base + Int32(4) <= Int32(self.groups_k):
                st_global_u16(lin_addr, pair_lo)
                st_global_u16(lin_addr + Int64(2), packed4 >> Uint32(16))
            else:
                st_global_u16(lin_addr, pair_lo)

    @cute.jit
    def __call__(
        self,
        hidden_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        normed_out_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        scale_rows_out_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        gate_row_stride_bytes: Int64,
        gate_head_stride_bytes: Int64,
        eps: Float32,
        weight_offset: Float32,
        min_amax: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        runtime_grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hidden_ptr,
            gate_ptr,
            weight_ptr,
            normed_out_ptr,
            q_out_ptr,
            scale_out_ptr,
            scale_rows_out_ptr,
            live_rows_ptr,
            gate_row_stride_bytes,
            gate_head_stride_bytes,
            eps,
            weight_offset,
            min_amax,
            runtime_m,
            runtime_rows_padded,
        ).launch(
            grid=(runtime_grid_ctas, self.num_passes, 1),
            block=(self.threads, 1, 1),
            smem=0,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        hidden_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        normed_out_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        scale_rows_out_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        gate_row_stride_bytes: Int64,
        gate_head_stride_bytes: Int64,
        eps: Float32,
        weight_offset: Float32,
        min_amax: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta_row, pass_y, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        local_tile = tid // Int32(8)
        lane8 = tid % Int32(8)
        k4 = lane8 // Int32(2)
        lane2 = lane8 % Int32(2)

        hidden_base = hidden_ptr.toint()
        gate_base = gate_ptr.toint()
        weight_base = weight_ptr.toint()
        normed_base = normed_out_ptr.toint()
        q_base = q_out_ptr.toint()
        scale_base = scale_out_ptr.toint()
        scale_rows_base = scale_rows_out_ptr.toint()
        live_rows_base = live_rows_ptr.toint()

        live_count = Int64(runtime_m)
        if cutlass.const_expr(self.has_live_rows):
            if cutlass.const_expr(self.live_rows_i64):
                live_count = _u64_as_i64_ptx(ld_global_u64(live_rows_base))
            else:
                live_count = _u32_sext_i64_ptx(ld_global_u32(live_rows_base))

        row_limit = runtime_rows_padded if self.is_swizzled else runtime_m
        row = cta_row
        while row < row_limit:
            if row < runtime_m:
                row_live = Int64(row) < live_count
                normed_row_ptr = normed_base + Int64(row) * Int64(self.total_k * 2)
                q_row_ptr = q_base + Int64(row) * Int64(self.total_k)

                if row_live:
                    hidden_row_ptr = hidden_base + Int64(row) * Int64(self.total_k * 2)
                    gate_row_ptr = gate_base + Int64(row) * gate_row_stride_bytes

                    if True:
                        tile_k = Int32(pass_y) * Int32(self.tiles_per_pass) + local_tile
                        block_idx = tile_k * Int32(4) + k4
                        elem_base = block_idx * Int32(32) + lane2 * Int32(16)
                        active = block_idx < Int32(self.groups_k)

                        head_idx = elem_base // Int32(self.head_dim)
                        d_off = elem_base % Int32(self.head_dim)

                        h_pack = cute.make_rmem_tensor((8,), Uint32)
                        g_pack = cute.make_rmem_tensor((8,), Uint32)
                        work_vals = cute.make_rmem_tensor((16,), Float32)
                        local_sum_sq = Float64(0.0)
                        local_sum_sq_f32 = Float32(0.0)

                        if active:
                            h_addr = hidden_row_ptr + Int64(elem_base) * Int64(2)
                            h0, h1, h2, h3 = ld_global_v4_u32(h_addr)
                            h4, h5, h6, h7 = ld_global_v4_u32(h_addr + Int64(16))
                            h_pack[0] = h0
                            h_pack[1] = h1
                            h_pack[2] = h2
                            h_pack[3] = h3
                            h_pack[4] = h4
                            h_pack[5] = h5
                            h_pack[6] = h6
                            h_pack[7] = h7

                            g_addr = (
                                gate_row_ptr
                                + Int64(head_idx) * gate_head_stride_bytes
                                + Int64(d_off) * Int64(2)
                            )
                            g0, g1, g2, g3 = ld_global_v4_u32(g_addr)
                            g4, g5, g6, g7 = ld_global_v4_u32(g_addr + Int64(16))
                            g_pack[0] = g0
                            g_pack[1] = g1
                            g_pack[2] = g2
                            g_pack[3] = g3
                            g_pack[4] = g4
                            g_pack[5] = g5
                            g_pack[6] = g6
                            g_pack[7] = g7

                            if cutlass.const_expr(self.norm_before_gate):
                                for i in cutlass.range_constexpr(8):
                                    vh0, vh1 = _unpack_bf16x2_to_f32x2(h_pack[i])
                                    if cutlass.const_expr(self.fp64_norm):
                                        local_sum_sq = _f64_fma_f32_sq_ptx(
                                            vh0, local_sum_sq
                                        )
                                        local_sum_sq = _f64_fma_f32_sq_ptx(
                                            vh1, local_sum_sq
                                        )
                                    else:
                                        local_sum_sq_f32 = (
                                            local_sum_sq_f32 + vh0 * vh0 + vh1 * vh1
                                        )
                            else:
                                for i in cutlass.range_constexpr(8):
                                    vh0, vh1 = _unpack_bf16x2_to_f32x2(h_pack[i])
                                    vg0, vg1 = _unpack_bf16x2_to_f32x2(g_pack[i])
                                    pr0 = vh0 * self._gate_act_f32(vg0)
                                    pr1 = vh1 * self._gate_act_f32(vg1)
                                    work_vals[2 * i] = pr0
                                    work_vals[2 * i + 1] = pr1
                                    if cutlass.const_expr(self.fp64_norm):
                                        local_sum_sq = _f64_fma_f32_sq_ptx(
                                            pr0, local_sum_sq
                                        )
                                        local_sum_sq = _f64_fma_f32_sq_ptx(
                                            pr1, local_sum_sq
                                        )
                                    else:
                                        local_sum_sq_f32 = (
                                            local_sum_sq_f32 + pr0 * pr0 + pr1 * pr1
                                        )

                        # Unconditional convergent warp-local head sum_sq reduction (FP32 default, optional FP64).
                        head_sum_sq = Float64(0.0)
                        head_sum_sq_f32 = Float32(0.0)
                        if cutlass.const_expr(self.fp64_norm):
                            head_sum_sq = local_sum_sq
                            for s in cutlass.range_constexpr(self.head_shfl_steps):
                                peer_sq = _shfl_xor_f64(head_sum_sq, Int32(1 << s))
                                head_sum_sq = _f64_add_ptx(head_sum_sq, peer_sq)
                        else:
                            head_sum_sq_f32 = local_sum_sq_f32
                            for s in cutlass.range_constexpr(self.head_shfl_steps):
                                head_sum_sq_f32 = (
                                    head_sum_sq_f32
                                    + cute.arch.shuffle_sync_bfly(
                                        head_sum_sq_f32, offset=Int32(1 << s)
                                    )
                                )

                        q_vals = cute.make_rmem_tensor((16,), Float32)
                        local_amax = Float32(0.0)

                        if active:
                            inv_rms = Float64(0.0)
                            inv_rms_f32 = Float32(0.0)
                            if cutlass.const_expr(self.fp64_norm):
                                inv_rms = _inv_rms_from_sum_sq_f64_ptx(
                                    head_sum_sq, Float32(self.head_dim), eps
                                )
                            else:
                                mean_sq_f32 = (
                                    head_sum_sq_f32
                                    * Float32(1.0 / float(self.head_dim))
                                    + eps
                                )
                                inv_rms_f32 = Float32(0.0)
                                if mean_sq_f32 != Float32(0.0):
                                    inv_rms_f32 = cute.math.rsqrt(
                                        mean_sq_f32,
                                        fastmath=False,
                                    )

                            w_vals = cute.make_rmem_tensor((16,), Float32)
                            w_elem_off = (
                                Int64(elem_base)
                                if cutlass.const_expr(self.per_head_weight)
                                else Int64(d_off)
                            )
                            if cutlass.const_expr(self.weight_is_f32):
                                w_addr = weight_base + w_elem_off * Int64(4)
                                wf0, wf1, wf2, wf3 = ld_global_v4_f32(w_addr)
                                wf4, wf5, wf6, wf7 = ld_global_v4_f32(
                                    w_addr + Int64(16)
                                )
                                wf8, wf9, wf10, wf11 = ld_global_v4_f32(
                                    w_addr + Int64(32)
                                )
                                wf12, wf13, wf14, wf15 = ld_global_v4_f32(
                                    w_addr + Int64(48)
                                )
                                w_vals[0] = wf0 + weight_offset
                                w_vals[1] = wf1 + weight_offset
                                w_vals[2] = wf2 + weight_offset
                                w_vals[3] = wf3 + weight_offset
                                w_vals[4] = wf4 + weight_offset
                                w_vals[5] = wf5 + weight_offset
                                w_vals[6] = wf6 + weight_offset
                                w_vals[7] = wf7 + weight_offset
                                w_vals[8] = wf8 + weight_offset
                                w_vals[9] = wf9 + weight_offset
                                w_vals[10] = wf10 + weight_offset
                                w_vals[11] = wf11 + weight_offset
                                w_vals[12] = wf12 + weight_offset
                                w_vals[13] = wf13 + weight_offset
                                w_vals[14] = wf14 + weight_offset
                                w_vals[15] = wf15 + weight_offset
                            else:
                                w_addr = weight_base + w_elem_off * Int64(2)
                                wb0, wb1, wb2, wb3 = ld_global_v4_u32(w_addr)
                                wb4, wb5, wb6, wb7 = ld_global_v4_u32(
                                    w_addr + Int64(16)
                                )
                                wb_tup = (wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7)
                                for i in cutlass.range_constexpr(8):
                                    vw0, vw1 = _unpack_bf16x2_to_f32x2(wb_tup[i])
                                    w_vals[2 * i] = vw0 + weight_offset
                                    w_vals[2 * i + 1] = vw1 + weight_offset

                            y_vals = cute.make_rmem_tensor((16,), Float32)
                            if cutlass.const_expr(self.norm_before_gate):
                                for i in cutlass.range_constexpr(8):
                                    vh0, vh1 = _unpack_bf16x2_to_f32x2(h_pack[i])
                                    vg0, vg1 = _unpack_bf16x2_to_f32x2(g_pack[i])
                                    n0 = (
                                        _mul_f32_f64_to_f32_ptx(vh0, inv_rms)
                                        if cutlass.const_expr(self.fp64_norm)
                                        else vh0 * inv_rms_f32
                                    )
                                    n1 = (
                                        _mul_f32_f64_to_f32_ptx(vh1, inv_rms)
                                        if cutlass.const_expr(self.fp64_norm)
                                        else vh1 * inv_rms_f32
                                    )
                                    if cutlass.const_expr(self.round_normalized):
                                        n0 = _round_f32_to_bf16_f32(n0)
                                        n1 = _round_f32_to_bf16_f32(n1)
                                    y_vals[2 * i] = (
                                        w_vals[2 * i] * n0
                                    ) * self._gate_act_f32(vg0)
                                    y_vals[2 * i + 1] = (
                                        w_vals[2 * i + 1] * n1
                                    ) * self._gate_act_f32(vg1)
                            else:
                                for i in cutlass.range_constexpr(16):
                                    ni = (
                                        _mul_f32_f64_to_f32_ptx(work_vals[i], inv_rms)
                                        if cutlass.const_expr(self.fp64_norm)
                                        else work_vals[i] * inv_rms_f32
                                    )
                                    if cutlass.const_expr(self.round_normalized):
                                        ni = _round_f32_to_bf16_f32(ni)
                                    y_vals[i] = w_vals[i] * ni

                            b0 = _pack_f32x2_to_bf16x2_exact(y_vals[0], y_vals[1])
                            b1 = _pack_f32x2_to_bf16x2_exact(y_vals[2], y_vals[3])
                            b2 = _pack_f32x2_to_bf16x2_exact(y_vals[4], y_vals[5])
                            b3 = _pack_f32x2_to_bf16x2_exact(y_vals[6], y_vals[7])
                            b4 = _pack_f32x2_to_bf16x2_exact(y_vals[8], y_vals[9])
                            b5 = _pack_f32x2_to_bf16x2_exact(y_vals[10], y_vals[11])
                            b6 = _pack_f32x2_to_bf16x2_exact(y_vals[12], y_vals[13])
                            b7 = _pack_f32x2_to_bf16x2_exact(y_vals[14], y_vals[15])

                            if cutlass.const_expr(self.emit_normed):
                                n_addr = normed_row_ptr + Int64(elem_base) * Int64(2)
                                st_global_v4_u32(n_addr, b0, b1, b2, b3)
                                st_global_v4_u32(n_addr + Int64(16), b4, b5, b6, b7)

                            q_vals[0], q_vals[1] = _unpack_bf16x2_to_f32x2(b0)
                            q_vals[2], q_vals[3] = _unpack_bf16x2_to_f32x2(b1)
                            q_vals[4], q_vals[5] = _unpack_bf16x2_to_f32x2(b2)
                            q_vals[6], q_vals[7] = _unpack_bf16x2_to_f32x2(b3)
                            q_vals[8], q_vals[9] = _unpack_bf16x2_to_f32x2(b4)
                            q_vals[10], q_vals[11] = _unpack_bf16x2_to_f32x2(b5)
                            q_vals[12], q_vals[13] = _unpack_bf16x2_to_f32x2(b6)
                            q_vals[14], q_vals[15] = _unpack_bf16x2_to_f32x2(b7)

                            # Match b12x quantize_mxfp8_rows_cute max.f32 semantics:
                            # finite values dominate NaN on mixed blocks; all-NaN stays NaN.
                            local_amax = fabs_f32(q_vals[0])
                            for i in cutlass.range_constexpr(1, 16):
                                local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))

                        # Unconditional convergent 2-lane block-32 amax reduction (lane2=0..1).
                        blk_amax = fmax_f32(
                            local_amax, _shfl_xor_f32(local_amax, Int32(1))
                        )

                        # Inactive K-chunk blocks default to 0x7F (UE8M0 1.0) for swizzle padding.
                        sb = Uint32(_UE8M0_ONE)
                        if active:
                            eff_amax = blk_amax
                            if min_amax > Float32(0.0):
                                eff_amax = fmax_f32(eff_amax, min_amax)
                            _, sb = pow2_ceil_ue8m0(
                                eff_amax * Float32(1.0 / FLOAT8_E4M3_MAX)
                            )
                            if eff_amax == Float32(0.0):
                                sb = Uint32(_UE8M0_ONE)
                            inv_s = ue8m0_to_output_scale(sb)

                            p0 = cvt_f32x4_to_e4m3x4(
                                q_vals[0] * inv_s,
                                q_vals[1] * inv_s,
                                q_vals[2] * inv_s,
                                q_vals[3] * inv_s,
                            )
                            p1 = cvt_f32x4_to_e4m3x4(
                                q_vals[4] * inv_s,
                                q_vals[5] * inv_s,
                                q_vals[6] * inv_s,
                                q_vals[7] * inv_s,
                            )
                            p2 = cvt_f32x4_to_e4m3x4(
                                q_vals[8] * inv_s,
                                q_vals[9] * inv_s,
                                q_vals[10] * inv_s,
                                q_vals[11] * inv_s,
                            )
                            p3 = cvt_f32x4_to_e4m3x4(
                                q_vals[12] * inv_s,
                                q_vals[13] * inv_s,
                                q_vals[14] * inv_s,
                                q_vals[15] * inv_s,
                            )
                            q_addr = q_row_ptr + Int64(elem_base)
                            st_global_u64(
                                q_addr, (Uint64(p1) << Uint64(32)) | Uint64(p0)
                            )
                            st_global_u64(
                                q_addr + Int64(8),
                                (Uint64(p3) << Uint64(32)) | Uint64(p2),
                            )

                        # Unconditional convergent 4-byte k_tile scale pack across k4=0..3 (stride 2 lanes).
                        sb_1 = _shfl_xor_u32(sb, Int32(2))
                        pair = sb | (sb_1 << Uint32(8))
                        pair_hi = _shfl_xor_u32(pair, Int32(4))
                        packed4 = pair | (pair_hi << Uint32(16))

                        if tile_k < Int32(self.k_tiles) and lane8 == Int32(0):
                            if cutlass.const_expr(self.is_swizzled):
                                row_tile = Int64(row // Int32(128))
                                row_in_tile = row % Int32(128)
                                lane32 = row_in_tile % Int32(32)
                                quarter = row_in_tile // Int32(32)
                                sf_off = (
                                    row_tile * Int64(self.k_tiles * 512)
                                    + Int64(tile_k) * Int64(512)
                                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                                )
                                st_global_u32(scale_base + sf_off, packed4)
                            else:
                                self._store_linear_tile_scales(
                                    scale_base, row, tile_k, pair, packed4
                                )
                            if cutlass.const_expr(self.emit_scale_rows):
                                self._store_linear_tile_scales(
                                    scale_rows_base, row, tile_k, pair, packed4
                                )
                else:
                    # Dead row (row >= live_rows[0]): bypass hidden/gate/weight loads,
                    # override min_amax, zero normed_out & q_out, and emit 0x7F scales.
                    if True:
                        tile_k = Int32(pass_y) * Int32(self.tiles_per_pass) + local_tile
                        block_idx = tile_k * Int32(4) + k4
                        elem_base = block_idx * Int32(32) + lane2 * Int32(16)
                        if block_idx < Int32(self.groups_k):
                            if cutlass.const_expr(self.emit_normed):
                                n_addr = normed_row_ptr + Int64(elem_base) * Int64(2)
                                z32 = Uint32(0)
                                st_global_v4_u32(n_addr, z32, z32, z32, z32)
                                st_global_v4_u32(n_addr + Int64(16), z32, z32, z32, z32)
                            q_addr = q_row_ptr + Int64(elem_base)
                            st_global_u64(q_addr, Uint64(0))
                            st_global_u64(q_addr + Int64(8), Uint64(0))
                        if tile_k < Int32(self.k_tiles) and lane8 == Int32(0):
                            if cutlass.const_expr(self.is_swizzled):
                                row_tile = Int64(row // Int32(128))
                                row_in_tile = row % Int32(128)
                                lane32 = row_in_tile % Int32(32)
                                quarter = row_in_tile // Int32(32)
                                sf_off = (
                                    row_tile * Int64(self.k_tiles * 512)
                                    + Int64(tile_k) * Int64(512)
                                    + Int64(lane32 * Int32(16) + quarter * Int32(4))
                                )
                                st_global_u32(
                                    scale_base + sf_off, Uint32(_UE8M0_ONE_X4)
                                )
                            else:
                                self._store_linear_tile_scales(
                                    scale_base,
                                    row,
                                    tile_k,
                                    Uint32(_UE8M0_ONE_X2),
                                    Uint32(_UE8M0_ONE_X4),
                                )
                            if cutlass.const_expr(self.emit_scale_rows):
                                self._store_linear_tile_scales(
                                    scale_rows_base,
                                    row,
                                    tile_k,
                                    Uint32(_UE8M0_ONE_X2),
                                    Uint32(_UE8M0_ONE_X4),
                                )
            else:
                # Padded physical scale rows [runtime_m, align_up(runtime_m, 128)) -> 0x7F.
                if cutlass.const_expr(self.is_swizzled):
                    row_tile = Int64(row // Int32(128))
                    row_in_tile = row % Int32(128)
                    lane32 = row_in_tile % Int32(32)
                    quarter = row_in_tile // Int32(32)
                    tile_base = (
                        scale_base
                        + row_tile * Int64(self.k_tiles * 512)
                        + Int64(lane32 * Int32(16) + quarter * Int32(4))
                    )
                    g_start = Int32(pass_y) * Int32(self.tiles_per_pass)
                    g_end = g_start + Int32(self.tiles_per_pass)
                    if g_end > Int32(self.k_tiles):
                        g_end = Int32(self.k_tiles)
                    g = g_start + tid
                    while g < g_end:
                        st_global_u32(
                            tile_base + Int64(g) * Int64(512), Uint32(_UE8M0_ONE_X4)
                        )
                        g = g + Int32(self.threads)

            row = row + grid_x

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Immutable Bundle, Thread-Safe Two-Level Cache, and Validated Launch API
# ---------------------------------------------------------------------------


def _restore_fused_gated_rmsnorm_mxfp8_bundle(
    kernels: tuple[object, ...],
    metadata: dict[str, object],
) -> "_FusedGatedRmsNormMxfp8Bundle":
    bundle = _FusedGatedRmsNormMxfp8Bundle(
        _kernels=tuple(kernels),
        max_m=int(metadata["max_m"]),
        num_heads=int(metadata["num_heads"]),
        head_dim=int(metadata["head_dim"]),
        gate_activation=str(metadata["gate_activation"]),
        norm_before_gate=bool(metadata["norm_before_gate"]),
        per_head_weight=bool(metadata["per_head_weight"]),
        weight_dtype=str(metadata["weight_dtype"]),
        round_normalized=bool(metadata["round_normalized"]),
        scale_layout=str(metadata["scale_layout"]),
        emit_normed=bool(metadata["emit_normed"]),
        emit_scale_rows=bool(metadata["emit_scale_rows"]),
        has_live_rows=bool(metadata["has_live_rows"]),
        live_rows_i64=bool(metadata["live_rows_i64"]),
        fp64_norm=bool(metadata.get("fp64_norm", False)),
        fast_math=bool(metadata["fast_math"]),
        use_pdl=bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )
    attach_programs(bundle, *bundle._kernels)
    return bundle


@dataclass(frozen=True)
class _FusedGatedRmsNormMxfp8Bundle:
    """Immutable compiled kernel handle with validated specialization metadata."""

    _kernels: tuple[object, ...]
    max_m: int
    num_heads: int
    head_dim: int
    gate_activation: str
    norm_before_gate: bool
    per_head_weight: bool
    weight_dtype: str
    round_normalized: bool
    scale_layout: str
    emit_normed: bool
    emit_scale_rows: bool
    has_live_rows: bool
    live_rows_i64: bool
    fast_math: bool
    use_pdl: bool
    device_ordinal: int
    fp64_norm: bool = False

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels

    def __reduce_ex__(self, protocol):
        return (
            _restore_fused_gated_rmsnorm_mxfp8_bundle,
            (
                self._kernels,
                {
                    "max_m": self.max_m,
                    "num_heads": self.num_heads,
                    "head_dim": self.head_dim,
                    "gate_activation": self.gate_activation,
                    "norm_before_gate": self.norm_before_gate,
                    "per_head_weight": self.per_head_weight,
                    "weight_dtype": self.weight_dtype,
                    "round_normalized": self.round_normalized,
                    "scale_layout": self.scale_layout,
                    "emit_normed": self.emit_normed,
                    "emit_scale_rows": self.emit_scale_rows,
                    "has_live_rows": self.has_live_rows,
                    "live_rows_i64": self.live_rows_i64,
                    "fp64_norm": self.fp64_norm,
                    "fast_math": self.fast_math,
                    "use_pdl": self.use_pdl,
                    "device_ordinal": self.device_ordinal,
                },
            ),
        )


def _tensor_span_bytes(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        ptr = int(t.data_ptr())
        return ptr, ptr
    start = int(t.data_ptr())
    max_elem_off = 0
    for dim_size, dim_stride in zip(t.shape, t.stride()):
        if dim_size > 1:
            if dim_stride < 0:
                raise ValueError("Negative tensor strides are not supported")
            max_elem_off += (int(dim_size) - 1) * int(dim_stride)
    end = start + (max_elem_off + 1) * int(t.element_size())
    return start, end


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < a[1] and b[0] < b[1] and a[0] < b[1] and b[0] < a[1]


def _contiguous_overlaps_strided_gate(
    out_rng: tuple[int, int],
    gate: torch.Tensor,
    *,
    m: int,
    num_heads: int,
    head_dim: int,
    row_stride_bytes: int,
    head_stride_bytes: int,
) -> bool:
    """Exact O(1) overlap check between a contiguous output span and a strided 2D/3D gate."""
    a0, a1 = out_rng
    if a0 >= a1 or m == 0:
        return False
    g_base = int(gate.data_ptr())
    g_span = _tensor_span_bytes(gate)
    if not _ranges_overlap(out_rng, g_span):
        return False
    if gate.is_contiguous():
        return True

    if gate.ndim == 2:
        row_width_bytes = num_heads * head_dim * 2
        if row_stride_bytes == 0:
            return _ranges_overlap(out_rng, (g_base, g_base + row_width_bytes))
        r_lo = max(0, (a0 - g_base - row_width_bytes) // row_stride_bytes)
        r_hi = min(m - 1, (a1 - 1 - g_base) // row_stride_bytes)
        if r_lo > r_hi:
            return False
        if r_hi - r_lo >= 2:
            return True
        for r in range(r_lo, r_hi + 1):
            r_start = g_base + r * row_stride_bytes
            if _ranges_overlap(out_rng, (r_start, r_start + row_width_bytes)):
                return True
        return False

    # 3D gate [m, num_heads, head_dim]
    head_width_bytes = head_dim * 2
    row_extent_bytes = (num_heads - 1) * head_stride_bytes + head_width_bytes
    if row_stride_bytes == 0:
        r_lo, r_hi = 0, 0
    else:
        r_lo = max(0, (a0 - g_base - row_extent_bytes) // row_stride_bytes)
        r_hi = min(m - 1, (a1 - 1 - g_base) // row_stride_bytes)
    if r_lo > r_hi:
        return False
    if r_hi - r_lo >= 2:
        return True
    for r in range(r_lo, r_hi + 1):
        r_base = g_base + r * row_stride_bytes
        if head_stride_bytes == 0:
            if _ranges_overlap(out_rng, (r_base, r_base + head_width_bytes)):
                return True
            continue
        h_lo = max(0, (a0 - r_base - head_width_bytes) // head_stride_bytes)
        h_hi = min(num_heads - 1, (a1 - 1 - r_base) // head_stride_bytes)
        if h_lo > h_hi:
            continue
        if h_hi - h_lo >= 2:
            return True
        for h_idx in range(h_lo, h_hi + 1):
            h_start = r_base + h_idx * head_stride_bytes
            if _ranges_overlap(out_rng, (h_start, h_start + head_width_bytes)):
                return True
    return False


def _check_view_bits(name: str, t: torch.Tensor) -> None:
    if t.is_neg() or t.is_conj():
        raise ValueError(f"{name} must not have neg or conj view bits")


def _ptr_gmem(t: torch.Tensor, ctype=Uint8, *, align: int = 16):
    return make_ptr(
        ctype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
    )


def _is_unresolved_deferred_kernel(kernel: object) -> bool:
    return (
        isinstance(kernel, DeferredCuTeKernel)
        and object.__getattribute__(kernel, "_resolved") is None
    )


def _forbid_cold_compile_during_capture(device_ordinal: int) -> None:
    if torch.cuda.is_available():
        with torch.cuda.device(device_ordinal):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "compile_fused_gated_rmsnorm_mxfp8 cannot cold-compile during "
                    "CUDA graph capture; precompile before capture"
                )


def clear_fused_gated_rmsnorm_mxfp8_cache() -> None:
    """Clear the process-local compiled kernel and bundle caches."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
        _EXEC_CACHE.clear()


def compile_fused_gated_rmsnorm_mxfp8(
    *,
    max_m: int,
    num_heads: int,
    head_dim: int,
    gate_activation: str = "silu",
    norm_before_gate: bool = True,
    per_head_weight: bool = False,
    weight_dtype: str = "bfloat16",
    round_normalized: bool = False,
    scale_layout: str = "swizzled_128x4",
    emit_normed: bool = False,
    emit_scale_rows: bool = False,
    has_live_rows: bool = False,
    live_rows_i64: bool = False,
    fp64_norm: bool = False,
    fast_math: bool = False,
    use_pdl: bool = True,
    device_ordinal: int | None = None,
) -> _FusedGatedRmsNormMxfp8Bundle:
    """Compile and cache an immutable ``FusedGatedRmsNormMxfp8Kernel`` specialization.

    Compiled executables are keyed purely by static specialization and
    ``device_ordinal`` (independent of ``max_m`` and launch ``grid_x``) so
    distinct ``max_m`` capacity bundles reuse one compiled executable and
    runtime launches dispatch exact dynamic ``grid_x`` CTAs.
    """
    if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_GATED_RMSNORM_MXFP8_MAX_M:
        raise ValueError(
            f"Fused Gated RMSNorm MXFP8 requires 1 <= max_m <= "
            f"{FUSED_GATED_RMSNORM_MXFP8_MAX_M}, got {max_m!r}"
        )
    nh, hd, act, layout, w_dtype = _validate_params(
        num_heads=num_heads,
        head_dim=head_dim,
        gate_activation=gate_activation,
        scale_layout=scale_layout,
        weight_dtype=weight_dtype,
    )
    norm_before_gate = _validate_bool_param("norm_before_gate", norm_before_gate)
    per_head_weight = _validate_bool_param("per_head_weight", per_head_weight)
    round_normalized = _validate_bool_param("round_normalized", round_normalized)
    emit_normed = _validate_bool_param("emit_normed", emit_normed)
    emit_scale_rows = _validate_bool_param("emit_scale_rows", emit_scale_rows)
    has_live_rows = _validate_bool_param("has_live_rows", has_live_rows)
    live_rows_i64 = _validate_bool_param("live_rows_i64", live_rows_i64)
    fp64_norm = _validate_bool_param("fp64_norm", fp64_norm)
    fast_math = _validate_bool_param("fast_math", fast_math)
    use_pdl = _validate_bool_param("use_pdl", use_pdl)
    eff_live_i64 = live_rows_i64 if has_live_rows else False

    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_gated_rmsnorm_mxfp8 requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)

    kernel = FusedGatedRmsNormMxfp8Kernel(
        max_m=max_m,
        num_heads=nh,
        head_dim=hd,
        gate_activation=act,
        norm_before_gate=norm_before_gate,
        per_head_weight=per_head_weight,
        weight_dtype=w_dtype,
        round_normalized=round_normalized,
        scale_layout=layout,
        emit_normed=emit_normed,
        emit_scale_rows=emit_scale_rows,
        has_live_rows=has_live_rows,
        live_rows_i64=eff_live_i64,
        fp64_norm=fp64_norm,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )

    exec_key = (
        kernel.num_heads,
        kernel.head_dim,
        kernel.gate_activation,
        kernel.norm_before_gate,
        kernel.per_head_weight,
        kernel.weight_dtype,
        kernel.round_normalized,
        kernel.scale_layout,
        kernel.emit_normed,
        kernel.emit_scale_rows,
        kernel.has_live_rows,
        kernel.live_rows_i64,
        kernel.fp64_norm,
        kernel.fast_math,
        kernel.use_pdl,
        device_ordinal,
    )
    cache_key = (int(max_m), *exec_key)

    def _record_and_retain(
        bundle: _FusedGatedRmsNormMxfp8Bundle,
    ) -> _FusedGatedRmsNormMxfp8Bundle:
        for key in program_keys(bundle):
            record_program(key)
        retain_program_carriers(bundle)
        return bundle

    with _CACHE_LOCK:
        cached = _KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return _record_and_retain(cached)

        c_kernel = _EXEC_CACHE.get(exec_key)
        if c_kernel is None:
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=exec_key
            )
            _check_blackwell_capability(device_ordinal)
            _forbid_cold_compile_during_capture(device_ordinal)

            gmem = cute.AddressSpace.gmem
            p_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
            p_f32 = make_ptr(Float32, 16, gmem, assumed_align=16)
            p_u8_16 = make_ptr(Uint8, 16, gmem, assumed_align=16)
            p_u8_2 = make_ptr(Uint8, 16, gmem, assumed_align=2)
            p_live = make_ptr(
                Uint64 if kernel.live_rows_i64 else Uint32,
                16,
                gmem,
                assumed_align=8 if kernel.live_rows_i64 else 4,
            )

            spec_key = (
                kernel.num_heads,
                kernel.head_dim,
                kernel.gate_activation,
                kernel.norm_before_gate,
                kernel.per_head_weight,
                kernel.weight_dtype,
                kernel.round_normalized,
                kernel.scale_layout,
                kernel.emit_normed,
                kernel.emit_scale_rows,
                kernel.has_live_rows,
                kernel.live_rows_i64,
                kernel.fp64_norm,
                kernel.fast_math,
                kernel.use_pdl,
            )
            compile_spec = KernelCompileSpec.from_key(
                "quantization.fused_gated_rmsnorm_mxfp8",
                2,
                spec_key,
                labels=(
                    "num_heads",
                    "head_dim",
                    "gate_activation",
                    "norm_before_gate",
                    "per_head_weight",
                    "weight_dtype",
                    "round_normalized",
                    "scale_layout",
                    "emit_normed",
                    "emit_scale_rows",
                    "has_live_rows",
                    "live_rows_i64",
                    "fp64_norm",
                    "fast_math",
                    "use_pdl",
                ),
            )

            dev_ctx = (
                torch.cuda.device(device_ordinal)
                if torch.cuda.is_available()
                else nullcontext()
            )
            with dev_ctx:
                c_kernel = b12x_compile(
                    kernel,
                    p_bf16,
                    p_bf16,
                    p_f32 if kernel.weight_is_f32 else p_bf16,
                    p_bf16,
                    p_u8_16,
                    p_u8_16 if kernel.is_swizzled else p_u8_2,
                    p_u8_2,
                    p_live,
                    Int64(kernel.total_k * 2),
                    Int64(kernel.head_dim * 2),
                    Float32(1e-6),
                    Float32(0.0),
                    Float32(0.0),
                    Int32(1),
                    Int32(128 if kernel.is_swizzled else 1),
                    Int32(128 if kernel.is_swizzled else 1),
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0),
                    compile_spec=compile_spec,
                )
            if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
                _EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedGatedRmsNormMxfp8Bundle(
            _kernels=(c_kernel,),
            max_m=kernel.max_m,
            num_heads=kernel.num_heads,
            head_dim=kernel.head_dim,
            gate_activation=kernel.gate_activation,
            norm_before_gate=kernel.norm_before_gate,
            per_head_weight=kernel.per_head_weight,
            weight_dtype=kernel.weight_dtype,
            round_normalized=kernel.round_normalized,
            scale_layout=kernel.scale_layout,
            emit_normed=kernel.emit_normed,
            emit_scale_rows=kernel.emit_scale_rows,
            has_live_rows=kernel.has_live_rows,
            live_rows_i64=kernel.live_rows_i64,
            fp64_norm=kernel.fp64_norm,
            fast_math=kernel.fast_math,
            use_pdl=kernel.use_pdl,
            device_ordinal=device_ordinal,
        )
        attach_programs(bundle, c_kernel)
        if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
            _KERNEL_CACHE[cache_key] = bundle
        return _record_and_retain(bundle)


def _validate_and_extract_geometry(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_heads: int | None,
    head_dim: int | None,
    compiled: _FusedGatedRmsNormMxfp8Bundle | None = None,
) -> tuple[int, int, int, bool, str, int, int]:
    """Validate hidden/gate/weight shapes, strides, alignments and extract geometry.

    When ``hidden`` is 2D ``[M, H*D]`` and ``head_dim`` is omitted, geometry is
    resolved in priority order: explicit ``num_heads``, 3D ``gate``, ``compiled``
    bundle, 2D ``weight``, and finally 1D ``weight`` interpreted as shared ``[D]``
    (pass ``num_heads`` or ``head_dim`` when supplying flattened ``[H*D]`` weights).
    """
    if num_heads is not None and (not _is_valid_int(num_heads) or num_heads < 1):
        raise ValueError(f"num_heads must be a positive int, got {num_heads!r}")
    if head_dim is not None and (not _is_valid_int(head_dim) or head_dim <= 0):
        raise ValueError(f"head_dim must be a positive int, got {head_dim!r}")

    if hidden.dtype != torch.bfloat16 or not hidden.is_contiguous():
        raise ValueError("hidden must be contiguous bfloat16")
    if hidden.ndim == 3:
        m, h_in, d_in = (
            int(hidden.shape[0]),
            int(hidden.shape[1]),
            int(hidden.shape[2]),
        )
        if num_heads is not None and num_heads != h_in:
            raise ValueError(
                f"num_heads={num_heads} does not match hidden.shape[1]={h_in}"
            )
        if head_dim is not None and head_dim != d_in:
            raise ValueError(
                f"head_dim={head_dim} does not match hidden.shape[2]={d_in}"
            )
        nh, hd = h_in, d_in
    elif hidden.ndim == 2:
        m, total_k = int(hidden.shape[0]), int(hidden.shape[1])
        if head_dim is not None:
            hd = int(head_dim)
        elif num_heads is not None:
            if total_k % num_heads != 0:
                raise ValueError(
                    f"hidden width {total_k} is not divisible by num_heads={num_heads}"
                )
            hd = total_k // num_heads
        elif gate.ndim == 3:
            hd = int(gate.shape[2])
        elif compiled is not None:
            hd = int(compiled.head_dim)
        elif weight.ndim == 2:
            hd = int(weight.shape[1])
        elif weight.ndim == 1:
            hd = int(weight.shape[0])
        else:
            raise ValueError(
                "For 2D hidden, pass head_dim or num_heads, or provide 3D gate / 1D-2D weight"
            )
        if hd not in FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS:
            raise ValueError(
                f"head_dim must be one of {FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS}, got {hd!r}"
            )
        if total_k % hd != 0:
            raise ValueError(
                f"hidden width {total_k} is not divisible by head_dim={hd}"
            )
        inferred_nh = total_k // hd
        if num_heads is not None and num_heads != inferred_nh:
            raise ValueError(
                f"num_heads={num_heads} does not match hidden.shape[1]//head_dim={inferred_nh}"
            )
        nh = inferred_nh
    else:
        raise ValueError(f"hidden must be 2D or 3D, got {hidden.ndim}D")

    if m > FUSED_GATED_RMSNORM_MXFP8_MAX_M:
        raise ValueError(
            f"m={m} exceeds maximum supported rows {FUSED_GATED_RMSNORM_MXFP8_MAX_M}"
        )

    total_k = nh * hd

    if gate.dtype != torch.bfloat16:
        raise ValueError(f"gate must be bfloat16, got {gate.dtype}")
    if gate.ndim == 3:
        if tuple(gate.shape) != (m, nh, hd):
            raise ValueError(
                f"3D gate must have shape ({m}, {nh}, {hd}), got {tuple(gate.shape)}"
            )
        if gate.stride(2) != 1:
            raise ValueError(
                f"3D gate innermost stride must be 1, got {gate.stride(2)}"
            )
        if gate.stride(0) < 0 or gate.stride(1) < 0:
            raise ValueError(
                f"Negative gate strides are not supported: {gate.stride()}"
            )
        gate_row_stride_bytes = int(gate.stride(0)) * 2
        gate_head_stride_bytes = int(gate.stride(1)) * 2
    elif gate.ndim == 2:
        if tuple(gate.shape) != (m, total_k):
            raise ValueError(
                f"2D gate must have shape ({m}, {total_k}), got {tuple(gate.shape)}"
            )
        if gate.stride(1) != 1:
            raise ValueError(
                f"2D gate innermost stride must be 1, got {gate.stride(1)}"
            )
        if gate.stride(0) < 0:
            raise ValueError(
                f"Negative gate strides are not supported: {gate.stride()}"
            )
        gate_row_stride_bytes = int(gate.stride(0)) * 2
        gate_head_stride_bytes = hd * 2
    else:
        raise ValueError(f"gate must be 2D or 3D, got {gate.ndim}D")

    if m > 0:
        if (gate.data_ptr() % 16) != 0:
            raise ValueError("gate data_ptr must be 16-byte aligned")
        if m > 1 and (gate_row_stride_bytes % 16) != 0:
            raise ValueError(
                f"gate row byte stride ({gate_row_stride_bytes}) must be 16-byte aligned"
            )
        if nh > 1 and (gate_head_stride_bytes % 16) != 0:
            raise ValueError(
                f"gate head byte stride ({gate_head_stride_bytes}) must be 16-byte aligned"
            )

    if weight.dtype == torch.bfloat16:
        weight_dtype = "bfloat16"
    elif weight.dtype == torch.float32:
        weight_dtype = "float32"
    else:
        raise ValueError(f"weight must be bfloat16 or float32, got {weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")
    if weight.ndim == 1 and tuple(weight.shape) == (hd,):
        per_head_weight = False
    elif weight.ndim == 2 and tuple(weight.shape) == (nh, hd):
        per_head_weight = True
    elif weight.ndim == 1 and tuple(weight.shape) == (total_k,) and nh > 1:
        per_head_weight = True
    else:
        raise ValueError(
            f"weight must have shape ({hd},), ({nh}, {hd}), or ({total_k},), "
            f"got {tuple(weight.shape)}"
        )
    if weight.numel() > 0 and (weight.data_ptr() % 16) != 0:
        raise ValueError("weight data_ptr must be 16-byte aligned")

    return (
        m,
        nh,
        hd,
        per_head_weight,
        weight_dtype,
        gate_row_stride_bytes,
        gate_head_stride_bytes,
    )


def launch_fused_gated_rmsnorm_mxfp8(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    normed_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    live_rows: torch.Tensor | None = None,
    num_heads: int | None = None,
    head_dim: int | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    min_amax: float = 0.0,
    gate_activation: str = "silu",
    norm_before_gate: bool = True,
    round_normalized: bool = False,
    scale_layout: str = "swizzled_128x4",
    fp64_norm: bool = False,
    fast_math: bool = False,
    use_pdl: bool = True,
    max_m: int | None = None,
    compiled: _FusedGatedRmsNormMxfp8Bundle | None = None,
) -> None:
    """Launch ``FusedGatedRmsNormMxfp8Kernel`` (inference-only) with strict validation."""
    if max_m is not None:
        if not _is_valid_int(max_m):
            raise TypeError(f"max_m must be an int or None, got {type(max_m).__name__}")
        if max_m < 1 or max_m > FUSED_GATED_RMSNORM_MXFP8_MAX_M:
            raise ValueError(
                f"max_m={max_m} must be in [1, {FUSED_GATED_RMSNORM_MXFP8_MAX_M}]"
            )
    if compiled is not None and not isinstance(compiled, _FusedGatedRmsNormMxfp8Bundle):
        raise TypeError(
            f"compiled must be a bundle from compile_fused_gated_rmsnorm_mxfp8, "
            f"got {type(compiled).__name__}"
        )

    for name, tensor in (
        ("hidden", hidden),
        ("gate", gate),
        ("weight", weight),
        ("q_out", q_out),
        ("scale_out", scale_out),
    ):
        _check_view_bits(name, tensor)
    for name, opt_t in (
        ("normed_out", normed_out),
        ("scale_rows_out", scale_rows_out),
        ("live_rows", live_rows),
    ):
        if opt_t is not None:
            _check_view_bits(name, opt_t)

    norm_before_gate = _validate_bool_param("norm_before_gate", norm_before_gate)
    round_normalized = _validate_bool_param("round_normalized", round_normalized)
    fp64_norm = _validate_bool_param("fp64_norm", fp64_norm)
    fast_math = _validate_bool_param("fast_math", fast_math)
    use_pdl = _validate_bool_param("use_pdl", use_pdl)

    (
        m,
        nh,
        hd,
        per_head_weight,
        weight_dtype,
        gate_row_stride_bytes,
        gate_head_stride_bytes,
    ) = _validate_and_extract_geometry(
        hidden,
        gate,
        weight,
        num_heads=num_heads,
        head_dim=head_dim,
        compiled=compiled,
    )
    nh, hd, act, layout, w_dtype = _validate_params(
        num_heads=nh,
        head_dim=hd,
        gate_activation=gate_activation,
        scale_layout=scale_layout,
        weight_dtype=weight_dtype,
    )
    eps_f = _validate_float_param("eps", eps, require_nonnegative=True)
    woff_f = _validate_float_param("weight_offset", weight_offset)
    min_amax_f = _validate_float_param("min_amax", min_amax, require_nonnegative=True)

    total_k = nh * hd
    groups_k = total_k // 32
    emit_normed = normed_out is not None
    emit_scale_rows = scale_rows_out is not None
    has_live_rows = live_rows is not None
    live_rows_i64 = False

    device = hidden.device
    check_tensors: list[tuple[str, torch.Tensor]] = [
        ("gate", gate),
        ("weight", weight),
        ("q_out", q_out),
        ("scale_out", scale_out),
    ]
    if normed_out is not None:
        check_tensors.append(("normed_out", normed_out))
    if scale_rows_out is not None:
        check_tensors.append(("scale_rows_out", scale_rows_out))
    if live_rows is not None:
        check_tensors.append(("live_rows", live_rows))
    for name, tensor in check_tensors:
        if tensor.device != device:
            raise ValueError(
                f"All tensors must be on device {device}, got {name} on {tensor.device}"
            )

    if (
        q_out.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or not q_out.is_contiguous()
    ):
        raise ValueError(
            f"q_out must be contiguous float8_e4m3fn or uint8, got {q_out.dtype}"
        )
    if tuple(q_out.shape) not in ((m, total_k), (m, nh, hd)):
        raise ValueError(
            f"q_out must have shape ({m}, {total_k}) or ({m}, {nh}, {hd}), "
            f"got {tuple(q_out.shape)}"
        )

    if scale_out.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(
            f"scale_out must be uint8 or float8_e8m0fnu, got {scale_out.dtype}"
        )
    if not scale_out.is_contiguous():
        raise ValueError("scale_out must be contiguous")
    expected_sf_2d = fused_gated_rmsnorm_mxfp8_scale_shape(
        m, nh, hd, scale_layout=layout
    )
    expected_sf_numel = expected_sf_2d[0] * expected_sf_2d[1]
    if scale_out.ndim == 2:
        if tuple(scale_out.shape) != expected_sf_2d:
            raise ValueError(
                f"scale_out must have shape {expected_sf_2d}, got {tuple(scale_out.shape)}"
            )
    elif scale_out.ndim == 1:
        if scale_out.numel() != expected_sf_numel:
            raise ValueError(
                f"1D scale_out must have numel {expected_sf_numel}, got {scale_out.numel()}"
            )
    elif scale_out.ndim == 6 and layout == "swizzled_128x4":
        row_tiles = 0 if m == 0 else align_up(m, 128) // 128
        k_tiles = (groups_k + 3) // 4
        expected_6d = (1, row_tiles, k_tiles, 32, 4, 4)
        if tuple(scale_out.shape) != expected_6d:
            raise ValueError(
                f"6D swizzled scale_out must have shape {expected_6d}, "
                f"got {tuple(scale_out.shape)}"
            )
    else:
        raise ValueError(
            f"scale_out has unsupported shape {tuple(scale_out.shape)} for layout {layout!r}"
        )

    if normed_out is not None:
        if normed_out.dtype != torch.bfloat16 or not normed_out.is_contiguous():
            raise ValueError("normed_out must be contiguous bfloat16")
        if tuple(normed_out.shape) not in ((m, total_k), (m, nh, hd)):
            raise ValueError(
                f"normed_out must have shape ({m}, {total_k}) or ({m}, {nh}, {hd}), "
                f"got {tuple(normed_out.shape)}"
            )

    if scale_rows_out is not None:
        if scale_rows_out.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(
                f"scale_rows_out must be uint8 or float8_e8m0fnu, got {scale_rows_out.dtype}"
            )
        if not scale_rows_out.is_contiguous():
            raise ValueError("scale_rows_out must be contiguous")
        if tuple(scale_rows_out.shape) not in ((m, groups_k), (1, m, groups_k)):
            raise ValueError(
                f"scale_rows_out must have shape ({m}, {groups_k}) or (1, {m}, {groups_k}), "
                f"got {tuple(scale_rows_out.shape)}"
            )

    if live_rows is not None:
        if live_rows.dtype == torch.int32:
            live_rows_i64 = False
        elif live_rows.dtype == torch.int64:
            live_rows_i64 = True
        else:
            raise ValueError(f"live_rows must be int32 or int64, got {live_rows.dtype}")
        if live_rows.numel() != 1 or not live_rows.is_contiguous():
            raise ValueError(
                f"live_rows must be a contiguous 1-element tensor, got shape {tuple(live_rows.shape)}"
            )
        live_align = 8 if live_rows_i64 else 4
        if (live_rows.data_ptr() % live_align) != 0:
            raise ValueError(f"live_rows data_ptr must be {live_align}-byte aligned")

    # Alignment checks. Swizzled 128x4 requires 16-byte alignment for SM120 TMA/MMA consumers.
    for name, tensor in (("hidden", hidden), ("q_out", q_out)):
        if tensor.numel() > 0 and (tensor.data_ptr() % 16) != 0:
            raise ValueError(f"{name} data_ptr must be 16-byte aligned")
    if (
        normed_out is not None
        and normed_out.numel() > 0
        and (normed_out.data_ptr() % 16) != 0
    ):
        raise ValueError("normed_out data_ptr must be 16-byte aligned")
    sf_align = 16 if layout == "swizzled_128x4" else (4 if (groups_k % 4) == 0 else 2)
    if scale_out.numel() > 0 and (scale_out.data_ptr() % sf_align) != 0:
        raise ValueError(
            f"scale_out data_ptr must be {sf_align}-byte aligned"
            + (
                " (required by SM120 swizzled_128x4 MMA consumers)"
                if layout == "swizzled_128x4"
                else ""
            )
        )
    if scale_rows_out is not None and scale_rows_out.numel() > 0:
        sr_align = 4 if (groups_k % 4) == 0 else 2
        if (scale_rows_out.data_ptr() % sr_align) != 0:
            raise ValueError(f"scale_rows_out data_ptr must be {sr_align}-byte aligned")

    # Destructive buffer aliasing checks. Exact in-place normed_out == hidden is allowed;
    # all partial overlaps and all overlaps with gate/weight/live_rows/other outputs are rejected.
    hidden_span = _tensor_span_bytes(hidden)
    input_spans: list[tuple[str, tuple[int, int]]] = [
        ("hidden", hidden_span),
        ("gate", _tensor_span_bytes(gate)),
        ("weight", _tensor_span_bytes(weight)),
    ]
    if live_rows is not None:
        input_spans.append(("live_rows", _tensor_span_bytes(live_rows)))

    outputs: list[tuple[str, torch.Tensor]] = [
        ("q_out", q_out),
        ("scale_out", scale_out),
    ]
    if normed_out is not None:
        outputs.append(("normed_out", normed_out))
    if scale_rows_out is not None:
        outputs.append(("scale_rows_out", scale_rows_out))

    for idx_a, (name_a, t_a) in enumerate(outputs):
        rng_a = _tensor_span_bytes(t_a)
        for in_name, in_rng in input_spans:
            overlaps = (
                _contiguous_overlaps_strided_gate(
                    rng_a,
                    gate,
                    m=m,
                    num_heads=nh,
                    head_dim=hd,
                    row_stride_bytes=gate_row_stride_bytes,
                    head_stride_bytes=gate_head_stride_bytes,
                )
                if in_name == "gate"
                else _ranges_overlap(rng_a, in_rng)
            )
            if overlaps:
                if (
                    name_a == "normed_out"
                    and in_name == "hidden"
                    and rng_a == hidden_span
                ):
                    continue
                raise ValueError(
                    f"Output buffer {name_a} must not alias input buffer {in_name}"
                )
        for name_b, t_b in outputs[idx_a + 1 :]:
            if _ranges_overlap(rng_a, _tensor_span_bytes(t_b)):
                raise ValueError(f"Output buffers {name_a} and {name_b} must not alias")

    if compiled is not None:
        if max_m is not None and max_m != compiled.max_m:
            raise ValueError(
                f"max_m={max_m} does not match compiled.max_m={compiled.max_m}"
            )
        if compiled.num_heads != nh or compiled.head_dim != hd:
            raise ValueError(
                f"compiled (num_heads={compiled.num_heads}, head_dim={compiled.head_dim}) "
                f"!= ({nh}, {hd})"
            )
        if m > compiled.max_m:
            raise ValueError(f"runtime m={m} exceeds compiled max_m={compiled.max_m}")
        if (
            compiled.gate_activation != act
            or compiled.norm_before_gate != bool(norm_before_gate)
            or compiled.per_head_weight != per_head_weight
            or compiled.weight_dtype != w_dtype
            or compiled.round_normalized != bool(round_normalized)
            or compiled.scale_layout != layout
            or compiled.emit_normed != emit_normed
            or compiled.emit_scale_rows != emit_scale_rows
            or compiled.has_live_rows != has_live_rows
            or compiled.live_rows_i64 != live_rows_i64
            or compiled.fp64_norm != bool(fp64_norm)
            or compiled.fast_math != bool(fast_math)
            or compiled.use_pdl != bool(use_pdl)
        ):
            raise ValueError("compiled bundle mode flags do not match launch arguments")
        if device.type == "cuda" and (
            device.index is not None and compiled.device_ordinal != int(device.index)
        ):
            raise ValueError(
                f"compiled bundle device_ordinal={compiled.device_ordinal} != {device.index}"
            )

    if max_m is not None and max_m < m:
        raise ValueError(f"max_m={max_m} must be >= runtime m={m}")

    if m == 0:
        return

    if device.type != "cuda":
        raise ValueError(
            f"launch_fused_gated_rmsnorm_mxfp8 requires CUDA tensors, got {device}"
        )

    dev_ord = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    _check_blackwell_capability(dev_ord)

    if compiled is None:
        plan_m = m if max_m is None else int(max_m)
        compiled = compile_fused_gated_rmsnorm_mxfp8(
            max_m=plan_m,
            num_heads=nh,
            head_dim=hd,
            gate_activation=act,
            norm_before_gate=norm_before_gate,
            per_head_weight=per_head_weight,
            weight_dtype=w_dtype,
            round_normalized=round_normalized,
            scale_layout=layout,
            emit_normed=emit_normed,
            emit_scale_rows=emit_scale_rows,
            has_live_rows=has_live_rows,
            live_rows_i64=live_rows_i64,
            fast_math=fast_math,
            fp64_norm=fp64_norm,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

    c_kernel = compiled._kernels[0]
    if _is_unresolved_deferred_kernel(c_kernel):
        with torch.cuda.device(dev_ord):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "launch_fused_gated_rmsnorm_mxfp8 cannot lazily resolve a "
                    "DeferredCuTeKernel during CUDA graph capture; materialize first"
                )

    w_ctype = Float32 if w_dtype == "float32" else BFloat16
    normed_ptr = (
        _ptr_gmem(normed_out, BFloat16)
        if normed_out is not None
        else _ptr_gmem(hidden, BFloat16)
    )
    sf_ptr = _ptr_gmem(scale_out, Uint8, align=16 if layout == "swizzled_128x4" else 2)
    sr_ptr = (
        _ptr_gmem(scale_rows_out, Uint8, align=2)
        if scale_rows_out is not None
        else _ptr_gmem(scale_out, Uint8, align=2)
    )
    live_ctype = Uint64 if live_rows_i64 else Uint32
    live_align = 8 if live_rows_i64 else 4
    live_ptr = (
        _ptr_gmem(live_rows, live_ctype, align=live_align)
        if live_rows is not None
        else _ptr_gmem(hidden, live_ctype, align=live_align)
    )
    runtime_rows_padded = align_up(m, 128) if layout == "swizzled_128x4" else m
    runtime_grid_ctas = min(
        runtime_rows_padded, FUSED_GATED_RMSNORM_MXFP8_MAX_GRID_CTAS
    )

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(hidden, BFloat16),
                _ptr_gmem(gate, BFloat16),
                _ptr_gmem(weight, w_ctype),
                normed_ptr,
                _ptr_gmem(q_out, Uint8),
                sf_ptr,
                sr_ptr,
                live_ptr,
                Int64(gate_row_stride_bytes),
                Int64(gate_head_stride_bytes),
                Float32(eps_f),
                Float32(woff_f),
                Float32(min_amax_f),
                Int32(m),
                Int32(runtime_rows_padded),
                Int32(runtime_grid_ctas),
                current_cuda_stream(),
            ),
        )


__all__ = [
    "FUSED_GATED_RMSNORM_MXFP8_GATE_ACTIVATIONS",
    "FUSED_GATED_RMSNORM_MXFP8_HEAD_DIMS",
    "FUSED_GATED_RMSNORM_MXFP8_MAX_GRID_CTAS",
    "FUSED_GATED_RMSNORM_MXFP8_MAX_K",
    "FUSED_GATED_RMSNORM_MXFP8_MAX_M",
    "FUSED_GATED_RMSNORM_MXFP8_MIN_K",
    "FUSED_GATED_RMSNORM_MXFP8_SCALE_LAYOUTS",
    "FUSED_GATED_RMSNORM_MXFP8_THREADS",
    "FUSED_GATED_RMSNORM_MXFP8_WARPS",
    "FUSED_GATED_RMSNORM_MXFP8_WEIGHT_DTYPES",
    "FusedGatedRmsNormMxfp8Kernel",
    "clear_fused_gated_rmsnorm_mxfp8_cache",
    "compile_fused_gated_rmsnorm_mxfp8",
    "fused_gated_rmsnorm_mxfp8_scale_shape",
    "fused_gated_rmsnorm_mxfp8_supported",
    "is_supported",
    "launch_fused_gated_rmsnorm_mxfp8",
]
