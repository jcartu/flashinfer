# Copyright (c) 2025 by the b12x authors.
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

"""SM120 single-launch fused 4-stream mHC combine + RMSNorm + block-32 MXFP8 quantizer.

Replaces the 3-kernel unfused pipeline::

    b12x.norm.mhc.run_collapse  (reads [M, 4, D] BF16, writes [M, D] BF16)
      -> b12x.norm.torch_rmsnorm (reads [M, D] BF16, writes [M, D] BF16)
      -> b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute (reads [M, D] BF16, writes FP8 + UE8M0)

with a single Blackwell SM120/SM121 CuTe-DSL launch (17.03 MD -> 9.03 MD bytes):

- 1 CTA per row (256 threads for D <= 2048, 512 threads for D > 2048), dynamic
  runtime ``grid_x`` capped at ``4096`` CTAs with 64-bit grid-stride row indexing.
- Single coalesced 128-bit (``ld.global.v4.u32``) read across all 4 streams;
  combined row stays register-resident (8-32 FP32 regs/thread, 0 spills; only
  36-136 B logical SMEM provisioned automatically by ``SmemAllocator`` for the
  warp-to-CTA ``sum_sq`` reduction and disjoint broadcast slot).
- Supports weighted 4-stream contraction (``pre_mix: [M, 4]`` FP32/BF16) or
  uniform ``0.25`` collapse (``pre_mix=None``), optional intermediate BF16
  rounding of the combined row (``round_combined=True`` matches ``_MhcCollapse``),
  both full-rate IEEE-754 ``norm_precision="fp32"`` (with exact reciprocal-overflow
  division fallback for subnormal denominators) and pure-FP64 ``"fp64"`` RMSNorm
  + FP64 weight-offset affine + single-rounded IEEE-754 FP64->BF16 conversion
  with BF16/FP32 weights, ``weight_offset``, and ``eps_outside_sqrt``.
- Bit-exact block-32 MXFP8 E4M3/UE8M0 quantization matching
  ``b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute`` (``pow2_ceil_ue8m0``
  + ``ue8m0_to_output_scale`` + ``cvt_f32x4_to_e4m3x4``), writing either
  ``swizzled_128x4`` MMA scale tiles (with deterministic ``0x7F`` pad rows) or
  ``linear`` ``[M, D // 32]`` scales via half-warp ``st.global.u32``.
- Built-in SM120 PDL (``griddepcontrol_wait`` at entry; ``sync_threads`` +
  ``griddepcontrol_launch_dependents`` at exit), two-level ``_KERNEL_CACHE`` +
  ``_EXEC_CACHE`` registered with ``b12x._lib.program_cache``, and full CUDA
  graph capture guards.
"""

from __future__ import annotations

import ctypes
import math
import threading
from contextlib import nullcontext
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    attach_programs,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.gating import default_is_supported, is_b12x
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pack_f32x2_to_bf16x2,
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
    ld_global_f32,
    ld_global_u16,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream

FUSED_MHC_COMBINE_NORM_MXFP8_STREAMS = 4
FUSED_MHC_COMBINE_NORM_MXFP8_MIN_HIDDEN = 128
FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN = 16384
FUSED_MHC_COMBINE_NORM_MXFP8_HIDDEN_MULTIPLE = 128
FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS = 1_048_576
FUSED_MHC_COMBINE_NORM_MXFP8_MAX_GRID_CTAS = 4096
FUSED_MHC_COMBINE_NORM_MXFP8_NORM_PRECISIONS = ("fp32", "fp64")
FUSED_MHC_COMBINE_NORM_MXFP8_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
FUSED_MHC_COMBINE_NORM_MXFP8_WEIGHT_DTYPES = ("bfloat16", "float32")
FUSED_MHC_COMBINE_NORM_MXFP8_PRE_MIX_DTYPES = ("float32", "bfloat16")
FUSED_MHC_COMBINE_NORM_MXFP8_MIN_AMAX_VALUES = (0.0, 1e-4)

_CACHE_LOCK = threading.RLock()
_KERNEL_CACHE: dict[tuple, "_FusedMhcCombineNormMxfp8Bundle"] = {}
_EXEC_CACHE: dict[tuple, object] = {}
_CAPABILITY_OK_DEVICES: set[int] = set()
register_program_cache(_KERNEL_CACHE, lock=_CACHE_LOCK)
register_program_cache(_EXEC_CACHE, lock=_CACHE_LOCK)


# =============================================================================
# Pure Register PTX Helpers (IEEE-754 FP32 sqrt & FP64 RMSNorm)
# =============================================================================


@dsl_user_op
def _sqrt_rn_f32_ptx(x: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE-754 FP32 round-to-nearest square root."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u16_bf16_to_f32_ptx(bits: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert low-16-bit BF16 pattern in a u32 register to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 tmp; shl.b32 tmp, $1, 16; mov.b32 $0, tmp; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_fma_f32_sq_ptx(x: Float32, acc: Float64, *, loc=None, ip=None) -> Float64:
    """Exact FP64 FMA: ``acc + float64(x) * float64(x)``."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float32(x).ir_value(loc=loc, ip=ip),
                Float64(acc).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .f64 xd; cvt.f64.f32 xd, $1; fma.rn.f64 $0, xd, xd, $2; }",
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
    """Exact IEEE-754 FP64 addition."""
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
def _shfl_xor_f64_ptx(val: Float64, offset: Int32, *, loc=None, ip=None) -> Float64:
    """Full-warp FP64 butterfly shuffle via two 32-bit shfl.sync.bfly.b32 ops."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float64(val).ir_value(loc=loc, ip=ip),
                Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi, plo, phi;
                mov.b64 {lo, hi}, $1;
                shfl.sync.bfly.b32 plo, lo, $2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, $2, 0x1f, 0xffffffff;
                mov.b64 $0, {plo, phi};
            }
            """,
            "=d,d,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _inv_rms_f64_ptx(
    sum_sq: Float64,
    dim_f32: Float32,
    eps_f32: Float32,
    *,
    eps_outside_sqrt: bool = False,
    loc=None,
    ip=None,
) -> Float64:
    """Compute exact FP64 inverse RMS with zero-denominator guard (returns 0.0)."""
    if eps_outside_sqrt:
        asm = """
        {
            .reg .f64 dd, ed, mean_sq, rms, denom, one, zero, inv;
            .reg .pred p;
            cvt.f64.f32 dd, $2;
            cvt.f64.f32 ed, $3;
            div.rn.f64 mean_sq, $1, dd;
            sqrt.rn.f64 rms, mean_sq;
            add.rn.f64 denom, rms, ed;
            mov.f64 one, 0d3FF0000000000000;
            mov.f64 zero, 0d0000000000000000;
            setp.gt.f64 p, denom, zero;
            div.rn.f64 inv, one, denom;
            selp.f64 $0, inv, zero, p;
        }
        """
    else:
        asm = """
        {
            .reg .f64 dd, ed, mean_sq, denom, rms, one, zero, inv;
            .reg .pred p;
            cvt.f64.f32 dd, $2;
            cvt.f64.f32 ed, $3;
            div.rn.f64 mean_sq, $1, dd;
            add.rn.f64 denom, mean_sq, ed;
            sqrt.rn.f64 rms, denom;
            mov.f64 one, 0d3FF0000000000000;
            mov.f64 zero, 0d0000000000000000;
            setp.gt.f64 p, rms, zero;
            div.rn.f64 inv, one, rms;
            selp.f64 $0, inv, zero, p;
        }
        """
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float64(sum_sq).ir_value(loc=loc, ip=ip),
                Float32(dim_f32).ir_value(loc=loc, ip=ip),
                Float32(eps_f32).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=d,d,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _affine_f64_to_f32_rto_ptx(
    x: Float32,
    inv_rms: Float64,
    weight: Float32,
    weight_offset: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Compute pure-FP64 ``(f64(x) * inv_rms) * (f64(weight) + f64(weight_offset))``
    and convert FP64 -> FP32 with Boldo-Melquiond round-to-odd (sticky LSB) so the
    subsequent ``cvt.rn.bf16x2.f32`` produces exact single-rounded IEEE-754
    binary64 -> bfloat16 with zero double-rounding.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(x).ir_value(loc=loc, ip=ip),
                Float64(inv_rms).ir_value(loc=loc, ip=ip),
                Float32(weight).ir_value(loc=loc, ip=ip),
                Float32(weight_offset).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f64 xd, wd, od, weff, normed, yd, back;
                .reg .f32 frz;
                .reg .b32 bits, odd;
                .reg .pred inexact;
                cvt.f64.f32 xd, $1;
                cvt.f64.f32 wd, $3;
                cvt.f64.f32 od, $4;
                add.rn.f64 weff, wd, od;
                mul.rn.f64 normed, xd, $2;
                mul.rn.f64 yd, normed, weff;
                cvt.rz.f32.f64 frz, yd;
                cvt.f64.f32 back, frz;
                setp.ne.f64 inexact, yd, back;
                mov.b32 bits, frz;
                or.b32 odd, bits, 1;
                selp.b32 bits, odd, bits, inexact;
                mov.b32 $0, bits;
            }
            """,
            "=f,f,d,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# Validation & Capability Gating Helpers
# =============================================================================


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_bool_param(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise TypeError(
            f"Fused mHC Combine+Norm+MXFP8 {name} must be a bool, got {type(val).__name__}"
        )
    return val


def _validate_float_param(
    name: str, val: object, *, require_nonnegative: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a finite float, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if require_nonnegative and f < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {val!r}")
    narrowed = float(ctypes.c_float(f).value)
    if not math.isfinite(narrowed):
        raise ValueError(f"{name} overflows float32, got {val!r}")
    return narrowed


def _validate_min_amax(min_amax: object) -> float:
    if isinstance(min_amax, bool) or not isinstance(min_amax, (int, float)):
        raise TypeError(f"min_amax must be 0.0 or 1e-4, got {type(min_amax).__name__}")
    val = float(min_amax)
    if val not in FUSED_MHC_COMBINE_NORM_MXFP8_MIN_AMAX_VALUES:
        raise ValueError(
            f"min_amax must be one of {FUSED_MHC_COMBINE_NORM_MXFP8_MIN_AMAX_VALUES}, got {min_amax!r}"
        )
    return val


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` supports SM12x b12x execution and CuTe-DSL >= 4.6.0."""
    if isinstance(device, bool):
        raise TypeError("device must not be a bool")
    if isinstance(device, int):
        if device < 0:
            return False
        if not torch.cuda.is_available() or device >= torch.cuda.device_count():
            return False
        dev: torch.device | str | None = torch.device("cuda", device)
    elif isinstance(device, str):
        try:
            parsed = torch.device(device)
        except (RuntimeError, ValueError, TypeError):
            return False
        if parsed.type != "cuda":
            return False
        if parsed.index is not None and (
            not torch.cuda.is_available()
            or parsed.index < 0
            or parsed.index >= torch.cuda.device_count()
        ):
            return False
        dev = parsed
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        if device.index is not None and (
            not torch.cuda.is_available()
            or device.index < 0
            or device.index >= torch.cuda.device_count()
        ):
            return False
        dev = device
    elif device is None:
        dev = None
    else:
        return False
    try:
        return bool(default_is_supported(dev))
    except (RuntimeError, ValueError, AssertionError):
        return False


def _check_blackwell_capability(device_ordinal: int) -> None:
    with _CACHE_LOCK:
        if device_ordinal in _CAPABILITY_OK_DEVICES:
            return
    if torch.cuda.is_available():
        if not is_b12x(torch.device("cuda", device_ordinal)):
            major, minor = torch.cuda.get_device_capability(device_ordinal)
            raise RuntimeError(
                f"FusedMhcCombineNormMxfp8Kernel requires Blackwell SM12x (b12x), "
                f"got sm_{major}{minor} on cuda:{device_ordinal}"
            )
        with _CACHE_LOCK:
            _CAPABILITY_OK_DEVICES.add(device_ordinal)


def _compute_runtime_grid_ctas(num_tokens: int, scale_layout: str) -> int:
    """Compute dynamic runtime CTA count capped by FUSED_MHC_COMBINE_NORM_MXFP8_MAX_GRID_CTAS."""
    if num_tokens <= 0:
        return 0
    rows = (
        align_up(int(num_tokens), 128)
        if scale_layout == "swizzled_128x4"
        else int(num_tokens)
    )
    return min(rows, FUSED_MHC_COMBINE_NORM_MXFP8_MAX_GRID_CTAS)


def _threads_for_hidden(hidden_size: int) -> int:
    return 256 if hidden_size <= 2048 else 512


def mxfp8_scale_nbytes(num_tokens: int, hidden_size: int, scale_layout: str) -> int:
    """Return required UE8M0 scale byte count for ``(num_tokens, hidden_size, scale_layout)``."""
    if not _is_valid_int(num_tokens) or num_tokens < 0:
        raise ValueError(f"num_tokens must be a non-negative int, got {num_tokens!r}")
    if (
        not _is_valid_int(hidden_size)
        or hidden_size < FUSED_MHC_COMBINE_NORM_MXFP8_MIN_HIDDEN
        or hidden_size > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN
        or (hidden_size % FUSED_MHC_COMBINE_NORM_MXFP8_HIDDEN_MULTIPLE) != 0
    ):
        raise ValueError(
            f"hidden_size must be a multiple of 128 in "
            f"[{FUSED_MHC_COMBINE_NORM_MXFP8_MIN_HIDDEN}, "
            f"{FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN}], got {hidden_size!r}"
        )
    if scale_layout == "swizzled_128x4":
        return ((num_tokens + 127) // 128) * (hidden_size // 128) * 512
    if scale_layout == "linear":
        return num_tokens * (hidden_size // 32)
    raise ValueError(
        f"scale_layout must be one of {FUSED_MHC_COMBINE_NORM_MXFP8_SCALE_LAYOUTS}, "
        f"got {scale_layout!r}"
    )


def _validate_params(
    *,
    hidden_size: int,
    norm_precision: str,
    scale_layout: str,
    weight_dtype: str,
    pre_mix_dtype: str,
    min_amax: float,
) -> tuple[int, str, str, str, str, float]:
    if (
        not _is_valid_int(hidden_size)
        or hidden_size < FUSED_MHC_COMBINE_NORM_MXFP8_MIN_HIDDEN
        or hidden_size > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN
        or (hidden_size % FUSED_MHC_COMBINE_NORM_MXFP8_HIDDEN_MULTIPLE) != 0
    ):
        raise ValueError(
            f"hidden_size must be a multiple of 128 in "
            f"[{FUSED_MHC_COMBINE_NORM_MXFP8_MIN_HIDDEN}, "
            f"{FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN}], got {hidden_size!r}"
        )
    if (
        not isinstance(norm_precision, str)
        or norm_precision not in FUSED_MHC_COMBINE_NORM_MXFP8_NORM_PRECISIONS
    ):
        raise ValueError(
            f"norm_precision must be one of "
            f"{FUSED_MHC_COMBINE_NORM_MXFP8_NORM_PRECISIONS}, got {norm_precision!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_MHC_COMBINE_NORM_MXFP8_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"scale_layout must be one of "
            f"{FUSED_MHC_COMBINE_NORM_MXFP8_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    if (
        not isinstance(weight_dtype, str)
        or weight_dtype not in FUSED_MHC_COMBINE_NORM_MXFP8_WEIGHT_DTYPES
    ):
        raise ValueError(
            f"weight_dtype must be one of "
            f"{FUSED_MHC_COMBINE_NORM_MXFP8_WEIGHT_DTYPES}, got {weight_dtype!r}"
        )
    if (
        not isinstance(pre_mix_dtype, str)
        or pre_mix_dtype not in FUSED_MHC_COMBINE_NORM_MXFP8_PRE_MIX_DTYPES
    ):
        raise ValueError(
            f"pre_mix_dtype must be one of "
            f"{FUSED_MHC_COMBINE_NORM_MXFP8_PRE_MIX_DTYPES}, got {pre_mix_dtype!r}"
        )
    min_amax_f = _validate_min_amax(min_amax)
    return (
        int(hidden_size),
        norm_precision,
        scale_layout,
        weight_dtype,
        pre_mix_dtype,
        min_amax_f,
    )


def fused_mhc_combine_norm_mxfp8_supported(
    *,
    num_tokens: int,
    hidden_size: int,
    norm_precision: str = "fp32",
    scale_layout: str = "swizzled_128x4",
    weight_dtype: str = "bfloat16",
    pre_mix_dtype: str = "float32",
    min_amax: float = 0.0,
) -> bool:
    """Pure device-free geometry and parameter predicate for FusedMhcCombineNormMxfp8Kernel."""
    if (
        not _is_valid_int(num_tokens)
        or num_tokens < 0
        or num_tokens > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS
    ):
        return False
    try:
        _validate_params(
            hidden_size=hidden_size,
            norm_precision=norm_precision,
            scale_layout=scale_layout,
            weight_dtype=weight_dtype,
            pre_mix_dtype=pre_mix_dtype,
            min_amax=min_amax,
        )
    except (TypeError, ValueError):
        return False
    return True


# =============================================================================
# CuTe-DSL SM120 Kernel
# =============================================================================


class FusedMhcCombineNormMxfp8Kernel:
    """Single-launch SM120 4-stream mHC combine + RMSNorm + block-32 MXFP8 quantizer."""

    def __init__(
        self,
        *,
        max_tokens: int,
        hidden_size: int,
        has_pre_mix: bool = True,
        pre_mix_dtype: str = "float32",
        weight_dtype: str = "bfloat16",
        norm_precision: str = "fp32",
        scale_layout: str = "swizzled_128x4",
        round_combined: bool = False,
        eps_outside_sqrt: bool = False,
        emit_norm_bf16: bool = False,
        emit_combined_bf16: bool = False,
        min_amax: float = 0.0,
        use_pdl: bool = True,
    ) -> None:
        if (
            not _is_valid_int(max_tokens)
            or max_tokens < 1
            or max_tokens > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS
        ):
            raise ValueError(
                f"max_tokens must be in [1, {FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS}], "
                f"got {max_tokens!r}"
            )
        has_pre_mix = _validate_bool_param("has_pre_mix", has_pre_mix)
        round_combined = _validate_bool_param("round_combined", round_combined)
        eps_outside_sqrt = _validate_bool_param("eps_outside_sqrt", eps_outside_sqrt)
        emit_norm_bf16 = _validate_bool_param("emit_norm_bf16", emit_norm_bf16)
        emit_combined_bf16 = _validate_bool_param(
            "emit_combined_bf16", emit_combined_bf16
        )
        use_pdl = _validate_bool_param("use_pdl", use_pdl)

        hd, np_s, sl_s, wdt, pmdt, min_amax_f = _validate_params(
            hidden_size=hidden_size,
            norm_precision=norm_precision,
            scale_layout=scale_layout,
            weight_dtype=weight_dtype,
            pre_mix_dtype=pre_mix_dtype,
            min_amax=min_amax,
        )

        self.max_tokens = int(max_tokens)
        self.hidden_size = hd
        self.has_pre_mix = has_pre_mix
        self.pre_mix_dtype = pmdt if has_pre_mix else "float32"
        self.pre_mix_is_f32 = self.pre_mix_dtype == "float32"
        self.weight_dtype = wdt
        self.weight_is_f32 = wdt == "float32"
        self.norm_precision = np_s
        self.use_fp64 = np_s == "fp64"
        self.scale_layout = sl_s
        self.is_swizzled = sl_s == "swizzled_128x4"
        self.round_combined = round_combined
        self.eps_outside_sqrt = eps_outside_sqrt
        self.emit_norm_bf16 = emit_norm_bf16
        self.emit_combined_bf16 = emit_combined_bf16
        self.min_amax = min_amax_f
        self.use_pdl = use_pdl

        self.threads = _threads_for_hidden(hd)
        self.warps = self.threads // 32
        self.total_packs = hd // 8  # Each thread processes 8 elements per pass
        self.num_passes = (self.total_packs + self.threads - 1) // self.threads
        self.k_tiles = hd // 128

    def smem_bytes(self) -> int:
        """Return logical shared memory footprint in bytes.

        Layout: ``warps`` warp-partial slots plus 1 disjoint broadcast slot for
        ``inv_rms`` (and 1 additional FP32 slot for ``denom`` when
        ``eps_outside_sqrt=True`` on FP32). ``SmemAllocator`` provisions the
        aligned dynamic shared memory segment automatically at ``.launch(...)``.
        """
        if self.use_fp64:
            return (self.warps + 1) * 8
        slots = self.warps + (2 if self.eps_outside_sqrt else 1)
        return slots * 4

    @cute.jit
    def _load_weight_8(self, w_base: Int64, elem_offset: Int32, weight_offset: Float32):
        w = cute.make_rmem_tensor((8,), Float32)
        if cutlass.const_expr(self.weight_is_f32):
            addr = w_base + Int64(elem_offset) * Int64(4)
            f0, f1, f2, f3 = ld_global_v4_f32(addr)
            f4, f5, f6, f7 = ld_global_v4_f32(addr + Int64(16))
            if cutlass.const_expr(self.use_fp64):
                w[0] = f0
                w[1] = f1
                w[2] = f2
                w[3] = f3
                w[4] = f4
                w[5] = f5
                w[6] = f6
                w[7] = f7
            else:
                w[0] = f0 + weight_offset
                w[1] = f1 + weight_offset
                w[2] = f2 + weight_offset
                w[3] = f3 + weight_offset
                w[4] = f4 + weight_offset
                w[5] = f5 + weight_offset
                w[6] = f6 + weight_offset
                w[7] = f7 + weight_offset
        else:
            addr = w_base + Int64(elem_offset) * Int64(2)
            u0, u1, u2, u3 = ld_global_v4_u32(addr)
            if cutlass.const_expr(self.use_fp64):
                w[0] = u32_as_f32(u0 << Uint32(16))
                w[1] = u32_as_f32(u0 & Uint32(0xFFFF0000))
                w[2] = u32_as_f32(u1 << Uint32(16))
                w[3] = u32_as_f32(u1 & Uint32(0xFFFF0000))
                w[4] = u32_as_f32(u2 << Uint32(16))
                w[5] = u32_as_f32(u2 & Uint32(0xFFFF0000))
                w[6] = u32_as_f32(u3 << Uint32(16))
                w[7] = u32_as_f32(u3 & Uint32(0xFFFF0000))
            else:
                w[0] = u32_as_f32(u0 << Uint32(16)) + weight_offset
                w[1] = u32_as_f32(u0 & Uint32(0xFFFF0000)) + weight_offset
                w[2] = u32_as_f32(u1 << Uint32(16)) + weight_offset
                w[3] = u32_as_f32(u1 & Uint32(0xFFFF0000)) + weight_offset
                w[4] = u32_as_f32(u2 << Uint32(16)) + weight_offset
                w[5] = u32_as_f32(u2 & Uint32(0xFFFF0000)) + weight_offset
                w[6] = u32_as_f32(u3 << Uint32(16)) + weight_offset
                w[7] = u32_as_f32(u3 & Uint32(0xFFFF0000)) + weight_offset
        return w

    @cute.jit
    def _quantize_and_store_pack(
        self,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        pack: Int32,
        in_bounds,
        lane: Int32,
        fp8_row_base: Int64,
        scale_row_base: Int64,
    ):
        """Quantize 8 BF16 elements per thread (32 elements per 4-lane quad) into MXFP8."""
        qv0 = u32_as_f32(p0 << Uint32(16))
        qv1 = u32_as_f32(p0 & Uint32(0xFFFF0000))
        qv2 = u32_as_f32(p1 << Uint32(16))
        qv3 = u32_as_f32(p1 & Uint32(0xFFFF0000))
        qv4 = u32_as_f32(p2 << Uint32(16))
        qv5 = u32_as_f32(p2 & Uint32(0xFFFF0000))
        qv6 = u32_as_f32(p3 << Uint32(16))
        qv7 = u32_as_f32(p3 & Uint32(0xFFFF0000))

        # Keep all warp shuffles unconditional across all 32 lanes.
        max_abs = fabs_f32(qv0)
        max_abs = fmax_f32(max_abs, fabs_f32(qv1))
        max_abs = fmax_f32(max_abs, fabs_f32(qv2))
        max_abs = fmax_f32(max_abs, fabs_f32(qv3))
        max_abs = fmax_f32(max_abs, fabs_f32(qv4))
        max_abs = fmax_f32(max_abs, fabs_f32(qv5))
        max_abs = fmax_f32(max_abs, fabs_f32(qv6))
        max_abs = fmax_f32(max_abs, fabs_f32(qv7))
        for shift in cutlass.range_constexpr(2):
            max_abs = fmax_f32(
                max_abs,
                cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
            )
        if cutlass.const_expr(self.min_amax > 0.0):
            max_abs = fmax_f32(max_abs, Float32(self.min_amax))
        if not in_bounds:
            max_abs = Float32(0.0)
        _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
        if max_abs == Float32(0.0):
            scale_byte = Uint32(127)
        if in_bounds:
            inv_scale = ue8m0_to_output_scale(scale_byte)
            q0 = cvt_f32x4_to_e4m3x4(
                qv0 * inv_scale,
                qv1 * inv_scale,
                qv2 * inv_scale,
                qv3 * inv_scale,
            )
            q1 = cvt_f32x4_to_e4m3x4(
                qv4 * inv_scale,
                qv5 * inv_scale,
                qv6 * inv_scale,
                qv7 * inv_scale,
            )
            st_global_v2_u32(fp8_row_base + Int64(pack) * Int64(8), q0, q1)

        half_lane0 = (lane >> Int32(4)) << Int32(4)
        sb0 = scale_byte & Uint32(0xFF)
        sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
        sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
        sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
        packed_sf = sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
        if in_bounds and (lane & Int32(15)) == Int32(0):
            if cutlass.const_expr(self.is_swizzled):
                st_global_u32(
                    scale_row_base + Int64(pack >> Int32(4)) * Int64(512),
                    packed_sf,
                )
            else:
                st_global_u32(
                    scale_row_base + Int64(pack >> Int32(2)),
                    packed_sf,
                )

    @cute.jit
    def __call__(
        self,
        state_ptr: cute.Pointer,
        pre_mix_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        fp8_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        norm_out_ptr: cute.Pointer,
        combined_out_ptr: cute.Pointer,
        state_row_stride_b: Int64,
        state_stream_stride_b: Int64,
        pre_mix_row_stride_b: Int64,
        norm_out_row_stride_b: Int64,
        combined_out_row_stride_b: Int64,
        eps: Float32,
        weight_offset: Float32,
        runtime_m: Int64,
        runtime_rows: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            state_ptr,
            pre_mix_ptr,
            weight_ptr,
            fp8_out_ptr,
            scale_out_ptr,
            norm_out_ptr,
            combined_out_ptr,
            state_row_stride_b,
            state_stream_stride_b,
            pre_mix_row_stride_b,
            norm_out_row_stride_b,
            combined_out_row_stride_b,
            eps,
            weight_offset,
            runtime_m,
            runtime_rows,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        state_ptr: cute.Pointer,
        pre_mix_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        fp8_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        norm_out_ptr: cute.Pointer,
        combined_out_ptr: cute.Pointer,
        state_row_stride_b: Int64,
        state_stream_stride_b: Int64,
        pre_mix_row_stride_b: Int64,
        norm_out_row_stride_b: Int64,
        combined_out_row_stride_b: Int64,
        eps: Float32,
        weight_offset: Float32,
        runtime_m: Int64,
        runtime_rows: Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        allocator = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.use_fp64):
            # Slots [0..warps-1] hold warp partials; slot [warps] holds the
            # broadcast inv_rms so consecutive grid-stride rows never race.
            smem_partials = allocator.allocate_tensor(
                Float64, cute.make_layout((self.warps + 1,)), byte_alignment=16
            )
        else:
            # Slots [0..warps-1] hold warp partials; slot [warps] holds inv_rms;
            # optional slot [warps+1] holds denom when eps_outside_sqrt=True.
            smem_partials = allocator.allocate_tensor(
                Float32,
                cute.make_layout((self.warps + (2 if self.eps_outside_sqrt else 1),)),
                byte_alignment=16,
            )

        state_base = state_ptr.toint()
        pre_base = pre_mix_ptr.toint()
        w_base = weight_ptr.toint()
        fp8_base = fp8_out_ptr.toint()
        scale_base = scale_out_ptr.toint()
        norm_out_base = norm_out_ptr.toint()
        comb_out_base = combined_out_ptr.toint()

        row = Int64(bid)
        while row < runtime_rows:
            if row < runtime_m:
                # 1. Load per-token 4-stream mixing weights
                p0 = Float32(0.25)
                p1 = Float32(0.25)
                p2 = Float32(0.25)
                p3 = Float32(0.25)
                if cutlass.const_expr(self.has_pre_mix):
                    pm_row = pre_base + row * pre_mix_row_stride_b
                    if cutlass.const_expr(self.pre_mix_is_f32):
                        p0 = ld_global_f32(pm_row)
                        p1 = ld_global_f32(pm_row + Int64(4))
                        p2 = ld_global_f32(pm_row + Int64(8))
                        p3 = ld_global_f32(pm_row + Int64(12))
                    else:
                        p0 = _u16_bf16_to_f32_ptx(Uint32(ld_global_u16(pm_row)))
                        p1 = _u16_bf16_to_f32_ptx(
                            Uint32(ld_global_u16(pm_row + Int64(2)))
                        )
                        p2 = _u16_bf16_to_f32_ptx(
                            Uint32(ld_global_u16(pm_row + Int64(4)))
                        )
                        p3 = _u16_bf16_to_f32_ptx(
                            Uint32(ld_global_u16(pm_row + Int64(6)))
                        )

                # 2. Single global read of all 4 streams -> register-resident combined row + sum_sq
                comb_reg = cute.make_rmem_tensor((self.num_passes, 8), Float32)
                s0_row = state_base + row * state_row_stride_b
                s1_row = s0_row + state_stream_stride_b
                s2_row = s1_row + state_stream_stride_b
                s3_row = s2_row + state_stream_stride_b
                comb_row_out = comb_out_base + row * combined_out_row_stride_b

                local_sq_f32 = Float32(0.0)
                local_sq_f64 = Float64(0.0)

                for pass_idx in cutlass.range_constexpr(self.num_passes):
                    pack = Int32(pass_idx * self.threads) + tid
                    in_bounds = pack < Int32(self.total_packs)
                    if in_bounds:
                        byte_off = Int64(pack) * Int64(16)
                        a0, a1, a2, a3 = ld_global_v4_u32(s0_row + byte_off)
                        b0, b1, b2, b3 = ld_global_v4_u32(s1_row + byte_off)
                        c0, c1, c2, c3 = ld_global_v4_u32(s2_row + byte_off)
                        d0, d1, d2, d3 = ld_global_v4_u32(s3_row + byte_off)

                        v0 = (
                            p0 * u32_as_f32(a0 << Uint32(16))
                            + p1 * u32_as_f32(b0 << Uint32(16))
                            + p2 * u32_as_f32(c0 << Uint32(16))
                            + p3 * u32_as_f32(d0 << Uint32(16))
                        )
                        v1 = (
                            p0 * u32_as_f32(a0 & Uint32(0xFFFF0000))
                            + p1 * u32_as_f32(b0 & Uint32(0xFFFF0000))
                            + p2 * u32_as_f32(c0 & Uint32(0xFFFF0000))
                            + p3 * u32_as_f32(d0 & Uint32(0xFFFF0000))
                        )
                        v2 = (
                            p0 * u32_as_f32(a1 << Uint32(16))
                            + p1 * u32_as_f32(b1 << Uint32(16))
                            + p2 * u32_as_f32(c1 << Uint32(16))
                            + p3 * u32_as_f32(d1 << Uint32(16))
                        )
                        v3 = (
                            p0 * u32_as_f32(a1 & Uint32(0xFFFF0000))
                            + p1 * u32_as_f32(b1 & Uint32(0xFFFF0000))
                            + p2 * u32_as_f32(c1 & Uint32(0xFFFF0000))
                            + p3 * u32_as_f32(d1 & Uint32(0xFFFF0000))
                        )
                        v4 = (
                            p0 * u32_as_f32(a2 << Uint32(16))
                            + p1 * u32_as_f32(b2 << Uint32(16))
                            + p2 * u32_as_f32(c2 << Uint32(16))
                            + p3 * u32_as_f32(d2 << Uint32(16))
                        )
                        v5 = (
                            p0 * u32_as_f32(a2 & Uint32(0xFFFF0000))
                            + p1 * u32_as_f32(b2 & Uint32(0xFFFF0000))
                            + p2 * u32_as_f32(c2 & Uint32(0xFFFF0000))
                            + p3 * u32_as_f32(d2 & Uint32(0xFFFF0000))
                        )
                        v6 = (
                            p0 * u32_as_f32(a3 << Uint32(16))
                            + p1 * u32_as_f32(b3 << Uint32(16))
                            + p2 * u32_as_f32(c3 << Uint32(16))
                            + p3 * u32_as_f32(d3 << Uint32(16))
                        )
                        v7 = (
                            p0 * u32_as_f32(a3 & Uint32(0xFFFF0000))
                            + p1 * u32_as_f32(b3 & Uint32(0xFFFF0000))
                            + p2 * u32_as_f32(c3 & Uint32(0xFFFF0000))
                            + p3 * u32_as_f32(d3 & Uint32(0xFFFF0000))
                        )

                        if cutlass.const_expr(
                            self.round_combined or self.emit_combined_bf16
                        ):
                            cw0 = pack_f32x2_to_bf16x2(v0, v1)
                            cw1 = pack_f32x2_to_bf16x2(v2, v3)
                            cw2 = pack_f32x2_to_bf16x2(v4, v5)
                            cw3 = pack_f32x2_to_bf16x2(v6, v7)
                            if cutlass.const_expr(self.emit_combined_bf16):
                                st_global_v4_u32(
                                    comb_row_out + byte_off, cw0, cw1, cw2, cw3
                                )
                            if cutlass.const_expr(self.round_combined):
                                v0 = u32_as_f32(cw0 << Uint32(16))
                                v1 = u32_as_f32(cw0 & Uint32(0xFFFF0000))
                                v2 = u32_as_f32(cw1 << Uint32(16))
                                v3 = u32_as_f32(cw1 & Uint32(0xFFFF0000))
                                v4 = u32_as_f32(cw2 << Uint32(16))
                                v5 = u32_as_f32(cw2 & Uint32(0xFFFF0000))
                                v6 = u32_as_f32(cw3 << Uint32(16))
                                v7 = u32_as_f32(cw3 & Uint32(0xFFFF0000))

                        comb_reg[pass_idx, 0] = v0
                        comb_reg[pass_idx, 1] = v1
                        comb_reg[pass_idx, 2] = v2
                        comb_reg[pass_idx, 3] = v3
                        comb_reg[pass_idx, 4] = v4
                        comb_reg[pass_idx, 5] = v5
                        comb_reg[pass_idx, 6] = v6
                        comb_reg[pass_idx, 7] = v7

                        if cutlass.const_expr(self.use_fp64):
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v0, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v1, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v2, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v3, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v4, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v5, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v6, local_sq_f64)
                            local_sq_f64 = _f64_fma_f32_sq_ptx(v7, local_sq_f64)
                        else:
                            local_sq_f32 = (
                                local_sq_f32
                                + v0 * v0
                                + v1 * v1
                                + v2 * v2
                                + v3 * v3
                                + v4 * v4
                                + v5 * v5
                                + v6 * v6
                                + v7 * v7
                            )

                # 3. CTA reduction of sum_sq -> inverse RMS (disjoint broadcast slot)
                inv_rms_f32 = Float32(0.0)
                denom_f32 = Float32(0.0)
                inv_rms_f64 = Float64(0.0)
                if cutlass.const_expr(self.use_fp64):
                    w_sq = local_sq_f64
                    for s in cutlass.range_constexpr(5):
                        w_sq = _f64_add_ptx(
                            w_sq, _shfl_xor_f64_ptx(w_sq, Int32(1 << s))
                        )
                    if lane == Int32(0):
                        smem_partials[warp] = w_sq
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        tot_f64 = Float64(0.0)
                        for w_i in cutlass.range_constexpr(self.warps):
                            tot_f64 = _f64_add_ptx(tot_f64, smem_partials[w_i])
                        smem_partials[self.warps] = _inv_rms_f64_ptx(
                            tot_f64,
                            Float32(self.hidden_size),
                            eps,
                            eps_outside_sqrt=self.eps_outside_sqrt,
                        )
                    cute.arch.sync_threads()
                    inv_rms_f64 = smem_partials[self.warps]
                else:
                    w_sq = local_sq_f32
                    for s in cutlass.range_constexpr(5):
                        w_sq = w_sq + cute.arch.shuffle_sync_bfly(w_sq, offset=1 << s)
                    if lane == Int32(0):
                        smem_partials[warp] = w_sq
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        tot_f32 = Float32(0.0)
                        for w_i in cutlass.range_constexpr(self.warps):
                            tot_f32 = tot_f32 + smem_partials[w_i]
                        mean_sq = div_rn_f32(tot_f32, Float32(self.hidden_size))
                        if cutlass.const_expr(self.eps_outside_sqrt):
                            denom = _sqrt_rn_f32_ptx(mean_sq) + eps
                            # Guard subnormal denominators (< 2^-126) where 1.0/denom
                            # overflows FP32; no additional elementwise division runs on
                            # the normal-denominator fast path.
                            inv_v = (
                                div_rn_f32(Float32(1.0), denom)
                                if denom >= Float32(2.0**-126)
                                else Float32(0.0)
                            )
                            smem_partials[self.warps] = inv_v
                            smem_partials[self.warps + 1] = denom
                        else:
                            rms = _sqrt_rn_f32_ptx(mean_sq + eps)
                            inv_v = (
                                div_rn_f32(Float32(1.0), rms)
                                if rms > Float32(0.0)
                                else Float32(0.0)
                            )
                            smem_partials[self.warps] = inv_v
                    cute.arch.sync_threads()
                    inv_rms_f32 = smem_partials[self.warps]
                    if cutlass.const_expr(self.eps_outside_sqrt):
                        denom_f32 = smem_partials[self.warps + 1]

                # 4. Apply RMSNorm weight -> exact BF16 rounding -> block-32 MXFP8 store
                fp8_row_base = fp8_base + row * Int64(self.hidden_size)
                norm_row_out = norm_out_base + row * norm_out_row_stride_b
                if cutlass.const_expr(self.is_swizzled):
                    row32 = row & Int64(31)
                    row4 = (row >> Int64(5)) & Int64(3)
                    tile_m = row >> Int64(7)
                    scale_row_base = (
                        scale_base
                        + tile_m * Int64(self.k_tiles * 512)
                        + row32 * Int64(16)
                        + row4 * Int64(4)
                    )
                else:
                    scale_row_base = scale_base + row * Int64(self.hidden_size // 32)

                for pass_idx in cutlass.range_constexpr(self.num_passes):
                    pack = Int32(pass_idx * self.threads) + tid
                    in_bounds = pack < Int32(self.total_packs)
                    bf0 = Uint32(0)
                    bf1 = Uint32(0)
                    bf2 = Uint32(0)
                    bf3 = Uint32(0)
                    if in_bounds:
                        w = self._load_weight_8(w_base, pack * Int32(8), weight_offset)
                        y0 = Float32(0.0)
                        y1 = Float32(0.0)
                        y2 = Float32(0.0)
                        y3 = Float32(0.0)
                        y4 = Float32(0.0)
                        y5 = Float32(0.0)
                        y6 = Float32(0.0)
                        y7 = Float32(0.0)
                        if cutlass.const_expr(self.use_fp64):
                            y0 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 0], inv_rms_f64, w[0], weight_offset
                            )
                            y1 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 1], inv_rms_f64, w[1], weight_offset
                            )
                            y2 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 2], inv_rms_f64, w[2], weight_offset
                            )
                            y3 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 3], inv_rms_f64, w[3], weight_offset
                            )
                            y4 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 4], inv_rms_f64, w[4], weight_offset
                            )
                            y5 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 5], inv_rms_f64, w[5], weight_offset
                            )
                            y6 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 6], inv_rms_f64, w[6], weight_offset
                            )
                            y7 = _affine_f64_to_f32_rto_ptx(
                                comb_reg[pass_idx, 7], inv_rms_f64, w[7], weight_offset
                            )
                        elif cutlass.const_expr(self.eps_outside_sqrt):
                            if denom_f32 > Float32(0.0) and denom_f32 < Float32(
                                2.0**-126
                            ):
                                y0 = div_rn_f32(comb_reg[pass_idx, 0], denom_f32) * w[0]
                                y1 = div_rn_f32(comb_reg[pass_idx, 1], denom_f32) * w[1]
                                y2 = div_rn_f32(comb_reg[pass_idx, 2], denom_f32) * w[2]
                                y3 = div_rn_f32(comb_reg[pass_idx, 3], denom_f32) * w[3]
                                y4 = div_rn_f32(comb_reg[pass_idx, 4], denom_f32) * w[4]
                                y5 = div_rn_f32(comb_reg[pass_idx, 5], denom_f32) * w[5]
                                y6 = div_rn_f32(comb_reg[pass_idx, 6], denom_f32) * w[6]
                                y7 = div_rn_f32(comb_reg[pass_idx, 7], denom_f32) * w[7]
                            else:
                                y0 = (comb_reg[pass_idx, 0] * inv_rms_f32) * w[0]
                                y1 = (comb_reg[pass_idx, 1] * inv_rms_f32) * w[1]
                                y2 = (comb_reg[pass_idx, 2] * inv_rms_f32) * w[2]
                                y3 = (comb_reg[pass_idx, 3] * inv_rms_f32) * w[3]
                                y4 = (comb_reg[pass_idx, 4] * inv_rms_f32) * w[4]
                                y5 = (comb_reg[pass_idx, 5] * inv_rms_f32) * w[5]
                                y6 = (comb_reg[pass_idx, 6] * inv_rms_f32) * w[6]
                                y7 = (comb_reg[pass_idx, 7] * inv_rms_f32) * w[7]
                        else:
                            y0 = (comb_reg[pass_idx, 0] * inv_rms_f32) * w[0]
                            y1 = (comb_reg[pass_idx, 1] * inv_rms_f32) * w[1]
                            y2 = (comb_reg[pass_idx, 2] * inv_rms_f32) * w[2]
                            y3 = (comb_reg[pass_idx, 3] * inv_rms_f32) * w[3]
                            y4 = (comb_reg[pass_idx, 4] * inv_rms_f32) * w[4]
                            y5 = (comb_reg[pass_idx, 5] * inv_rms_f32) * w[5]
                            y6 = (comb_reg[pass_idx, 6] * inv_rms_f32) * w[6]
                            y7 = (comb_reg[pass_idx, 7] * inv_rms_f32) * w[7]
                        bf0 = pack_f32x2_to_bf16x2(y0, y1)
                        bf1 = pack_f32x2_to_bf16x2(y2, y3)
                        bf2 = pack_f32x2_to_bf16x2(y4, y5)
                        bf3 = pack_f32x2_to_bf16x2(y6, y7)
                        if cutlass.const_expr(self.emit_norm_bf16):
                            st_global_v4_u32(
                                norm_row_out + Int64(pack) * Int64(16),
                                bf0,
                                bf1,
                                bf2,
                                bf3,
                            )

                    self._quantize_and_store_pack(
                        bf0,
                        bf1,
                        bf2,
                        bf3,
                        pack,
                        in_bounds,
                        lane,
                        fp8_row_base,
                        scale_row_base,
                    )
            else:
                # Pad rows M .. align_up(M, 128) - 1: write deterministic 0x7F UE8M0 identity scales
                if cutlass.const_expr(self.is_swizzled):
                    row32 = row & Int64(31)
                    row4 = (row >> Int64(5)) & Int64(3)
                    tile_m = row >> Int64(7)
                    scale_row_base = (
                        scale_base
                        + tile_m * Int64(self.k_tiles * 512)
                        + row32 * Int64(16)
                        + row4 * Int64(4)
                    )
                    for pass_idx in cutlass.range_constexpr(self.num_passes):
                        pack = Int32(pass_idx * self.threads) + tid
                        if pack < Int32(self.total_packs) and (
                            lane & Int32(15)
                        ) == Int32(0):
                            st_global_u32(
                                scale_row_base + Int64(pack >> Int32(4)) * Int64(512),
                                Uint32(0x7F7F7F7F),
                            )

            row += Int64(gdim)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Frozen Compiled Bundle, Program Cache, and Aliasing Checks
# =============================================================================


@dataclass(frozen=True)
class _FusedMhcCombineNormMxfp8Bundle:
    _kernels: tuple[object, ...]
    max_tokens: int
    hidden_size: int
    has_pre_mix: bool
    pre_mix_dtype: str
    weight_dtype: str
    norm_precision: str
    scale_layout: str
    round_combined: bool
    eps_outside_sqrt: bool
    emit_norm_bf16: bool
    emit_combined_bf16: bool
    min_amax: float
    use_pdl: bool
    device_ordinal: int

    def __post_init__(self) -> None:
        attach_programs(self, *self._kernels)

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels


def _record_and_retain(bundle: _FusedMhcCombineNormMxfp8Bundle) -> None:
    retain_program_carriers(bundle)
    for key in program_keys(bundle):
        record_program(key, owner=bundle)


def _is_unresolved_deferred_kernel(obj: object) -> bool:
    return (
        isinstance(obj, DeferredCuTeKernel) and getattr(obj, "_resolved", None) is None
    )


def _tensor_span_bytes(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        p = int(t.data_ptr())
        return (p, p)
    eb = int(t.element_size())
    start = int(t.data_ptr())
    span = eb + sum(
        max(int(sz) - 1, 0) * int(st) * eb for sz, st in zip(t.shape, t.stride())
    )
    return (start, start + span)


def _is_internally_nonoverlapping(t: torch.Tensor) -> bool:
    """Conservative sorted-stride injectivity certificate for writable destinations."""
    if t.numel() <= 1:
        return True
    eb = int(t.element_size())
    dims: list[tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        sz_i = int(sz)
        st_i = int(st)
        if sz_i > 1:
            if st_i <= 0:
                return False
            dims.append((st_i * eb, sz_i))
    dims.sort(key=lambda pair: pair[0])
    span = eb
    for stride_b, size in dims:
        if stride_b < span:
            return False
        span = (size - 1) * stride_b + span
    return True


def _views_disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return True
    a0, a1 = _tensor_span_bytes(a)
    b0, b1 = _tensor_span_bytes(b)
    return a1 <= b0 or b1 <= a0


def _check_view_bits(name: str, t: torch.Tensor) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.is_conj() or t.is_neg():
        raise ValueError(f"{name} must not have conjugate or negative view bits set")
    if t.requires_grad:
        raise ValueError(f"{name} requires_grad=True is unsupported (inference-only)")


def _ptr_gmem(t: torch.Tensor, ctype, *, align: int):
    return make_ptr(
        ctype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
    )


def clear_fused_mhc_combine_norm_mxfp8_cache() -> None:
    """Clear the process-local compiled kernel and bundle caches."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
        _EXEC_CACHE.clear()


# =============================================================================
# Public Compilation & Launch APIs
# =============================================================================


def compile_fused_mhc_combine_norm_mxfp8(
    *,
    max_tokens: int,
    hidden_size: int,
    has_pre_mix: bool = True,
    pre_mix_dtype: str = "float32",
    weight_dtype: str = "bfloat16",
    norm_precision: str = "fp32",
    scale_layout: str = "swizzled_128x4",
    round_combined: bool = False,
    eps_outside_sqrt: bool = False,
    emit_norm_bf16: bool = False,
    emit_combined_bf16: bool = False,
    min_amax: float = 0.0,
    use_pdl: bool = True,
    device_ordinal: int | None = None,
) -> _FusedMhcCombineNormMxfp8Bundle:
    """Compile and cache an immutable ``FusedMhcCombineNormMxfp8Kernel`` specialization."""
    has_pre_mix = _validate_bool_param("has_pre_mix", has_pre_mix)
    round_combined = _validate_bool_param("round_combined", round_combined)
    eps_outside_sqrt = _validate_bool_param("eps_outside_sqrt", eps_outside_sqrt)
    emit_norm_bf16 = _validate_bool_param("emit_norm_bf16", emit_norm_bf16)
    emit_combined_bf16 = _validate_bool_param("emit_combined_bf16", emit_combined_bf16)
    use_pdl = _validate_bool_param("use_pdl", use_pdl)

    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_mhc_combine_norm_mxfp8 requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)
        if torch.cuda.is_available() and device_ordinal >= torch.cuda.device_count():
            raise ValueError(
                f"device_ordinal {device_ordinal} out of range for "
                f"{torch.cuda.device_count()} CUDA device(s)"
            )

    # Validate raw user parameters before canonicalizing disabled fields.
    _validate_params(
        hidden_size=hidden_size,
        norm_precision=norm_precision,
        scale_layout=scale_layout,
        weight_dtype=weight_dtype,
        pre_mix_dtype=pre_mix_dtype,
        min_amax=min_amax,
    )
    eff_pmdt = pre_mix_dtype if has_pre_mix else "float32"

    kernel = FusedMhcCombineNormMxfp8Kernel(
        max_tokens=max_tokens,
        hidden_size=hidden_size,
        has_pre_mix=has_pre_mix,
        pre_mix_dtype=eff_pmdt,
        weight_dtype=weight_dtype,
        norm_precision=norm_precision,
        scale_layout=scale_layout,
        round_combined=round_combined,
        eps_outside_sqrt=eps_outside_sqrt,
        emit_norm_bf16=emit_norm_bf16,
        emit_combined_bf16=emit_combined_bf16,
        min_amax=min_amax,
        use_pdl=use_pdl,
    )

    exec_key = (
        kernel.hidden_size,
        kernel.has_pre_mix,
        kernel.pre_mix_dtype,
        kernel.weight_dtype,
        kernel.norm_precision,
        kernel.scale_layout,
        kernel.round_combined,
        kernel.eps_outside_sqrt,
        kernel.emit_norm_bf16,
        kernel.emit_combined_bf16,
        kernel.min_amax,
        kernel.use_pdl,
        device_ordinal,
    )
    bundle_key = (kernel.max_tokens,) + exec_key

    with _CACHE_LOCK:
        cached = _KERNEL_CACHE.get(bundle_key)
        if cached is not None:
            _record_and_retain(cached)
            return cached

        c_kernel = _EXEC_CACHE.get(exec_key)
        if c_kernel is None:
            raise_if_kernel_resolution_frozen(
                "FusedMhcCombineNormMxfp8Kernel compilation", target=kernel
            )
            if torch.cuda.is_available():
                with torch.cuda.device(device_ordinal):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError(
                            "compile_fused_mhc_combine_norm_mxfp8 cannot cold-compile "
                            "during CUDA graph capture; pre-compile before capture"
                        )
            _check_blackwell_capability(device_ordinal)

            gmem = cute.AddressSpace.gmem
            p_bf16_16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
            p_f32_16 = make_ptr(Float32, 16, gmem, assumed_align=16)
            p_f32_4 = make_ptr(Float32, 16, gmem, assumed_align=4)
            p_bf16_2 = make_ptr(BFloat16, 16, gmem, assumed_align=2)
            p_fp8_8 = make_ptr(Uint8, 16, gmem, assumed_align=8)
            p_sf_4 = make_ptr(Uint8, 16, gmem, assumed_align=4)

            p_pre = (
                p_f32_4
                if (kernel.has_pre_mix and kernel.pre_mix_is_f32)
                else (p_bf16_2 if kernel.has_pre_mix else p_f32_4)
            )
            p_w = p_f32_16 if kernel.weight_is_f32 else p_bf16_16

            spec_key = exec_key[:-1]
            compile_spec = KernelCompileSpec.from_key(
                "norm.mhc.fused_combine_norm_mxfp8",
                1,
                spec_key,
                labels=(
                    "hidden_size",
                    "has_pre_mix",
                    "pre_mix_dtype",
                    "weight_dtype",
                    "norm_precision",
                    "scale_layout",
                    "round_combined",
                    "eps_outside_sqrt",
                    "emit_norm_bf16",
                    "emit_combined_bf16",
                    "min_amax",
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
                    p_bf16_16,
                    p_pre,
                    p_w,
                    p_fp8_8,
                    p_sf_4,
                    p_bf16_16,
                    p_bf16_16,
                    Int64(kernel.hidden_size * 4 * 2),
                    Int64(kernel.hidden_size * 2),
                    Int64(16 if kernel.pre_mix_is_f32 else 8),
                    Int64(kernel.hidden_size * 2),
                    Int64(kernel.hidden_size * 2),
                    Float32(1e-6),
                    Float32(0.0),
                    Int64(kernel.max_tokens),
                    Int64(
                        align_up(kernel.max_tokens, 128)
                        if kernel.is_swizzled
                        else kernel.max_tokens
                    ),
                    Int32(1),
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0),
                    compile_spec=compile_spec,
                )
            _EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedMhcCombineNormMxfp8Bundle(
            _kernels=(c_kernel,),
            max_tokens=kernel.max_tokens,
            hidden_size=kernel.hidden_size,
            has_pre_mix=kernel.has_pre_mix,
            pre_mix_dtype=kernel.pre_mix_dtype,
            weight_dtype=kernel.weight_dtype,
            norm_precision=kernel.norm_precision,
            scale_layout=kernel.scale_layout,
            round_combined=kernel.round_combined,
            eps_outside_sqrt=kernel.eps_outside_sqrt,
            emit_norm_bf16=kernel.emit_norm_bf16,
            emit_combined_bf16=kernel.emit_combined_bf16,
            min_amax=kernel.min_amax,
            use_pdl=kernel.use_pdl,
            device_ordinal=device_ordinal,
        )
        _KERNEL_CACHE[bundle_key] = bundle
        _record_and_retain(bundle)
        return bundle


def launch_fused_mhc_combine_norm_mxfp8(
    state: torch.Tensor,
    norm_weight: torch.Tensor,
    fp8_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    pre_mix: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
    combined_out: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    norm_precision: str = "fp32",
    scale_layout: str = "swizzled_128x4",
    round_combined: bool = False,
    eps_outside_sqrt: bool = False,
    min_amax: float = 0.0,
    use_pdl: bool = True,
    max_tokens: int | None = None,
    compiled: _FusedMhcCombineNormMxfp8Bundle | None = None,
) -> None:
    """Launch ``FusedMhcCombineNormMxfp8Kernel`` (inference-only) with strict validation."""
    round_combined = _validate_bool_param("round_combined", round_combined)
    eps_outside_sqrt = _validate_bool_param("eps_outside_sqrt", eps_outside_sqrt)
    use_pdl = _validate_bool_param("use_pdl", use_pdl)

    if max_tokens is not None:
        if not _is_valid_int(max_tokens):
            raise TypeError(
                f"max_tokens must be an int or None, got {type(max_tokens).__name__}"
            )
        if max_tokens < 1 or max_tokens > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS:
            raise ValueError(
                f"max_tokens must be in [1, {FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS}], "
                f"got {max_tokens!r}"
            )
    if compiled is not None and not isinstance(
        compiled, _FusedMhcCombineNormMxfp8Bundle
    ):
        raise TypeError(
            f"compiled must be a _FusedMhcCombineNormMxfp8Bundle or None, "
            f"got {type(compiled).__name__}"
        )

    for name, t in (
        ("state", state),
        ("norm_weight", norm_weight),
        ("fp8_out", fp8_out),
        ("scale_out", scale_out),
    ):
        _check_view_bits(name, t)
    for name, opt in (
        ("pre_mix", pre_mix),
        ("norm_out", norm_out),
        ("combined_out", combined_out),
    ):
        if opt is not None:
            _check_view_bits(name, opt)

    if state.ndim != 3 or int(state.shape[1]) != FUSED_MHC_COMBINE_NORM_MXFP8_STREAMS:
        raise ValueError(f"state must have shape [M, 4, D], got {tuple(state.shape)}")
    if state.dtype != torch.bfloat16:
        raise ValueError(f"state must be bfloat16, got {state.dtype}")
    num_tokens = int(state.shape[0])
    hidden_size = int(state.shape[2])
    if num_tokens > FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS:
        raise ValueError(
            f"num_tokens={num_tokens} exceeds max {FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS}"
        )

    if norm_weight.dtype == torch.bfloat16:
        wdt = "bfloat16"
    elif norm_weight.dtype == torch.float32:
        wdt = "float32"
    else:
        raise ValueError(
            f"norm_weight must be bfloat16 or float32, got {norm_weight.dtype}"
        )

    has_pre_mix = pre_mix is not None
    if pre_mix is not None:
        if pre_mix.dtype == torch.float32:
            pmdt = "float32"
        elif pre_mix.dtype == torch.bfloat16:
            pmdt = "bfloat16"
        else:
            raise ValueError(
                f"pre_mix must be float32 or bfloat16, got {pre_mix.dtype}"
            )
    else:
        pmdt = "float32"

    hd, np_s, sl_s, wdt, pmdt, min_amax_f = _validate_params(
        hidden_size=hidden_size,
        norm_precision=norm_precision,
        scale_layout=scale_layout,
        weight_dtype=wdt,
        pre_mix_dtype=pmdt,
        min_amax=min_amax,
    )
    eps_f = _validate_float_param("eps", eps, require_nonnegative=True)
    woff_f = _validate_float_param("weight_offset", weight_offset)

    device = state.device
    for name, t in (
        ("norm_weight", norm_weight),
        ("fp8_out", fp8_out),
        ("scale_out", scale_out),
        ("pre_mix", pre_mix),
        ("norm_out", norm_out),
        ("combined_out", combined_out),
    ):
        if t is not None and t.device != device:
            raise ValueError(
                f"All tensors must be on device {device}, got {name} on {t.device}"
            )

    # Validate state strides & 16-byte alignment (ld_global_v4_u32)
    if state.stride(2) != 1 or any(st < 0 for st in state.stride()):
        raise ValueError(
            f"state must have unit inner stride and non-negative strides, got {state.stride()}"
        )
    state_rs_b = int(state.stride(0)) * 2
    state_ss_b = int(state.stride(1)) * 2
    if state.numel() > 0:
        if (state.data_ptr() % 16) != 0:
            raise ValueError("state data_ptr must be 16-byte aligned")
        if num_tokens > 1 and (state_rs_b % 16) != 0:
            raise ValueError(
                f"state row byte stride ({state_rs_b}) must be 16-byte aligned"
            )
        if (state_ss_b % 16) != 0:
            raise ValueError(
                f"state stream byte stride ({state_ss_b}) must be 16-byte aligned"
            )

    # Validate norm_weight
    if (
        norm_weight.ndim != 1
        or int(norm_weight.shape[0]) != hd
        or not norm_weight.is_contiguous()
    ):
        raise ValueError(
            f"norm_weight must be contiguous of shape ({hd},), got {tuple(norm_weight.shape)}"
        )
    if (norm_weight.data_ptr() % 16) != 0:
        raise ValueError("norm_weight data_ptr must be 16-byte aligned")

    # Validate pre_mix
    pre_mix_rs_b = 0
    if pre_mix is not None:
        if pre_mix.ndim != 2 or tuple(pre_mix.shape) != (num_tokens, 4):
            raise ValueError(
                f"pre_mix must have shape ({num_tokens}, 4), got {tuple(pre_mix.shape)}"
            )
        if pre_mix.stride(1) != 1 or any(st < 0 for st in pre_mix.stride()):
            raise ValueError(
                f"pre_mix must have unit inner stride and non-negative strides, got {pre_mix.stride()}"
            )
        pm_eb = int(pre_mix.element_size())
        pre_mix_rs_b = int(pre_mix.stride(0)) * pm_eb
        if pre_mix.numel() > 0:
            if (pre_mix.data_ptr() % pm_eb) != 0:
                raise ValueError(f"pre_mix data_ptr must be {pm_eb}-byte aligned")
            if num_tokens > 1 and (pre_mix_rs_b % pm_eb) != 0:
                raise ValueError(
                    f"pre_mix row byte stride ({pre_mix_rs_b}) must be {pm_eb}-byte aligned"
                )

    # Validate fp8_out
    if (
        fp8_out.ndim != 2
        or tuple(fp8_out.shape) != (num_tokens, hd)
        or fp8_out.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or not fp8_out.is_contiguous()
    ):
        raise ValueError(
            f"fp8_out must be contiguous float8_e4m3fn/uint8 of shape ({num_tokens}, {hd}), "
            f"got shape={tuple(fp8_out.shape)} dtype={fp8_out.dtype}"
        )
    if fp8_out.numel() > 0 and (fp8_out.data_ptr() % 8) != 0:
        raise ValueError("fp8_out data_ptr must be 8-byte aligned")

    # Validate scale_out
    expected_sf_bytes = mxfp8_scale_nbytes(num_tokens, hd, sl_s)
    if scale_out.dtype != torch.uint8 or not scale_out.is_contiguous():
        raise ValueError(
            f"scale_out must be contiguous uint8, got dtype={scale_out.dtype}"
        )
    if sl_s == "linear":
        if tuple(scale_out.shape) != (num_tokens, hd // 32):
            raise ValueError(
                f"linear scale_out must have shape ({num_tokens}, {hd // 32}), "
                f"got {tuple(scale_out.shape)}"
            )
    else:
        if int(scale_out.numel()) != expected_sf_bytes:
            raise ValueError(
                f"swizzled_128x4 scale_out must have {expected_sf_bytes} bytes, "
                f"got {scale_out.numel()}"
            )
    if scale_out.numel() > 0 and (scale_out.data_ptr() % 4) != 0:
        raise ValueError("scale_out data_ptr must be 4-byte aligned")

    # Validate optional BF16 outputs
    def _validate_opt_bf16(name: str, t: torch.Tensor | None) -> int:
        if t is None:
            return 0
        if (
            t.ndim != 2
            or tuple(t.shape) != (num_tokens, hd)
            or t.dtype != torch.bfloat16
        ):
            raise ValueError(
                f"{name} must be bfloat16 of shape ({num_tokens}, {hd}), "
                f"got shape={tuple(t.shape)} dtype={t.dtype}"
            )
        if t.stride(1) != 1 or any(st < 0 for st in t.stride()):
            raise ValueError(
                f"{name} must have unit inner stride and non-negative strides, got {t.stride()}"
            )
        rs_b = int(t.stride(0)) * 2
        if t.numel() > 0:
            if (t.data_ptr() % 16) != 0:
                raise ValueError(f"{name} data_ptr must be 16-byte aligned")
            if num_tokens > 1 and (rs_b % 16) != 0:
                raise ValueError(
                    f"{name} row byte stride ({rs_b}) must be 16-byte aligned"
                )
        return rs_b

    norm_out_rs_b = _validate_opt_bf16("norm_out", norm_out)
    comb_out_rs_b = _validate_opt_bf16("combined_out", combined_out)

    # Enforce internal non-overlap on ALL writable destinations + disjointness across inputs/outputs
    inputs: list[tuple[str, torch.Tensor]] = [
        ("state", state),
        ("norm_weight", norm_weight),
    ]
    if pre_mix is not None:
        inputs.append(("pre_mix", pre_mix))

    outputs: list[tuple[str, torch.Tensor]] = [
        ("fp8_out", fp8_out),
        ("scale_out", scale_out),
    ]
    if norm_out is not None:
        outputs.append(("norm_out", norm_out))
    if combined_out is not None:
        outputs.append(("combined_out", combined_out))

    for out_name, out_t in outputs:
        if not _is_internally_nonoverlapping(out_t):
            raise ValueError(
                f"Output buffer {out_name} must be internally non-overlapping "
                f"(shape={tuple(out_t.shape)}, stride={tuple(out_t.stride())})"
            )

    for idx_a, (out_name, out_t) in enumerate(outputs):
        for in_name, in_t in inputs:
            if not _views_disjoint(out_t, in_t):
                raise ValueError(
                    f"Output buffer {out_name} must not alias input buffer {in_name}"
                )
        for out_b_name, out_b_t in outputs[idx_a + 1 :]:
            if not _views_disjoint(out_t, out_b_t):
                raise ValueError(
                    f"Output buffers {out_name} and {out_b_name} must not alias"
                )

    emit_norm_bf16 = norm_out is not None
    emit_combined_bf16 = combined_out is not None

    if max_tokens is not None and max_tokens < num_tokens:
        raise ValueError(
            f"max_tokens={max_tokens} must be >= runtime num_tokens={num_tokens}"
        )

    if compiled is not None:
        if max_tokens is not None and max_tokens != compiled.max_tokens:
            raise ValueError(
                f"max_tokens={max_tokens} does not match compiled.max_tokens={compiled.max_tokens}"
            )
        if num_tokens > compiled.max_tokens:
            raise ValueError(
                f"runtime num_tokens={num_tokens} exceeds compiled max_tokens={compiled.max_tokens}"
            )
        if (
            compiled.hidden_size != hd
            or compiled.has_pre_mix != has_pre_mix
            or compiled.pre_mix_dtype != pmdt
            or compiled.weight_dtype != wdt
            or compiled.norm_precision != np_s
            or compiled.scale_layout != sl_s
            or compiled.round_combined != round_combined
            or compiled.eps_outside_sqrt != eps_outside_sqrt
            or compiled.emit_norm_bf16 != emit_norm_bf16
            or compiled.emit_combined_bf16 != emit_combined_bf16
            or compiled.min_amax != min_amax_f
            or compiled.use_pdl != use_pdl
        ):
            raise ValueError(
                "compiled bundle specialization does not match launch arguments"
            )
        if device.type == "cuda" and (
            device.index is not None and compiled.device_ordinal != int(device.index)
        ):
            raise ValueError(
                f"compiled bundle device_ordinal={compiled.device_ordinal} != {device.index}"
            )

    if device.type != "cuda":
        raise ValueError(
            f"launch_fused_mhc_combine_norm_mxfp8 requires CUDA tensors, got {device}"
        )

    if num_tokens == 0:
        return

    dev_ord = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    _check_blackwell_capability(dev_ord)

    if compiled is None:
        plan_t = num_tokens if max_tokens is None else int(max_tokens)
        compiled = compile_fused_mhc_combine_norm_mxfp8(
            max_tokens=plan_t,
            hidden_size=hd,
            has_pre_mix=has_pre_mix,
            pre_mix_dtype=pmdt,
            weight_dtype=wdt,
            norm_precision=np_s,
            scale_layout=sl_s,
            round_combined=round_combined,
            eps_outside_sqrt=eps_outside_sqrt,
            emit_norm_bf16=emit_norm_bf16,
            emit_combined_bf16=emit_combined_bf16,
            min_amax=min_amax_f,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )
    else:
        if compiled.device_ordinal != dev_ord:
            raise ValueError(
                f"compiled bundle device_ordinal={compiled.device_ordinal} != {dev_ord}"
            )
        _record_and_retain(compiled)

    c_kernel = compiled._kernels[0]
    if _is_unresolved_deferred_kernel(c_kernel):
        with torch.cuda.device(dev_ord):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "launch_fused_mhc_combine_norm_mxfp8 cannot lazily resolve a "
                    "DeferredCuTeKernel during CUDA graph capture; materialize first"
                )

    runtime_rows = align_up(num_tokens, 128) if sl_s == "swizzled_128x4" else num_tokens
    runtime_grid_ctas = _compute_runtime_grid_ctas(num_tokens, sl_s)

    pm_ctype = Float32 if pmdt == "float32" else BFloat16
    pm_align = 4 if pmdt == "float32" else 2
    w_ctype = Float32 if wdt == "float32" else BFloat16

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(state, BFloat16, align=16),
                _ptr_gmem(
                    pre_mix if pre_mix is not None else state,
                    pm_ctype,
                    align=pm_align,
                ),
                _ptr_gmem(norm_weight, w_ctype, align=16),
                _ptr_gmem(fp8_out, Uint8, align=8),
                _ptr_gmem(scale_out, Uint8, align=4),
                _ptr_gmem(
                    norm_out if norm_out is not None else state, BFloat16, align=16
                ),
                _ptr_gmem(
                    combined_out if combined_out is not None else state,
                    BFloat16,
                    align=16,
                ),
                Int64(state_rs_b),
                Int64(state_ss_b),
                Int64(pre_mix_rs_b),
                Int64(norm_out_rs_b),
                Int64(comb_out_rs_b),
                Float32(eps_f),
                Float32(woff_f),
                Int64(num_tokens),
                Int64(runtime_rows),
                Int32(runtime_grid_ctas),
                current_cuda_stream(),
            ),
        )


__all__ = [
    "FUSED_MHC_COMBINE_NORM_MXFP8_HIDDEN_MULTIPLE",
    "FUSED_MHC_COMBINE_NORM_MXFP8_MAX_GRID_CTAS",
    "FUSED_MHC_COMBINE_NORM_MXFP8_MAX_HIDDEN",
    "FUSED_MHC_COMBINE_NORM_MXFP8_MAX_TOKENS",
    "FUSED_MHC_COMBINE_NORM_MXFP8_MIN_AMAX_VALUES",
    "FUSED_MHC_COMBINE_NORM_MXFP8_MIN_HIDDEN",
    "FUSED_MHC_COMBINE_NORM_MXFP8_NORM_PRECISIONS",
    "FUSED_MHC_COMBINE_NORM_MXFP8_PRE_MIX_DTYPES",
    "FUSED_MHC_COMBINE_NORM_MXFP8_SCALE_LAYOUTS",
    "FUSED_MHC_COMBINE_NORM_MXFP8_STREAMS",
    "FUSED_MHC_COMBINE_NORM_MXFP8_WEIGHT_DTYPES",
    "FusedMhcCombineNormMxfp8Kernel",
    "clear_fused_mhc_combine_norm_mxfp8_cache",
    "compile_fused_mhc_combine_norm_mxfp8",
    "fused_mhc_combine_norm_mxfp8_supported",
    "is_supported",
    "launch_fused_mhc_combine_norm_mxfp8",
    "mxfp8_scale_nbytes",
]
