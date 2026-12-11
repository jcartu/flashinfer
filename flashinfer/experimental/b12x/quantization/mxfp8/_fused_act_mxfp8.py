"""Single-launch SM120 CuTe-DSL Fused Activation + Block-32 MXFP8 Quantization kernel.

Fuses the FFN activation boundary into one GPU launch with a single HBM read
per row and 0 bytes static shared memory, eliminating the full-width BF16
intermediate write+read between FC1 and FC2 on dense and MoE MXFP8 FFN layers:

1. Activation in FP32 with exact non-saturating BF16 intermediate rounding
   parity (preserving ``+/-Inf`` and ``NaN``):
   - ``silu_and_mul``: ``silu(gate) * up`` on ``[M, 2*I]`` (``w13`` or ``w31``)
   - ``gelu_and_mul``: ``gelu_tanh(gate) * up`` on ``[M, 2*I]`` (``w13`` or ``w31``)
   - ``swigluoai``: clamped SwiGLU ``g_c * sigmoid(alpha * g_c) * (u_c + beta)``
     with ``g_c = min(gate, limit)`` and ``u_c = clamp(up, -limit, limit)`` on
     ``[M, 2*I]`` (``w13`` or ``w31``)
   - ``relu2``: ungated ``max(x, 0)^2`` on ``[M, I]``
2. Optional BF16 post-activation output (``act_out``).
3. Inline block-32 MXFP8 E4M3/UE8M0 quantization in registers (0 B SMEM, 0 CTA
   barriers) matching ``b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute``
   bit-for-bit via the shared ``pow2_ceil_ue8m0``, ``ue8m0_to_output_scale``,
   and ``cvt_f32x4_to_e4m3x4`` intrinsics (with optional ``min_amax`` floor).
   Writes 64-bit packed E4M3 payloads to ``q_out`` and 32-bit packed 4-byte
   UE8M0 scales into either canonical SM120 ``swizzled_128x4`` MMA layout (with
   deterministic ``0x7F`` UE8M0 1.0 padding on padded K-chunks when
   ``I % 128 == 64`` and on padded rows ``[m, align_up(m, 128))``) or compact
   ``linear`` layout, plus optional simultaneous compact ``scale_rows_out``.
4. SM120 Programmatic Dependent Launch (PDL) wait at entry before any global
   access (``cute.arch.griddepcontrol_wait()``) and dependent launch trigger
   after ``sync_threads()`` at exit (``cute.arch.griddepcontrol_launch_dependents()``).

Memory hierarchy (256 threads / 8 warps per CTA, 1 thread = 8 elements,
4 threads = 32 elements = 1 MXFP8 block, 16 threads = 128 elements = 1 k_tile):
- 0 bytes static SMEM across the full supported range ``64 <= I <= 32768``
  (``I % 64 == 0``), convergent NVVM ``shuffle_sync_bfly`` warp-local block-32
  amax reduction and 4-byte scale packing, 128-bit coalesced BF16 loads,
  64-bit coalesced E4M3 stores, and 32-bit coalesced UE8M0 scale stores.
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
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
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
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import (
    align_up,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    fmin_f32,
)
from b12x._lib.intrinsics.memory import (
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

FUSED_ACT_MXFP8_ACTIVATIONS = (
    "silu_and_mul",
    "gelu_and_mul",
    "swigluoai",
    "relu2",
)
FUSED_ACT_MXFP8_GATED_ACTIVATIONS = frozenset(
    {"silu_and_mul", "gelu_and_mul", "swigluoai"}
)
FUSED_ACT_MXFP8_W13_LAYOUTS = ("w13", "w31")
FUSED_ACT_MXFP8_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
FUSED_ACT_MXFP8_MIN_I = 64
FUSED_ACT_MXFP8_MAX_I = 32768
FUSED_ACT_MXFP8_THREADS = 256
FUSED_ACT_MXFP8_WARPS = 8
FUSED_ACT_MXFP8_MAX_GRID_CTAS = 4096
FUSED_ACT_MXFP8_MAX_M = (1 << 31) - 1 - 128 - FUSED_ACT_MXFP8_MAX_GRID_CTAS

_UE8M0_ONE = 0x7F
_UE8M0_ONE_X4 = 0x7F7F7F7F
_GEGLU_SQRT_2_OVER_PI = 0.7978845608028654
_GEGLU_CUBIC_COEFF = 0.044715
_SWIGLUOAI_DEFAULT_LIMIT = 7.0
_SWIGLUOAI_DEFAULT_ALPHA = 1.702
_SWIGLUOAI_DEFAULT_BETA = 1.0

_CACHE_LOCK = threading.RLock()
_EXEC_CACHE: dict[tuple[Any, ...], object] = {}
_KERNEL_CACHE: dict[tuple[Any, ...], "_FusedActMxfp8Bundle"] = {}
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


# ---------------------------------------------------------------------------
# Host Validation Helpers
# ---------------------------------------------------------------------------


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_float_param(
    name: str, val: object, *, require_nonnegative: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Fused Act MXFP8 {name} must be a real number, got {type(val).__name__}"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"Fused Act MXFP8 {name} overflows float, got {val!r}"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(f"Fused Act MXFP8 {name} must be finite, got {val!r}")
    if require_nonnegative and fval < 0.0:
        raise ValueError(f"Fused Act MXFP8 {name} must be >= 0, got {val!r}")
    try:
        narrowed = struct.unpack("f", struct.pack("f", fval))[0]
    except OverflowError as exc:
        raise ValueError(
            f"Fused Act MXFP8 {name} overflows float32, got {val!r}"
        ) from exc
    if not math.isfinite(narrowed):
        raise ValueError(
            f"Fused Act MXFP8 {name} is non-finite in float32, got {val!r}"
        )
    return float(narrowed)


_CAPABILITY_OK_DEVICES: set[int] = set()


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True iff the target CUDA device is Blackwell SM12x with Cutlass DSL >= 4.6."""
    if isinstance(device, bool):
        raise ValueError(
            f"device must be torch.device, str, int, or None, got {device!r}"
        )
    dev = torch.device("cuda", device) if type(device) is int else device
    return bool(default_is_supported(device=dev))


def _check_blackwell_capability(device_ordinal: int) -> None:
    if device_ordinal in _CAPABILITY_OK_DEVICES:
        return
    if torch.cuda.is_available():
        if not is_b12x(torch.device("cuda", device_ordinal)):
            major, minor = torch.cuda.get_device_capability(device_ordinal)
            raise RuntimeError(
                f"FusedActMxfp8Kernel requires Blackwell SM12x (b12x), "
                f"got sm_{major}{minor} on cuda:{device_ordinal}"
            )
        with _CACHE_LOCK:
            _CAPABILITY_OK_DEVICES.add(device_ordinal)


def _validate_fused_act_params(
    *,
    intermediate_size: int,
    activation: str,
    w13_layout: str,
    scale_layout: str,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> tuple[str, str, float, float, float]:
    if not isinstance(activation, str) or activation not in FUSED_ACT_MXFP8_ACTIVATIONS:
        raise ValueError(
            f"Fused Act MXFP8 activation must be one of "
            f"{FUSED_ACT_MXFP8_ACTIVATIONS}, got {activation!r}"
        )
    if not isinstance(w13_layout, str) or w13_layout not in FUSED_ACT_MXFP8_W13_LAYOUTS:
        raise ValueError(
            f"Fused Act MXFP8 w13_layout must be one of "
            f"{FUSED_ACT_MXFP8_W13_LAYOUTS}, got {w13_layout!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_ACT_MXFP8_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"Fused Act MXFP8 scale_layout must be one of "
            f"{FUSED_ACT_MXFP8_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    if (
        not _is_valid_int(intermediate_size)
        or intermediate_size < FUSED_ACT_MXFP8_MIN_I
        or intermediate_size > FUSED_ACT_MXFP8_MAX_I
        or intermediate_size % 64 != 0
    ):
        raise ValueError(
            f"Fused Act MXFP8 requires {FUSED_ACT_MXFP8_MIN_I} <= intermediate_size <= "
            f"{FUSED_ACT_MXFP8_MAX_I} and intermediate_size % 64 == 0, got {intermediate_size!r}"
        )

    if activation == "swigluoai":
        lim = _validate_float_param(
            "swiglu_limit",
            _SWIGLUOAI_DEFAULT_LIMIT if swiglu_limit is None else swiglu_limit,
        )
        if lim <= 0.0:
            raise ValueError(
                f"Fused Act MXFP8 swiglu_limit must be > 0 in float32, got {swiglu_limit!r}"
            )
        alpha = _validate_float_param(
            "swiglu_alpha",
            _SWIGLUOAI_DEFAULT_ALPHA if swiglu_alpha is None else swiglu_alpha,
        )
        beta = _validate_float_param(
            "swiglu_beta",
            _SWIGLUOAI_DEFAULT_BETA if swiglu_beta is None else swiglu_beta,
        )
    else:
        if swiglu_limit is not None:
            raise ValueError(
                f"Fused Act MXFP8 swiglu_limit is only valid for swigluoai, got {activation!r}"
            )
        if swiglu_alpha is not None:
            raise ValueError(
                f"Fused Act MXFP8 swiglu_alpha is only valid for swigluoai, got {activation!r}"
            )
        if swiglu_beta is not None:
            raise ValueError(
                f"Fused Act MXFP8 swiglu_beta is only valid for swigluoai, got {activation!r}"
            )
        lim, alpha, beta = _SWIGLUOAI_DEFAULT_LIMIT, 1.0, 0.0

    eff_layout = (
        w13_layout if activation in FUSED_ACT_MXFP8_GATED_ACTIVATIONS else "w13"
    )
    return activation, eff_layout, lim, alpha, beta


def fused_act_mxfp8_input_width(activation: str, intermediate_size: int) -> int:
    """Return expected last-dimension width of BF16 input ``x``."""
    if not isinstance(activation, str) or activation not in FUSED_ACT_MXFP8_ACTIVATIONS:
        raise ValueError(
            f"Fused Act MXFP8 activation must be one of "
            f"{FUSED_ACT_MXFP8_ACTIVATIONS}, got {activation!r}"
        )
    if not _is_valid_int(intermediate_size) or intermediate_size < 1:
        raise ValueError(
            f"intermediate_size must be a positive int, got {intermediate_size!r}"
        )
    return (
        2 * int(intermediate_size)
        if activation in FUSED_ACT_MXFP8_GATED_ACTIVATIONS
        else int(intermediate_size)
    )


def fused_act_mxfp8_supported(
    *,
    m: int,
    intermediate_size: int,
    activation: str = "silu_and_mul",
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> bool:
    """Return True iff the fused activation + MXFP8 configuration is supported."""
    if not _is_valid_int(m) or m < 1 or m > FUSED_ACT_MXFP8_MAX_M:
        return False
    try:
        _validate_fused_act_params(
            intermediate_size=intermediate_size,
            activation=activation,
            w13_layout=w13_layout,
            scale_layout=scale_layout,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    except (TypeError, ValueError):
        return False
    return True


def fused_act_mxfp8_scale_shape(
    m: int,
    intermediate_size: int,
    *,
    scale_layout: str = "swizzled_128x4",
) -> tuple[int, int]:
    """Return required 2D UE8M0 scale tensor shape for ``(m, intermediate_size)``."""
    if not _is_valid_int(m) or m < 0 or m > FUSED_ACT_MXFP8_MAX_M:
        raise ValueError(f"m must be an int in [0, {FUSED_ACT_MXFP8_MAX_M}], got {m!r}")
    if (
        not _is_valid_int(intermediate_size)
        or intermediate_size < FUSED_ACT_MXFP8_MIN_I
        or intermediate_size > FUSED_ACT_MXFP8_MAX_I
        or intermediate_size % 64 != 0
    ):
        raise ValueError(
            f"intermediate_size must be in [{FUSED_ACT_MXFP8_MIN_I}, "
            f"{FUSED_ACT_MXFP8_MAX_I}] and divisible by 64, got {intermediate_size!r}"
        )
    groups_k = intermediate_size // 32
    if scale_layout == "swizzled_128x4":
        rows = 0 if m == 0 else align_up(m, 128)
        cols = align_up(groups_k, 4)
        return (rows, cols)
    if scale_layout == "linear":
        return (m, groups_k)
    raise ValueError(
        f"scale_layout must be one of {FUSED_ACT_MXFP8_SCALE_LAYOUTS}, got {scale_layout!r}"
    )


# ---------------------------------------------------------------------------
# CuTe-DSL Kernel
# ---------------------------------------------------------------------------


class FusedActMxfp8Kernel:
    """Single-launch SM120 CuTe-DSL Fused Activation + MXFP8 quantization kernel."""

    def __init__(
        self,
        *,
        max_m: int,
        intermediate_size: int,
        activation: str = "silu_and_mul",
        w13_layout: str = "w13",
        scale_layout: str = "swizzled_128x4",
        emit_act: bool = False,
        emit_scale_rows: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_ACT_MXFP8_MAX_M:
            raise ValueError(
                f"Fused Act MXFP8 requires 1 <= max_m <= {FUSED_ACT_MXFP8_MAX_M}, "
                f"got {max_m!r}"
            )
        act, eff_layout, _, _, _ = _validate_fused_act_params(
            intermediate_size=intermediate_size,
            activation=activation,
            w13_layout=w13_layout,
            scale_layout=scale_layout,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
        )
        self.max_m = int(max_m)
        self.intermediate_size = int(intermediate_size)
        self.groups_k = self.intermediate_size // 32
        self.k_tiles = (self.groups_k + 3) // 4
        self.groups_k_aligned4 = (self.groups_k % 4) == 0

        # 256 threads = 16 half-warps of 16 threads = 16 k_tiles (2048 elements) per pass.
        self.threads = FUSED_ACT_MXFP8_THREADS
        self.warps = FUSED_ACT_MXFP8_WARPS
        self.tiles_per_pass = self.threads // 16  # 16
        self.num_passes = (
            self.k_tiles + self.tiles_per_pass - 1
        ) // self.tiles_per_pass

        self.activation = act
        self.is_gated = act in FUSED_ACT_MXFP8_GATED_ACTIVATIONS
        self.w13_layout = eff_layout
        self.gate_first = eff_layout == "w13"
        self.input_width = (
            2 * self.intermediate_size if self.is_gated else self.intermediate_size
        )

        self.scale_layout = str(scale_layout)
        self.is_swizzled = self.scale_layout == "swizzled_128x4"
        self.emit_act = bool(emit_act)
        self.emit_scale_rows = bool(emit_scale_rows)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)

    def smem_bytes(self) -> int:
        """Return static shared memory footprint in bytes (always 0 B)."""
        return 0

    @cute.jit
    def _sigmoid_f32(self, x: Float32) -> Float32:
        exp_neg = cute.math.exp(-x, fastmath=self.fast_math)
        return div_rn_f32(Float32(1.0), Float32(1.0) + exp_neg)

    @cute.jit
    def _eval_act(
        self,
        g: Float32,
        u: Float32,
        swiglu_limit: Float32,
        swiglu_alpha: Float32,
        swiglu_beta: Float32,
    ) -> Float32:
        if cutlass.const_expr(self.activation == "silu_and_mul"):
            sig = self._sigmoid_f32(g)
            return (g * sig) * u
        elif cutlass.const_expr(self.activation == "gelu_and_mul"):
            act_g = g
            if g == g:
                if g >= Float32(10.0):
                    act_g = g
                elif g <= Float32(-10.0):
                    # Preserves -0.0 sign bit for finite g <= -10 and yields NaN for -Inf.
                    act_g = g * Float32(0.0)
                else:
                    g_cube = (g * g) * g
                    inner = Float32(_GEGLU_SQRT_2_OVER_PI) * (
                        g + Float32(_GEGLU_CUBIC_COEFF) * g_cube
                    )
                    t = cute.math.tanh(inner, fastmath=self.fast_math)
                    act_g = Float32(0.5) * g * (Float32(1.0) + t)
            return act_g * u
        elif cutlass.const_expr(self.activation == "swigluoai"):
            gc = fmin_f32(g, swiglu_limit) if g == g else g
            uc = fmax_f32(fmin_f32(u, swiglu_limit), -swiglu_limit) if u == u else u
            sig = self._sigmoid_f32(swiglu_alpha * gc)
            return (gc * sig) * (uc + swiglu_beta)
        else:
            out = g
            if g == g:
                r = fmax_f32(g, Float32(0.0))
                out = r * r
            return out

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
        x_ptr: cute.Pointer,
        act_out_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        scale_rows_out_ptr: cute.Pointer,
        swiglu_limit: Float32,
        swiglu_alpha: Float32,
        swiglu_beta: Float32,
        min_amax: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            act_out_ptr,
            q_out_ptr,
            scale_out_ptr,
            scale_rows_out_ptr,
            swiglu_limit,
            swiglu_alpha,
            swiglu_beta,
            min_amax,
            runtime_m,
            runtime_rows_padded,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            smem=0,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        act_out_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        scale_rows_out_ptr: cute.Pointer,
        swiglu_limit: Float32,
        swiglu_alpha: Float32,
        swiglu_beta: Float32,
        min_amax: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta_row, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        local_tile = tid // Int32(16)
        lane16 = tid % Int32(16)
        k4 = lane16 // Int32(4)
        lane4 = lane16 % Int32(4)

        x_base = x_ptr.toint()
        act_base = act_out_ptr.toint()
        q_base = q_out_ptr.toint()
        scale_base = scale_out_ptr.toint()
        scale_rows_base = scale_rows_out_ptr.toint()

        row_limit = runtime_rows_padded if self.is_swizzled else runtime_m
        row = cta_row
        while row < row_limit:
            if row < runtime_m:
                x_row_ptr = x_base + Int64(row) * Int64(self.input_width * 2)
                if cutlass.const_expr(self.is_gated):
                    if cutlass.const_expr(self.gate_first):
                        gate_row_ptr = x_row_ptr
                        up_row_ptr = x_row_ptr + Int64(self.intermediate_size * 2)
                    else:
                        up_row_ptr = x_row_ptr
                        gate_row_ptr = x_row_ptr + Int64(self.intermediate_size * 2)
                else:
                    gate_row_ptr = x_row_ptr
                    up_row_ptr = x_row_ptr

                act_row_ptr = act_base + Int64(row) * Int64(self.intermediate_size * 2)
                q_row_ptr = q_base + Int64(row) * Int64(self.intermediate_size)

                for p in cutlass.range_constexpr(self.num_passes):
                    tile_k = Int32(p * self.tiles_per_pass) + local_tile
                    block_idx = tile_k * Int32(4) + k4
                    elem_base = block_idx * Int32(32) + lane4 * Int32(8)
                    active = block_idx < Int32(self.groups_k)

                    q_vals = cute.make_rmem_tensor((8,), Float32)
                    local_amax = Float32(0.0)

                    if active:
                        g_addr = gate_row_ptr + Int64(elem_base) * Int64(2)
                        g0, g1, g2, g3 = ld_global_v4_u32(g_addr)
                        g_pair = (g0, g1, g2, g3)

                        y_vals = cute.make_rmem_tensor((8,), Float32)
                        if cutlass.const_expr(self.is_gated):
                            u_addr = up_row_ptr + Int64(elem_base) * Int64(2)
                            u0, u1, u2, u3 = ld_global_v4_u32(u_addr)
                            u_pair = (u0, u1, u2, u3)
                            for i in cutlass.range_constexpr(4):
                                vg0, vg1 = _unpack_bf16x2_to_f32x2(g_pair[i])
                                vu0, vu1 = _unpack_bf16x2_to_f32x2(u_pair[i])
                                y_vals[2 * i] = self._eval_act(
                                    vg0, vu0, swiglu_limit, swiglu_alpha, swiglu_beta
                                )
                                y_vals[2 * i + 1] = self._eval_act(
                                    vg1, vu1, swiglu_limit, swiglu_alpha, swiglu_beta
                                )
                        else:
                            for i in cutlass.range_constexpr(4):
                                vg0, vg1 = _unpack_bf16x2_to_f32x2(g_pair[i])
                                y_vals[2 * i] = self._eval_act(
                                    vg0,
                                    Float32(0.0),
                                    swiglu_limit,
                                    swiglu_alpha,
                                    swiglu_beta,
                                )
                                y_vals[2 * i + 1] = self._eval_act(
                                    vg1,
                                    Float32(0.0),
                                    swiglu_limit,
                                    swiglu_alpha,
                                    swiglu_beta,
                                )

                        b0 = _pack_f32x2_to_bf16x2_exact(y_vals[0], y_vals[1])
                        b1 = _pack_f32x2_to_bf16x2_exact(y_vals[2], y_vals[3])
                        b2 = _pack_f32x2_to_bf16x2_exact(y_vals[4], y_vals[5])
                        b3 = _pack_f32x2_to_bf16x2_exact(y_vals[6], y_vals[7])

                        if cutlass.const_expr(self.emit_act):
                            st_global_v4_u32(
                                act_row_ptr + Int64(elem_base) * Int64(2),
                                b0,
                                b1,
                                b2,
                                b3,
                            )

                        q_vals[0], q_vals[1] = _unpack_bf16x2_to_f32x2(b0)
                        q_vals[2], q_vals[3] = _unpack_bf16x2_to_f32x2(b1)
                        q_vals[4], q_vals[5] = _unpack_bf16x2_to_f32x2(b2)
                        q_vals[6], q_vals[7] = _unpack_bf16x2_to_f32x2(b3)

                        # Match b12x quantize_mxfp8_rows_cute max.f32 semantics:
                        # finite values dominate NaN on mixed blocks; all-NaN stays NaN.
                        local_amax = fabs_f32(q_vals[0])
                        for i in cutlass.range_constexpr(1, 8):
                            local_amax = fmax_f32(local_amax, fabs_f32(q_vals[i]))

                    # Convergent block-32 reduction across 4 lanes (lane4=0..3).
                    blk_amax = fmax_f32(local_amax, _shfl_xor_f32(local_amax, Int32(1)))
                    blk_amax = fmax_f32(blk_amax, _shfl_xor_f32(blk_amax, Int32(2)))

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

                        s_vals = cute.make_rmem_tensor((8,), Float32)
                        for i in cutlass.range_constexpr(8):
                            s_vals[i] = q_vals[i] * inv_s
                        p_lo = cvt_f32x4_to_e4m3x4(
                            s_vals[0], s_vals[1], s_vals[2], s_vals[3]
                        )
                        p_hi = cvt_f32x4_to_e4m3x4(
                            s_vals[4], s_vals[5], s_vals[6], s_vals[7]
                        )
                        packed64 = (Uint64(p_hi) << Uint64(32)) | Uint64(p_lo)
                        st_global_u64(q_row_ptr + Int64(elem_base), packed64)

                    # Convergent 4-byte k_tile scale pack across k4=0..3 (stride 4 lanes).
                    sb_1 = _shfl_xor_u32(sb, Int32(4))
                    pair = sb | (sb_1 << Uint32(8))
                    pair_hi = _shfl_xor_u32(pair, Int32(8))
                    packed4 = pair | (pair_hi << Uint32(16))

                    if tile_k < Int32(self.k_tiles) and lane16 == Int32(0):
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
                # Padded scale rows [runtime_m, align_up(runtime_m, 128)) -> 0x7F (UE8M0 1.0).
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
                    g = tid
                    while g < Int32(self.k_tiles):
                        st_global_u32(
                            tile_base + Int64(g) * Int64(512), Uint32(_UE8M0_ONE_X4)
                        )
                        g = g + Int32(self.threads)

            row = row + grid_x

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Immutable Bundle, Thread-Safe Cache, and Validated Launch API
# ---------------------------------------------------------------------------


def _restore_fused_act_mxfp8_bundle(
    kernels: tuple[object, ...],
    metadata: dict[str, object],
) -> "_FusedActMxfp8Bundle":
    bundle = _FusedActMxfp8Bundle(
        _kernels=tuple(kernels),
        max_m=int(metadata["max_m"]),
        intermediate_size=int(metadata["intermediate_size"]),
        activation=str(metadata["activation"]),
        w13_layout=str(metadata["w13_layout"]),
        scale_layout=str(metadata["scale_layout"]),
        emit_act=bool(metadata["emit_act"]),
        emit_scale_rows=bool(metadata["emit_scale_rows"]),
        fast_math=bool(metadata["fast_math"]),
        use_pdl=bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )
    attach_programs(bundle, *bundle._kernels)
    return bundle


@dataclass(frozen=True)
class _FusedActMxfp8Bundle:
    """Immutable compiled kernel handle with validated specialization metadata."""

    _kernels: tuple[object, ...]
    max_m: int
    intermediate_size: int
    activation: str
    w13_layout: str
    scale_layout: str
    emit_act: bool
    emit_scale_rows: bool
    fast_math: bool
    use_pdl: bool
    device_ordinal: int

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels

    def __reduce_ex__(self, protocol):
        return (
            _restore_fused_act_mxfp8_bundle,
            (
                self._kernels,
                {
                    "max_m": self.max_m,
                    "intermediate_size": self.intermediate_size,
                    "activation": self.activation,
                    "w13_layout": self.w13_layout,
                    "scale_layout": self.scale_layout,
                    "emit_act": self.emit_act,
                    "emit_scale_rows": self.emit_scale_rows,
                    "fast_math": self.fast_math,
                    "use_pdl": self.use_pdl,
                    "device_ordinal": self.device_ordinal,
                },
            ),
        )


def _tensor_span_bytes(t: torch.Tensor) -> tuple[int, int]:
    """Return half-open byte range for a contiguous tensor validated by callers."""
    start = int(t.data_ptr())
    if t.numel() == 0:
        return start, start
    return start, start + int(t.numel()) * int(t.element_size())


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < a[1] and b[0] < b[1] and a[0] < b[1] and b[0] < a[1]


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
                    "compile_fused_act_mxfp8 cannot cold-compile during "
                    "CUDA graph capture; precompile before capture"
                )


def clear_fused_act_mxfp8_cache() -> None:
    """Clear the process-local compiled kernel and bundle caches."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
        _EXEC_CACHE.clear()


def compile_fused_act_mxfp8(
    *,
    max_m: int,
    intermediate_size: int,
    activation: str = "silu_and_mul",
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    emit_act: bool = False,
    emit_scale_rows: bool = False,
    fast_math: bool = False,
    use_pdl: bool = True,
    device_ordinal: int | None = None,
) -> _FusedActMxfp8Bundle:
    """Compile and cache an immutable ``FusedActMxfp8Kernel`` specialization.

    Compiled executables are keyed by static specialization (including
    ``use_pdl`` and ``device_ordinal``) separately from the bundle's declared
    ``max_m`` bound so distinct ``max_m`` values sharing a grid configuration
    reuse the same compiled executable without triggering cold compilation.
    """
    if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_ACT_MXFP8_MAX_M:
        raise ValueError(
            f"Fused Act MXFP8 requires 1 <= max_m <= {FUSED_ACT_MXFP8_MAX_M}, got {max_m!r}"
        )
    act, eff_layout, _, _, _ = _validate_fused_act_params(
        intermediate_size=intermediate_size,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
    )

    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_act_mxfp8 requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)

    kernel = FusedActMxfp8Kernel(
        max_m=max_m,
        intermediate_size=intermediate_size,
        activation=act,
        w13_layout=eff_layout,
        scale_layout=scale_layout,
        emit_act=emit_act,
        emit_scale_rows=emit_scale_rows,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )

    exec_key = (
        kernel.intermediate_size,
        kernel.activation,
        kernel.w13_layout,
        kernel.scale_layout,
        kernel.emit_act,
        kernel.emit_scale_rows,
        kernel.fast_math,
        kernel.use_pdl,
        device_ordinal,
    )
    cache_key = (int(max_m), *exec_key)

    def _record_and_retain(bundle: _FusedActMxfp8Bundle) -> _FusedActMxfp8Bundle:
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
            p_u8_16 = make_ptr(Uint8, 16, gmem, assumed_align=16)
            p_u8_2 = make_ptr(Uint8, 16, gmem, assumed_align=2)

            spec_key = (
                kernel.intermediate_size,
                kernel.activation,
                kernel.w13_layout,
                kernel.scale_layout,
                kernel.emit_act,
                kernel.emit_scale_rows,
                kernel.fast_math,
                kernel.use_pdl,
            )
            compile_spec = KernelCompileSpec.from_key(
                "quantization.fused_act_mxfp8",
                2,
                spec_key,
                labels=(
                    "intermediate_size",
                    "activation",
                    "w13_layout",
                    "scale_layout",
                    "emit_act",
                    "emit_scale_rows",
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
                    p_u8_16,
                    p_u8_16 if kernel.is_swizzled else p_u8_2,
                    p_u8_2,
                    Float32(_SWIGLUOAI_DEFAULT_LIMIT),
                    Float32(_SWIGLUOAI_DEFAULT_ALPHA),
                    Float32(_SWIGLUOAI_DEFAULT_BETA),
                    Float32(0.0),
                    Int32(kernel.max_m),
                    Int32(
                        align_up(kernel.max_m, 128)
                        if kernel.is_swizzled
                        else kernel.max_m
                    ),
                    Int32(
                        min(
                            align_up(kernel.max_m, 128)
                            if kernel.is_swizzled
                            else kernel.max_m,
                            FUSED_ACT_MXFP8_MAX_GRID_CTAS,
                        )
                    ),
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0),
                    compile_spec=compile_spec,
                )
            _EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedActMxfp8Bundle(
            _kernels=(c_kernel,),
            max_m=kernel.max_m,
            intermediate_size=kernel.intermediate_size,
            activation=kernel.activation,
            w13_layout=kernel.w13_layout,
            scale_layout=kernel.scale_layout,
            emit_act=kernel.emit_act,
            emit_scale_rows=kernel.emit_scale_rows,
            fast_math=kernel.fast_math,
            use_pdl=kernel.use_pdl,
            device_ordinal=device_ordinal,
        )
        attach_programs(bundle, c_kernel)
        _KERNEL_CACHE[cache_key] = bundle
        return _record_and_retain(bundle)


def launch_fused_act_mxfp8(
    x: torch.Tensor,
    q_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    act_out: torch.Tensor | None = None,
    scale_rows_out: torch.Tensor | None = None,
    activation: str = "silu_and_mul",
    w13_layout: str = "w13",
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    min_amax: float = 0.0,
    fast_math: bool = False,
    use_pdl: bool = True,
    max_m: int | None = None,
    compiled: _FusedActMxfp8Bundle | None = None,
) -> None:
    """Launch ``FusedActMxfp8Kernel`` (inference-only) with strict contract validation."""
    if max_m is not None:
        if not _is_valid_int(max_m):
            raise TypeError(f"max_m must be an int or None, got {type(max_m).__name__}")
        if max_m < 1 or max_m > FUSED_ACT_MXFP8_MAX_M:
            raise ValueError(f"max_m={max_m} must be in [1, {FUSED_ACT_MXFP8_MAX_M}]")
    if compiled is not None and not isinstance(compiled, _FusedActMxfp8Bundle):
        raise TypeError(
            f"compiled must be a bundle from compile_fused_act_mxfp8, "
            f"got {type(compiled).__name__}"
        )

    for name, tensor in (("x", x), ("q_out", q_out), ("scale_out", scale_out)):
        _check_view_bits(name, tensor)
    for name, opt_t in (("act_out", act_out), ("scale_rows_out", scale_rows_out)):
        if opt_t is not None:
            _check_view_bits(name, opt_t)

    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous 2D bfloat16")
    m, in_width = int(x.shape[0]), int(x.shape[1])

    is_gated = activation in FUSED_ACT_MXFP8_GATED_ACTIVATIONS
    if is_gated:
        if in_width % 2 != 0:
            raise ValueError(
                f"Gated activation {activation!r} requires even x width, got {in_width}"
            )
        inter = in_width // 2
    else:
        inter = in_width

    act, eff_layout, lim_f, alpha_f, beta_f = _validate_fused_act_params(
        intermediate_size=inter,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )
    min_amax_f = _validate_float_param("min_amax", min_amax, require_nonnegative=True)

    emit_act = act_out is not None
    emit_scale_rows = scale_rows_out is not None

    device = x.device
    check_tensors: list[tuple[str, torch.Tensor]] = [
        ("q_out", q_out),
        ("scale_out", scale_out),
    ]
    if act_out is not None:
        check_tensors.append(("act_out", act_out))
    if scale_rows_out is not None:
        check_tensors.append(("scale_rows_out", scale_rows_out))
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
    if tuple(q_out.shape) != (m, inter):
        raise ValueError(
            f"q_out must have shape ({m}, {inter}), got {tuple(q_out.shape)}"
        )

    if scale_out.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(
            f"scale_out must be uint8 or float8_e8m0fnu, got {scale_out.dtype}"
        )
    if not scale_out.is_contiguous():
        raise ValueError("scale_out must be contiguous")
    expected_sf_2d = fused_act_mxfp8_scale_shape(m, inter, scale_layout=scale_layout)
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
    elif scale_out.ndim == 6 and scale_layout == "swizzled_128x4":
        row_tiles = 0 if m == 0 else align_up(m, 128) // 128
        k_tiles = (inter // 32 + 3) // 4
        expected_6d = (1, row_tiles, k_tiles, 32, 4, 4)
        if tuple(scale_out.shape) != expected_6d:
            raise ValueError(
                f"6D swizzled scale_out must have shape {expected_6d}, "
                f"got {tuple(scale_out.shape)}"
            )
    else:
        raise ValueError(
            f"scale_out has unsupported shape {tuple(scale_out.shape)} for layout {scale_layout!r}"
        )

    if act_out is not None:
        if act_out.dtype != torch.bfloat16 or not act_out.is_contiguous():
            raise ValueError("act_out must be contiguous bfloat16")
        if tuple(act_out.shape) != (m, inter):
            raise ValueError(
                f"act_out must have shape ({m}, {inter}), got {tuple(act_out.shape)}"
            )

    if scale_rows_out is not None:
        if scale_rows_out.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError(
                f"scale_rows_out must be uint8 or float8_e8m0fnu, got {scale_rows_out.dtype}"
            )
        if not scale_rows_out.is_contiguous():
            raise ValueError("scale_rows_out must be contiguous")
        groups_k = inter // 32
        if tuple(scale_rows_out.shape) not in ((m, groups_k), (1, m, groups_k)):
            raise ValueError(
                f"scale_rows_out must have shape ({m}, {groups_k}) or (1, {m}, {groups_k}), "
                f"got {tuple(scale_rows_out.shape)}"
            )

    # Alignment checks. Swizzled 128x4 requires 16-byte alignment to satisfy
    # downstream SM120 TMA / block-scaled MMA scale-factor consumer alignment.
    for name, tensor in (("x", x), ("q_out", q_out)):
        if tensor.numel() > 0 and (tensor.data_ptr() % 16) != 0:
            raise ValueError(f"{name} data_ptr must be 16-byte aligned")
    if act_out is not None and act_out.numel() > 0 and (act_out.data_ptr() % 16) != 0:
        raise ValueError("act_out data_ptr must be 16-byte aligned")
    sf_align = (
        16 if scale_layout == "swizzled_128x4" else (4 if (inter // 32) % 4 == 0 else 2)
    )
    if scale_out.numel() > 0 and (scale_out.data_ptr() % sf_align) != 0:
        raise ValueError(
            f"scale_out data_ptr must be {sf_align}-byte aligned"
            + (
                " (required by SM120 swizzled_128x4 MMA consumers)"
                if scale_layout == "swizzled_128x4"
                else ""
            )
        )
    if scale_rows_out is not None and scale_rows_out.numel() > 0:
        sr_align = 4 if (inter // 32) % 4 == 0 else 2
        if (scale_rows_out.data_ptr() % sr_align) != 0:
            raise ValueError(f"scale_rows_out data_ptr must be {sr_align}-byte aligned")

    # Destructive buffer aliasing checks.
    outputs: list[tuple[str, torch.Tensor]] = [
        ("q_out", q_out),
        ("scale_out", scale_out),
    ]
    if act_out is not None:
        outputs.append(("act_out", act_out))
    if scale_rows_out is not None:
        outputs.append(("scale_rows_out", scale_rows_out))
    x_span = _tensor_span_bytes(x)
    for idx_a, (name_a, t_a) in enumerate(outputs):
        rng_a = _tensor_span_bytes(t_a)
        if _ranges_overlap(rng_a, x_span):
            raise ValueError(f"Output buffer {name_a} must not alias input buffer x")
        for name_b, t_b in outputs[idx_a + 1 :]:
            if _ranges_overlap(rng_a, _tensor_span_bytes(t_b)):
                raise ValueError(f"Output buffers {name_a} and {name_b} must not alias")

    if compiled is not None:
        if max_m is not None and max_m != compiled.max_m:
            raise ValueError(
                f"max_m={max_m} does not match compiled.max_m={compiled.max_m}"
            )
        if compiled.intermediate_size != inter:
            raise ValueError(
                f"compiled intermediate_size={compiled.intermediate_size} != {inter}"
            )
        if m > compiled.max_m:
            raise ValueError(f"runtime m={m} exceeds compiled max_m={compiled.max_m}")
        if (
            compiled.activation != act
            or compiled.w13_layout != eff_layout
            or compiled.scale_layout != scale_layout
            or compiled.emit_act != emit_act
            or compiled.emit_scale_rows != emit_scale_rows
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
        raise ValueError(f"launch_fused_act_mxfp8 requires CUDA tensors, got {device}")

    dev_ord = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    _check_blackwell_capability(dev_ord)

    if compiled is None:
        plan_m = m if max_m is None else int(max_m)
        compiled = compile_fused_act_mxfp8(
            max_m=plan_m,
            intermediate_size=inter,
            activation=act,
            w13_layout=eff_layout,
            scale_layout=scale_layout,
            emit_act=emit_act,
            emit_scale_rows=emit_scale_rows,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

    c_kernel = compiled._kernels[0]
    if _is_unresolved_deferred_kernel(c_kernel):
        with torch.cuda.device(dev_ord):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "launch_fused_act_mxfp8 cannot lazily resolve a "
                    "DeferredCuTeKernel during CUDA graph capture; materialize first"
                )

    act_ptr = (
        _ptr_gmem(act_out, BFloat16) if act_out is not None else _ptr_gmem(x, BFloat16)
    )
    sf_ptr = _ptr_gmem(
        scale_out, Uint8, align=16 if scale_layout == "swizzled_128x4" else 2
    )
    sr_ptr = (
        _ptr_gmem(scale_rows_out, Uint8, align=2)
        if scale_rows_out is not None
        else _ptr_gmem(scale_out, Uint8, align=2)
    )
    runtime_rows_padded = align_up(m, 128) if scale_layout == "swizzled_128x4" else m
    runtime_grid_x = min(runtime_rows_padded, FUSED_ACT_MXFP8_MAX_GRID_CTAS)

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(x, BFloat16),
                act_ptr,
                _ptr_gmem(q_out, Uint8),
                sf_ptr,
                sr_ptr,
                Float32(lim_f),
                Float32(alpha_f),
                Float32(beta_f),
                Float32(min_amax_f),
                Int32(m),
                Int32(runtime_rows_padded),
                Int32(runtime_grid_x),
                current_cuda_stream(),
            ),
        )


__all__ = [
    "FUSED_ACT_MXFP8_ACTIVATIONS",
    "FUSED_ACT_MXFP8_GATED_ACTIVATIONS",
    "FUSED_ACT_MXFP8_MAX_GRID_CTAS",
    "FUSED_ACT_MXFP8_MAX_I",
    "FUSED_ACT_MXFP8_MAX_M",
    "FUSED_ACT_MXFP8_MIN_I",
    "FUSED_ACT_MXFP8_SCALE_LAYOUTS",
    "FUSED_ACT_MXFP8_THREADS",
    "FUSED_ACT_MXFP8_W13_LAYOUTS",
    "FUSED_ACT_MXFP8_WARPS",
    "FusedActMxfp8Kernel",
    "clear_fused_act_mxfp8_cache",
    "compile_fused_act_mxfp8",
    "fused_act_mxfp8_input_width",
    "fused_act_mxfp8_scale_shape",
    "fused_act_mxfp8_supported",
    "is_supported",
    "launch_fused_act_mxfp8",
]
