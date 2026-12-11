"""Single-launch SM120 CuTe-DSL Fused Activation + NVFP4 Quantization kernel.

Fuses the FFN activation boundary into one GPU launch with a single HBM read
per row, eliminating the full-width BF16 intermediate write+read between FC1
and FC2 on dense and MoE NVFP4 FFN layers:

1. Activation in FP32 with BF16 intermediate rounding parity:
   - ``silu_and_mul``: ``silu(gate) * up`` on ``[M, 2*I]``
   - ``gelu_and_mul``: ``gelu_tanh(gate) * up`` on ``[M, 2*I]``
   - ``swigluoai``: clamped SwiGLU ``g_c * sigmoid(alpha * g_c) * (u_c + beta)``
     with ``g_c = min(gate, limit)`` and ``u_c = clamp(up, -limit, limit)`` on
     ``[M, 2*I]``
   - ``relu2``: ungated ``max(x, 0)^2`` on ``[M, I]``
   - Gated ``w13_layout`` matches the repo-wide ``b12x`` convention:
     ``"w31"`` / ``"gate_up"`` (default) is ``[gate, up]``
     (``gate = x[:, :I]``, ``up = x[:, I:]``), and ``"w13"`` / ``"up_gate"`` is
     ``[up, gate]`` (``up = x[:, :I]``, ``gate = x[:, I:]``).
2. Optional BF16 post-activation output (``act_out``).
3. Optional dynamic per-row global scale computation
   (``global_scale_out[row] = (448 * 6) / row_amax`` for any positive finite
   row maximum whose ratio fits FP32, fallback ``1.0`` on zero, non-finite,
   or overflowing-ratio rows; blocks containing any non-finite value emit
   deterministic zero scale and zero FP4 payload bytes) or static scalar/per-row ``global_scale``.
4. Inline block-16 NVFP4 E2M1/UE4M3 quantization writing packed FP4 bytes
   directly to ``fp4_out`` and UE4M3 block scales directly into either SM120
   128x4 swizzled MMA layout (with deterministic 32-bit zero-padding of rows
   ``[m, align_up(m, 128))``) or linear ``[m, I // 16]`` layout.
5. SM120 Programmatic Dependent Launch (PDL) wait at entry before any global
   access and dependent launch trigger at exit.

Memory hierarchy:
- Static ``global_scale`` (``64 <= I <= 32768``, ``I % 64 == 0``): 0 bytes
  dynamic SMEM, pure register streaming, single HBM read, zero CTA barriers.
- Dynamic per-row ``global_scale`` (``64 <= I <= 8192``, ``I % 64 == 0``):
  register-resident (48 B dynamic SMEM) for ``I <= 4096`` and SMEM-staged
  (up to 32,816 B total dynamic SMEM, <= 48 KiB) for ``4096 < I <= 8192``,
  preserving a single HBM read per row.
"""

from __future__ import annotations

import math
import struct
import threading
from contextlib import nullcontext
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64

from b12x._lib.compile_plan import (
    attach_programs,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.constants import FLOAT4_E2M1_MAX, FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    fp8_e4m3_to_f32_and_rcp,
    pack_f32x2_to_bf16x2,
)
from b12x._lib.intrinsics.math import (
    align_up,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    rcp_approx_ftz,
)
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    st_global_f32,
    st_global_u8,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_to_float2_scaled,
)
from b12x._lib.intrinsics.quantization import quantize_block_fp4
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


FUSED_ACT_NVFP4_ACTIVATIONS = (
    "silu_and_mul",
    "gelu_and_mul",
    "swigluoai",
    "relu2",
)
FUSED_ACT_NVFP4_GATED_ACTIVATIONS = frozenset(
    {"silu_and_mul", "gelu_and_mul", "swigluoai"}
)
_W13_LAYOUT_ALIASES = {
    "w13": "w13",
    "w31": "w31",
    "up_gate": "w13",
    "gate_up": "w31",
}
FUSED_ACT_NVFP4_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
FUSED_ACT_NVFP4_MIN_I = 64
FUSED_ACT_NVFP4_MAX_I_DYNAMIC = 8192
FUSED_ACT_NVFP4_MAX_I_STATIC = 32768
FUSED_ACT_NVFP4_THREADS = 256
FUSED_ACT_NVFP4_WARPS = 8
FUSED_ACT_NVFP4_MAX_GRID_CTAS = 4096
FUSED_ACT_NVFP4_MAX_M = (1 << 31) - 1 - 128 - FUSED_ACT_NVFP4_MAX_GRID_CTAS
_NVFP4_MAX_PRODUCT = 448.0 * 6.0  # 2688.0
_FLT_MAX_F32 = 3.4028235e38

GEGLU_SQRT_2_OVER_PI = 0.7978845608028654
GEGLU_CUBIC_COEFF = 0.044715
SWIGLUOAI_DEFAULT_LIMIT = 7.0
SWIGLUOAI_DEFAULT_ALPHA = 1.702
SWIGLUOAI_DEFAULT_BETA = 1.0

_CACHE_LOCK = threading.RLock()
_EXEC_CACHE: dict[tuple[Any, ...], Any] = {}
_KERNEL_CACHE: dict[tuple[Any, ...], "_FusedActNvfp4Bundle"] = {}
register_program_cache(_EXEC_CACHE, lock=_CACHE_LOCK)
register_program_cache(_KERNEL_CACHE, lock=_CACHE_LOCK)


def is_supported(device: int | torch.device | str | None = None) -> bool:
    """Return True when ``device`` is SM12x and nvidia-cutlass-dsl meets b12x's minimum."""
    if isinstance(device, bool):
        return False
    return default_is_supported(device=device)


def clear_fused_act_nvfp4_cache() -> None:
    """Clear in-process compiled executable and bundle caches."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
        _EXEC_CACHE.clear()


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_float_param(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Fused Act NVFP4 {name} must be a real number, got {type(val).__name__}"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"Fused Act NVFP4 {name} overflows float, got {val!r}"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(f"Fused Act NVFP4 {name} must be finite, got {val!r}")
    try:
        narrowed = struct.unpack("f", struct.pack("f", fval))[0]
    except OverflowError as exc:
        raise ValueError(
            f"Fused Act NVFP4 {name} overflows float32, got {val!r}"
        ) from exc
    if not math.isfinite(narrowed):
        raise ValueError(
            f"Fused Act NVFP4 {name} is non-finite in float32, got {val!r}"
        )
    return float(narrowed)


def _validate_fused_act_params(
    *,
    intermediate_size: int,
    activation: str,
    w13_layout: str,
    scale_layout: str,
    dynamic_global_scale: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> tuple[str, str, float, float, float]:
    if not isinstance(activation, str) or activation not in FUSED_ACT_NVFP4_ACTIVATIONS:
        raise ValueError(
            f"Fused Act NVFP4 activation must be one of "
            f"{FUSED_ACT_NVFP4_ACTIVATIONS}, got {activation!r}"
        )
    if not isinstance(w13_layout, str):
        raise ValueError(
            "Fused Act NVFP4 w13_layout must be one of 'w13'/'w31' "
            f"(or 'up_gate'/'gate_up' aliases), got {w13_layout!r}"
        )
    norm_layout = _W13_LAYOUT_ALIASES.get(w13_layout.lower())
    if norm_layout is None:
        raise ValueError(
            "Fused Act NVFP4 w13_layout must be one of 'w13'/'w31' "
            f"(or 'up_gate'/'gate_up' aliases), got {w13_layout!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_ACT_NVFP4_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"Fused Act NVFP4 scale_layout must be one of "
            f"{FUSED_ACT_NVFP4_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    max_i = (
        FUSED_ACT_NVFP4_MAX_I_DYNAMIC
        if dynamic_global_scale
        else FUSED_ACT_NVFP4_MAX_I_STATIC
    )
    if (
        not _is_valid_int(intermediate_size)
        or intermediate_size < FUSED_ACT_NVFP4_MIN_I
        or intermediate_size > max_i
        or intermediate_size % 64 != 0
    ):
        raise ValueError(
            f"Fused Act NVFP4 requires {FUSED_ACT_NVFP4_MIN_I} <= intermediate_size <= "
            f"{max_i} and intermediate_size % 64 == 0, got {intermediate_size!r}"
        )

    if activation == "swigluoai":
        lim = _validate_float_param(
            "swiglu_limit",
            SWIGLUOAI_DEFAULT_LIMIT if swiglu_limit is None else swiglu_limit,
        )
        if lim <= 0.0:
            raise ValueError(
                f"Fused Act NVFP4 swiglu_limit must be > 0 in float32, got {swiglu_limit!r}"
            )
        alpha = _validate_float_param(
            "swiglu_alpha",
            SWIGLUOAI_DEFAULT_ALPHA if swiglu_alpha is None else swiglu_alpha,
        )
        beta = _validate_float_param(
            "swiglu_beta",
            SWIGLUOAI_DEFAULT_BETA if swiglu_beta is None else swiglu_beta,
        )
    else:
        if swiglu_limit is not None:
            raise ValueError(
                f"Fused Act NVFP4 swiglu_limit is only valid for 'swigluoai', got {activation!r}"
            )
        if swiglu_alpha is not None:
            raise ValueError(
                f"Fused Act NVFP4 swiglu_alpha is only valid for 'swigluoai', got {activation!r}"
            )
        if swiglu_beta is not None:
            raise ValueError(
                f"Fused Act NVFP4 swiglu_beta is only valid for 'swigluoai', got {activation!r}"
            )
        lim, alpha, beta = SWIGLUOAI_DEFAULT_LIMIT, 1.0, 0.0

    eff_layout = (
        norm_layout if activation in FUSED_ACT_NVFP4_GATED_ACTIVATIONS else "w31"
    )
    return activation, eff_layout, lim, alpha, beta


def fused_act_nvfp4_input_width(activation: str, intermediate_size: int) -> int:
    """Return expected last-dimension width of BF16 input ``x``."""
    if not isinstance(activation, str) or activation not in FUSED_ACT_NVFP4_ACTIVATIONS:
        raise ValueError(
            f"Fused Act NVFP4 activation must be one of "
            f"{FUSED_ACT_NVFP4_ACTIVATIONS}, got {activation!r}"
        )
    if not _is_valid_int(intermediate_size) or intermediate_size < 1:
        raise ValueError(
            f"intermediate_size must be a positive int, got {intermediate_size!r}"
        )
    return (
        2 * int(intermediate_size)
        if activation in FUSED_ACT_NVFP4_GATED_ACTIVATIONS
        else int(intermediate_size)
    )


def fused_act_nvfp4_supported(
    *,
    m: int,
    intermediate_size: int,
    activation: str = "silu_and_mul",
    w13_layout: str = "w31",
    scale_layout: str = "swizzled_128x4",
    dynamic_global_scale: bool = False,
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> bool:
    """Return True iff the fused activation + NVFP4 configuration is supported."""
    if not _is_valid_int(m) or m < 1 or m > FUSED_ACT_NVFP4_MAX_M:
        return False
    try:
        _validate_fused_act_params(
            intermediate_size=intermediate_size,
            activation=activation,
            w13_layout=w13_layout,
            scale_layout=scale_layout,
            dynamic_global_scale=dynamic_global_scale,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    except (TypeError, ValueError):
        return False
    return True


def fused_act_nvfp4_scale_shape(
    m: int,
    intermediate_size: int,
    *,
    scale_layout: str = "swizzled_128x4",
) -> tuple[int, int]:
    """Return required 2D UE4M3 scale tensor shape for ``(m, intermediate_size)``."""
    if not _is_valid_int(m) or m < 0 or m > FUSED_ACT_NVFP4_MAX_M:
        raise ValueError(f"m must be an int in [0, {FUSED_ACT_NVFP4_MAX_M}], got {m!r}")
    if (
        not _is_valid_int(intermediate_size)
        or intermediate_size < FUSED_ACT_NVFP4_MIN_I
        or intermediate_size > FUSED_ACT_NVFP4_MAX_I_STATIC
        or intermediate_size % 64 != 0
    ):
        raise ValueError(
            f"intermediate_size must be in [{FUSED_ACT_NVFP4_MIN_I}, "
            f"{FUSED_ACT_NVFP4_MAX_I_STATIC}] and divisible by 64, got {intermediate_size!r}"
        )
    if scale_layout == "swizzled_128x4":
        rows = 0 if m == 0 else align_up(m, 128)
        return (rows, intermediate_size // 16)
    if scale_layout == "linear":
        return (m, intermediate_size // 16)
    raise ValueError(
        f"scale_layout must be one of {FUSED_ACT_NVFP4_SCALE_LAYOUTS}, got {scale_layout!r}"
    )


@cute.jit
def _quantize_block_fp4_fast_safe(
    values: cute.Tensor,
    max_abs: Float32,
    global_scale_val: Float32,
) -> tuple[Uint64, Uint8]:
    """Overflow-safe fast FP4 block quantization.

    Forms ``(values[i] * global_scale_val) * inv_quantized_scale`` instead of
    ``values[i] * (global_scale_val * inv_quantized_scale)``, preventing
    intermediate FP32 overflow when ``global_scale_val`` is near ``FLT_MAX``
    and the E4M3 block scale is ``< 1`` (for example ``gs=2^127, sf=7/16``).
    """
    scale_byte = Uint8(0)
    packed64 = Uint64(0)
    if global_scale_val != Float32(0.0):
        fp4_max_rcp = rcp_approx_ftz(Float32(FLOAT4_E2M1_MAX))
        scale_float = (max_abs * global_scale_val) * fp4_max_rcp
        scale_float = fmin_f32(scale_float, Float32(FLOAT8_E4M3_MAX))
        scale_u32 = cvt_f32_to_e4m3(scale_float)
        scale_byte = Uint8(scale_u32 & Uint32(0xFF))
        inv_quantized_scale = fp8_e4m3_to_f32_and_rcp(scale_u32)
        if inv_quantized_scale != Float32(0.0):
            q = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                q[i] = (values[i] * global_scale_val) * inv_quantized_scale
            packed_lo = cvt_e2m1x8_f32(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7])
            packed_hi = cvt_e2m1x8_f32(
                q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]
            )
            packed64 = (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)
    return packed64, scale_byte


class FusedActNvfp4Kernel:
    """Single-launch SM120 CuTe-DSL Fused Activation + NVFP4 quantization kernel."""

    def __init__(
        self,
        *,
        intermediate_size: int,
        activation: str = "silu_and_mul",
        w13_layout: str = "w31",
        scale_layout: str = "swizzled_128x4",
        emit_act: bool = False,
        dynamic_global_scale: bool = False,
        per_row_global_scale: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
        max_m: int | None = None,
    ):
        if max_m is not None and (
            not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_ACT_NVFP4_MAX_M
        ):
            raise ValueError(
                f"Fused Act NVFP4 requires 1 <= max_m <= {FUSED_ACT_NVFP4_MAX_M}, "
                f"got {max_m!r}"
            )
        act, eff_layout, _, _, _ = _validate_fused_act_params(
            intermediate_size=intermediate_size,
            activation=activation,
            w13_layout=w13_layout,
            scale_layout=scale_layout,
            dynamic_global_scale=dynamic_global_scale,
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
        )
        self.intermediate_size = int(intermediate_size)
        self.i_blocks = self.intermediate_size // 16
        self.num_i_groups = self.intermediate_size // 64
        # Fixed 256-thread (8-warp) CTA matches the 8-warp dynamic-gs reduction
        # and parallel 4-byte swizzled scale zero-padding loop.
        self.threads = FUSED_ACT_NVFP4_THREADS
        self.warps = FUSED_ACT_NVFP4_WARPS
        self.chunks = (self.i_blocks + self.threads - 1) // self.threads

        self.activation = act
        self.is_gated = act in FUSED_ACT_NVFP4_GATED_ACTIVATIONS
        self.w13_layout = eff_layout
        # Repo-wide b12x convention: "w31" ("gate_up") = [gate, up], "w13" ("up_gate") = [up, gate].
        self.gate_first = eff_layout == "w31"
        self.input_width = (
            2 * self.intermediate_size if self.is_gated else self.intermediate_size
        )

        self.scale_layout = str(scale_layout)
        self.is_swizzled = self.scale_layout == "swizzled_128x4"
        self.emit_act = bool(emit_act)
        self.dynamic_global_scale = bool(dynamic_global_scale)
        self.per_row_global_scale = bool(per_row_global_scale)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)

        # Static global_scale streams directly in registers with 0 bytes SMEM.
        # Dynamic global_scale uses 48 B dynamic SMEM for I <= 4096 (register-resident)
        # and stages the post-activation FP32 row in SMEM for 4096 < I <= 8192.
        self.use_smem_row = self.dynamic_global_scale and (self.chunks > 1)

    def smem_bytes(self) -> int:
        """Return dynamic shared memory footprint in bytes (0 B..32,816 B, <= 48 KiB)."""
        if not self.dynamic_global_scale:
            return 0
        base = 8 * 4 + 4 * 4  # red[8] + scalar[4] (padded to 16B)
        return base + (self.intermediate_size * 4 if self.use_smem_row else 0)

    def _smem_cls(self):
        class S:
            pass

        ann = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "scalar": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
        }
        if self.use_smem_row:
            ann["row"] = cute.struct.Align[
                cute.struct.MemRange[Float32, self.intermediate_size], 16
            ]
        S.__annotations__ = ann
        return cute.struct(S)

    @cute.jit
    def _store_bf16_16(self, dst_addr: Int64, vals) -> None:
        p0 = pack_f32x2_to_bf16x2(vals[0], vals[1])
        p1 = pack_f32x2_to_bf16x2(vals[2], vals[3])
        p2 = pack_f32x2_to_bf16x2(vals[4], vals[5])
        p3 = pack_f32x2_to_bf16x2(vals[6], vals[7])
        p4 = pack_f32x2_to_bf16x2(vals[8], vals[9])
        p5 = pack_f32x2_to_bf16x2(vals[10], vals[11])
        p6 = pack_f32x2_to_bf16x2(vals[12], vals[13])
        p7 = pack_f32x2_to_bf16x2(vals[14], vals[15])
        st_global_v4_u32(dst_addr, p0, p1, p2, p3)
        st_global_v4_u32(dst_addr + Int64(16), p4, p5, p6, p7)

    @cute.jit
    def _scale_byte_addr(self, sf_base: Int64, row: Int64, i_blk: Int32) -> Int64:
        if cutlass.const_expr(self.is_swizzled):
            row_tile = row >> Int64(7)
            row_in_128 = Int32(row & Int64(127))
            quarter = row_in_128 >> Int32(5)
            lane32 = row_in_128 & Int32(31)
            k_group = i_blk >> Int32(2)
            k_in_4 = i_blk & Int32(3)
            return (
                sf_base
                + row_tile * Int64(self.num_i_groups * 512)
                + Int64(k_group) * Int64(512)
                + Int64(lane32 * Int32(16) + quarter * Int32(4) + k_in_4)
            )
        else:
            return sf_base + row * Int64(self.i_blocks) + Int64(i_blk)

    @cute.jit
    def _cta_reduce_max_lane0(self, val: Float32, tid: Int32, smem_red) -> Float32:
        """CTA max reduction; return value is valid on warp 0 / thread 0 only."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        m = val
        m = fmax_f32(m, Float32(cute.arch.shuffle_sync_bfly(m, offset=16)))
        m = fmax_f32(m, Float32(cute.arch.shuffle_sync_bfly(m, offset=8)))
        m = fmax_f32(m, Float32(cute.arch.shuffle_sync_bfly(m, offset=4)))
        m = fmax_f32(m, Float32(cute.arch.shuffle_sync_bfly(m, offset=2)))
        m = fmax_f32(m, Float32(cute.arch.shuffle_sync_bfly(m, offset=1)))
        if lane == Int32(0):
            smem_red[warp] = m
        cute.arch.sync_threads()
        total = Float32(0.0)
        if warp == Int32(0):
            w_val = smem_red[lane] if lane < Int32(8) else Float32(0.0)
            w_val = fmax_f32(
                w_val, Float32(cute.arch.shuffle_sync_bfly(w_val, offset=4))
            )
            w_val = fmax_f32(
                w_val, Float32(cute.arch.shuffle_sync_bfly(w_val, offset=2))
            )
            w_val = fmax_f32(
                w_val, Float32(cute.arch.shuffle_sync_bfly(w_val, offset=1))
            )
            total = w_val
        return total

    @cute.jit
    def _sigmoid_f32(self, z: Float32) -> Float32:
        # Branchless 1 / (1 + exp(-z)) matches PyTorch torch.sigmoid(z) across
        # all finite values, +/-Inf, and NaN without Inf/Inf cancellation.
        return div_rn_f32(
            Float32(1.0), Float32(1.0) + cute.math.exp(-z, fastmath=self.fast_math)
        )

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
            # Exact 0.5 * g * (1 + tanh(inner)) evaluation order matching PyTorch
            # F.gelu(g, approximate='tanh') (including exact 0.0 at g=-6 where
            # FP32 tanh(inner) rounds to -1.0) while avoiding g^3 overflow for |g| >= 10.
            act_g = g
            if g == g:
                if g >= Float32(10.0):
                    act_g = g
                elif g <= Float32(-10.0):
                    # 0.5 * g * 0.0 yields -0.0 for finite g <= -10 (matching
                    # PyTorch F.gelu(g, approximate='tanh')) and NaN for -Inf.
                    act_g = Float32(0.5) * g * Float32(0.0)
                else:
                    inner = Float32(GEGLU_SQRT_2_OVER_PI) * (
                        g + Float32(GEGLU_CUBIC_COEFF) * g * g * g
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
            # relu2 (ungated)
            out = g
            if g == g:
                r = fmax_f32(g, Float32(0.0))
                out = r * r
            return out

    @cute.jit
    def _compute_block_16(
        self,
        gate_addr: Int64,
        up_addr: Int64,
        swiglu_limit: Float32,
        swiglu_alpha: Float32,
        swiglu_beta: Float32,
        y_vals,
    ) -> Float32:
        g0, g1, g2, g3 = ld_global_v4_u32(gate_addr)
        g4, g5, g6, g7 = ld_global_v4_u32(gate_addr + Int64(16))
        gs_vec = (g0, g1, g2, g3, g4, g5, g6, g7)
        blk_amax = Float32(0.0)
        if cutlass.const_expr(self.is_gated):
            u0, u1, u2, u3 = ld_global_v4_u32(up_addr)
            u4, u5, u6, u7 = ld_global_v4_u32(up_addr + Int64(16))
            us_vec = (u0, u1, u2, u3, u4, u5, u6, u7)
            for i in cutlass.range_constexpr(8):
                vg0, vg1 = bfloat2_to_float2_scaled(gs_vec[i], Float32(1.0))
                vu0, vu1 = bfloat2_to_float2_scaled(us_vec[i], Float32(1.0))
                yv0 = Float32(
                    BFloat16(
                        self._eval_act(
                            vg0, vu0, swiglu_limit, swiglu_alpha, swiglu_beta
                        )
                    )
                )
                yv1 = Float32(
                    BFloat16(
                        self._eval_act(
                            vg1, vu1, swiglu_limit, swiglu_alpha, swiglu_beta
                        )
                    )
                )
                y_vals[2 * i] = yv0
                y_vals[2 * i + 1] = yv1
                ay0 = fabs_f32(yv0)
                if ay0 <= Float32(_FLT_MAX_F32):
                    blk_amax = fmax_f32(blk_amax, ay0)
                else:
                    blk_amax = Float32(Float32.inf)
                ay1 = fabs_f32(yv1)
                if ay1 <= Float32(_FLT_MAX_F32):
                    blk_amax = fmax_f32(blk_amax, ay1)
                else:
                    blk_amax = Float32(Float32.inf)
        else:
            for i in cutlass.range_constexpr(8):
                vg0, vg1 = bfloat2_to_float2_scaled(gs_vec[i], Float32(1.0))
                yv0 = Float32(
                    BFloat16(
                        self._eval_act(
                            vg0, Float32(0.0), swiglu_limit, swiglu_alpha, swiglu_beta
                        )
                    )
                )
                yv1 = Float32(
                    BFloat16(
                        self._eval_act(
                            vg1, Float32(0.0), swiglu_limit, swiglu_alpha, swiglu_beta
                        )
                    )
                )
                y_vals[2 * i] = yv0
                y_vals[2 * i + 1] = yv1
                ay0 = fabs_f32(yv0)
                if ay0 <= Float32(_FLT_MAX_F32):
                    blk_amax = fmax_f32(blk_amax, ay0)
                else:
                    blk_amax = Float32(Float32.inf)
                ay1 = fabs_f32(yv1)
                if ay1 <= Float32(_FLT_MAX_F32):
                    blk_amax = fmax_f32(blk_amax, ay1)
                else:
                    blk_amax = Float32(Float32.inf)
        return blk_amax

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Pointer,
        global_scale_in: cute.Pointer,
        global_scale_out: cute.Pointer,
        act_out_bf16: cute.Pointer,
        fp4_out_u8: cute.Pointer,
        scale_out_u8: cute.Pointer,
        swiglu_limit: Float32,
        swiglu_alpha: Float32,
        swiglu_beta: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        runtime_grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16,
            global_scale_in,
            global_scale_out,
            act_out_bf16,
            fp4_out_u8,
            scale_out_u8,
            swiglu_limit,
            swiglu_alpha,
            swiglu_beta,
            runtime_m,
            runtime_rows_padded,
            runtime_grid_ctas,
        ).launch(
            grid=(runtime_grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes(),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Pointer,
        global_scale_in: cute.Pointer,
        global_scale_out: cute.Pointer,
        act_out_bf16: cute.Pointer,
        fp4_out_u8: cute.Pointer,
        scale_out_u8: cute.Pointer,
        swiglu_limit: Float32,
        swiglu_alpha: Float32,
        swiglu_beta: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        runtime_grid_ctas: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid = Int32(cute.arch.thread_idx()[0])
        bid = Int32(cute.arch.block_idx()[0])

        if cutlass.const_expr(self.dynamic_global_scale):
            smem = cutlass.utils.SmemAllocator()
            st = smem.allocate(self._smem_cls())
            smem_red = st.red.get_tensor(cute.make_layout((8,)))
            smem_scalar = st.scalar.get_tensor(cute.make_layout((4,)))
            if cutlass.const_expr(self.use_smem_row):
                smem_row = st.row.get_tensor(
                    cute.make_layout((self.intermediate_size,))
                )

        x_root = Int64(x_bf16.toint())
        gs_in_t = _flat(global_scale_in)
        gs_out_root = Int64(global_scale_out.toint())
        act_out_root = Int64(act_out_bf16.toint())
        fp4_root = Int64(fp4_out_u8.toint())
        sf_root = Int64(scale_out_u8.toint())

        half_bytes = Int64(self.intermediate_size) * Int64(2)

        row = Int64(bid)
        rows_bound = Int64(runtime_rows_padded)
        m_bound = Int64(runtime_m)
        row_stride = Int64(runtime_grid_ctas)
        while row < rows_bound:
            if row < m_bound:
                x_row = x_root + row * Int64(self.input_width) * Int64(2)
                gate_row = (
                    x_row
                    if cutlass.const_expr((not self.is_gated) or self.gate_first)
                    else x_row + half_bytes
                )
                up_row = (
                    x_row + half_bytes
                    if cutlass.const_expr(self.is_gated and self.gate_first)
                    else x_row
                )
                act_out_row = act_out_root + row * Int64(
                    self.intermediate_size
                ) * Int64(2)
                fp4_row = fp4_root + row * Int64(self.intermediate_size // 2)

                if cutlass.const_expr(not self.dynamic_global_scale):
                    # Zero-SMEM pure register-streaming path for arbitrary I <= 32768.
                    gs_idx = (
                        Int32(row)
                        if cutlass.const_expr(self.per_row_global_scale)
                        else Int32(0)
                    )
                    gs = Float32(gs_in_t[gs_idx])
                    for ch in cutlass.range_constexpr(self.chunks):
                        i_blk = Int32(ch * self.threads) + tid
                        if i_blk < Int32(self.i_blocks):
                            blk_off = Int64(i_blk * Int32(16)) * Int64(2)
                            y_vals = cute.make_rmem_tensor((16,), Float32)
                            blk_amax = self._compute_block_16(
                                gate_row + blk_off,
                                up_row + blk_off,
                                swiglu_limit,
                                swiglu_alpha,
                                swiglu_beta,
                                y_vals,
                            )
                            if cutlass.const_expr(self.emit_act):
                                self._store_bf16_16(act_out_row + blk_off, y_vals)
                            packed64 = Uint64(0)
                            scale_b = Uint8(0)
                            if blk_amax <= Float32(_FLT_MAX_F32):
                                if cutlass.const_expr(self.fast_math):
                                    packed64, scale_b = _quantize_block_fp4_fast_safe(
                                        y_vals, blk_amax, gs
                                    )
                                else:
                                    packed64, scale_b = quantize_block_fp4(
                                        y_vals, blk_amax, gs
                                    )
                            st_global_u64(fp4_row + Int64(i_blk) * Int64(8), packed64)
                            st_global_u8(
                                self._scale_byte_addr(sf_root, row, i_blk), scale_b
                            )
                elif cutlass.const_expr(not self.use_smem_row):
                    # Dynamic global_scale register-resident path (64 <= I <= 4096).
                    y_vals = cute.make_rmem_tensor((16,), Float32)
                    blk_amax = Float32(0.0)
                    if tid < Int32(self.i_blocks):
                        blk_off = Int64(tid * Int32(16)) * Int64(2)
                        blk_amax = self._compute_block_16(
                            gate_row + blk_off,
                            up_row + blk_off,
                            swiglu_limit,
                            swiglu_alpha,
                            swiglu_beta,
                            y_vals,
                        )
                        if cutlass.const_expr(self.emit_act):
                            self._store_bf16_16(act_out_row + blk_off, y_vals)

                    row_amax = self._cta_reduce_max_lane0(blk_amax, tid, smem_red)
                    if tid == Int32(0):
                        dyn_gs = Float32(1.0)
                        if row_amax > Float32(0.0):
                            if row_amax <= Float32(_FLT_MAX_F32):
                                cand = div_rn_f32(Float32(_NVFP4_MAX_PRODUCT), row_amax)
                                if cand <= Float32(_FLT_MAX_F32):
                                    dyn_gs = cand
                        st_global_f32(gs_out_root + row * Int64(4), dyn_gs)
                        smem_scalar[0] = dyn_gs
                    cute.arch.sync_threads()
                    gs = smem_scalar[0]

                    if tid < Int32(self.i_blocks):
                        packed64 = Uint64(0)
                        scale_b = Uint8(0)
                        if blk_amax <= Float32(_FLT_MAX_F32):
                            if cutlass.const_expr(self.fast_math):
                                packed64, scale_b = _quantize_block_fp4_fast_safe(
                                    y_vals, blk_amax, gs
                                )
                            else:
                                packed64, scale_b = quantize_block_fp4(
                                    y_vals, blk_amax, gs
                                )
                        st_global_u64(fp4_row + Int64(tid) * Int64(8), packed64)
                        st_global_u8(self._scale_byte_addr(sf_root, row, tid), scale_b)
                    # Synchronize before reusing SMEM on the next grid-strided row.
                    cute.arch.sync_threads()
                else:
                    # Dynamic global_scale SMEM-staged path (4096 < I <= 8192).
                    local_amax = Float32(0.0)
                    for ch in cutlass.range_constexpr(self.chunks):
                        i_blk = Int32(ch * self.threads) + tid
                        if i_blk < Int32(self.i_blocks):
                            blk_off = Int64(i_blk * Int32(16)) * Int64(2)
                            y_vals = cute.make_rmem_tensor((16,), Float32)
                            blk_amax = self._compute_block_16(
                                gate_row + blk_off,
                                up_row + blk_off,
                                swiglu_limit,
                                swiglu_alpha,
                                swiglu_beta,
                                y_vals,
                            )
                            local_amax = fmax_f32(local_amax, blk_amax)
                            if cutlass.const_expr(self.emit_act):
                                self._store_bf16_16(act_out_row + blk_off, y_vals)
                            sm_base = i_blk * Int32(16)
                            for i in cutlass.range_constexpr(16):
                                smem_row[sm_base + Int32(i)] = y_vals[i]

                    row_amax = self._cta_reduce_max_lane0(local_amax, tid, smem_red)
                    if tid == Int32(0):
                        dyn_gs = Float32(1.0)
                        if row_amax > Float32(0.0):
                            if row_amax <= Float32(_FLT_MAX_F32):
                                cand = div_rn_f32(Float32(_NVFP4_MAX_PRODUCT), row_amax)
                                if cand <= Float32(_FLT_MAX_F32):
                                    dyn_gs = cand
                        st_global_f32(gs_out_root + row * Int64(4), dyn_gs)
                        smem_scalar[0] = dyn_gs
                    cute.arch.sync_threads()
                    gs = smem_scalar[0]

                    for ch in cutlass.range_constexpr(self.chunks):
                        i_blk = Int32(ch * self.threads) + tid
                        if i_blk < Int32(self.i_blocks):
                            y_vals = cute.make_rmem_tensor((16,), Float32)
                            blk_amax = Float32(0.0)
                            sm_base = i_blk * Int32(16)
                            for i in cutlass.range_constexpr(16):
                                yv = smem_row[sm_base + Int32(i)]
                                y_vals[i] = yv
                                ay = fabs_f32(yv)
                                if ay <= Float32(_FLT_MAX_F32):
                                    blk_amax = fmax_f32(blk_amax, ay)
                                else:
                                    blk_amax = Float32(Float32.inf)
                            packed64 = Uint64(0)
                            scale_b = Uint8(0)
                            if blk_amax <= Float32(_FLT_MAX_F32):
                                if cutlass.const_expr(self.fast_math):
                                    packed64, scale_b = _quantize_block_fp4_fast_safe(
                                        y_vals, blk_amax, gs
                                    )
                                else:
                                    packed64, scale_b = quantize_block_fp4(
                                        y_vals, blk_amax, gs
                                    )
                            st_global_u64(fp4_row + Int64(i_blk) * Int64(8), packed64)
                            st_global_u8(
                                self._scale_byte_addr(sf_root, row, i_blk), scale_b
                            )
                    # Synchronize before reusing SMEM on the next grid-strided row.
                    cute.arch.sync_threads()
            else:
                # Zero padding row in swizzled_128x4 scale storage (4 bytes per i_group).
                if cutlass.const_expr(self.is_swizzled):
                    row_tile = row >> Int64(7)
                    row_in_128 = Int32(row & Int64(127))
                    quarter = row_in_128 >> Int32(5)
                    lane32 = row_in_128 & Int32(31)
                    tile_base = (
                        sf_root
                        + row_tile * Int64(self.num_i_groups * 512)
                        + Int64(lane32 * Int32(16) + quarter * Int32(4))
                    )
                    g = tid
                    while g < Int32(self.num_i_groups):
                        st_global_u32(tile_base + Int64(g) * Int64(512), Uint32(0))
                        g = g + Int32(self.threads)
            row = row + row_stride

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def _restore_fused_act_nvfp4_bundle(
    kernels: tuple[object],
    metadata: dict[str, object],
) -> "_FusedActNvfp4Bundle":
    return _FusedActNvfp4Bundle(
        kernels,
        max_m=int(metadata["max_m"]),
        intermediate_size=int(metadata["intermediate_size"]),
        activation=str(metadata["activation"]),
        w13_layout=str(metadata["w13_layout"]),
        scale_layout=str(metadata["scale_layout"]),
        emit_act=bool(metadata["emit_act"]),
        dynamic_global_scale=bool(metadata["dynamic_global_scale"]),
        per_row_global_scale=bool(metadata["per_row_global_scale"]),
        fast_math=bool(metadata["fast_math"]),
        use_pdl=bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )


class _FusedActNvfp4Bundle:
    """Compiled kernel handle with metadata for fast validated launches."""

    def __init__(
        self,
        kernels: tuple[object],
        *,
        max_m: int,
        intermediate_size: int,
        activation: str,
        w13_layout: str,
        scale_layout: str,
        emit_act: bool,
        dynamic_global_scale: bool,
        per_row_global_scale: bool,
        fast_math: bool,
        use_pdl: bool,
        device_ordinal: int,
    ):
        self._kernels = kernels
        self.max_m = int(max_m)
        self.intermediate_size = int(intermediate_size)
        self.activation = str(activation)
        self.w13_layout = str(w13_layout)
        self.scale_layout = str(scale_layout)
        self.emit_act = bool(emit_act)
        self.dynamic_global_scale = bool(dynamic_global_scale)
        self.per_row_global_scale = bool(per_row_global_scale)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)
        self.device_ordinal = int(device_ordinal)
        attach_programs(self, *self._kernels)

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels

    def __reduce_ex__(self, protocol):
        return (
            _restore_fused_act_nvfp4_bundle,
            (
                self._kernels,
                {
                    "max_m": self.max_m,
                    "intermediate_size": self.intermediate_size,
                    "activation": self.activation,
                    "w13_layout": self.w13_layout,
                    "scale_layout": self.scale_layout,
                    "emit_act": self.emit_act,
                    "dynamic_global_scale": self.dynamic_global_scale,
                    "per_row_global_scale": self.per_row_global_scale,
                    "fast_math": self.fast_math,
                    "use_pdl": self.use_pdl,
                    "device_ordinal": self.device_ordinal,
                },
            ),
        )


def _tensor_byte_range(t: torch.Tensor) -> tuple[int, int]:
    start = int(t.data_ptr())
    nbytes = int(t.numel()) * int(t.element_size())
    return start, start + nbytes


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < a[1] and b[0] < b[1] and a[0] < b[1] and b[0] < a[1]


def _ptr_gmem(t: torch.Tensor, ctype=Uint8, *, align: int = 16):
    return make_ptr(
        ctype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
    )


def compile_fused_act_nvfp4(
    *,
    max_m: int,
    intermediate_size: int,
    activation: str = "silu_and_mul",
    w13_layout: str = "w31",
    scale_layout: str = "swizzled_128x4",
    emit_act: bool = False,
    dynamic_global_scale: bool = False,
    per_row_global_scale: bool = False,
    fast_math: bool = False,
    use_pdl: bool = True,
    device_ordinal: int | None = None,
) -> _FusedActNvfp4Bundle:
    """Compile and cache a ``FusedActNvfp4Kernel`` specialization.

    Compiled executables are cached in ``_EXEC_CACHE`` independent of ``max_m``
    because grid size is passed dynamically at launch time.
    """
    if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_ACT_NVFP4_MAX_M:
        raise ValueError(
            f"Fused Act NVFP4 requires 1 <= max_m <= {FUSED_ACT_NVFP4_MAX_M}, got {max_m!r}"
        )
    if dynamic_global_scale and per_row_global_scale:
        raise ValueError(
            "Fused Act NVFP4 cannot enable both dynamic_global_scale and per_row_global_scale"
        )
    act, eff_layout, _, _, _ = _validate_fused_act_params(
        intermediate_size=intermediate_size,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        dynamic_global_scale=dynamic_global_scale,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
    )

    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_act_nvfp4 requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)

    exec_key = (
        int(intermediate_size),
        act,
        eff_layout,
        str(scale_layout),
        bool(emit_act),
        bool(dynamic_global_scale),
        bool(per_row_global_scale),
        bool(fast_math),
        bool(use_pdl),
        device_ordinal,
    )
    cache_key = (int(max_m), *exec_key)

    def _record_and_retain(bundle: _FusedActNvfp4Bundle) -> _FusedActNvfp4Bundle:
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
            kernel = FusedActNvfp4Kernel(
                intermediate_size=intermediate_size,
                activation=act,
                w13_layout=eff_layout,
                scale_layout=scale_layout,
                emit_act=emit_act,
                dynamic_global_scale=dynamic_global_scale,
                per_row_global_scale=per_row_global_scale,
                fast_math=fast_math,
                use_pdl=use_pdl,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=exec_key
            )

            gmem = cute.AddressSpace.gmem
            p_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
            p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
            p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)

            spec_key = (
                kernel.intermediate_size,
                kernel.activation,
                kernel.w13_layout,
                kernel.scale_layout,
                kernel.emit_act,
                kernel.dynamic_global_scale,
                kernel.per_row_global_scale,
                kernel.fast_math,
                kernel.use_pdl,
            )
            compile_spec = KernelCompileSpec.from_key(
                "quantization.fused_act_nvfp4",
                2,
                spec_key,
                labels=(
                    "intermediate_size",
                    "activation",
                    "w13_layout",
                    "scale_layout",
                    "emit_act",
                    "dynamic_global_scale",
                    "per_row_global_scale",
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
                compile_stream = (
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0)
                )
                c_kernel = b12x_compile(
                    kernel,
                    p_bf16,
                    p_f32,
                    p_f32,
                    p_bf16,
                    p_u8,
                    p_u8,
                    Float32(SWIGLUOAI_DEFAULT_LIMIT),
                    Float32(SWIGLUOAI_DEFAULT_ALPHA),
                    Float32(SWIGLUOAI_DEFAULT_BETA),
                    Int32(1),
                    Int32(128 if kernel.is_swizzled else 1),
                    Int32(128 if kernel.is_swizzled else 1),
                    compile_stream,
                    compile_spec=compile_spec,
                )
            _EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedActNvfp4Bundle(
            (c_kernel,),
            max_m=max_m,
            intermediate_size=intermediate_size,
            activation=act,
            w13_layout=eff_layout,
            scale_layout=scale_layout,
            emit_act=emit_act,
            dynamic_global_scale=dynamic_global_scale,
            per_row_global_scale=per_row_global_scale,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=device_ordinal,
        )
        _KERNEL_CACHE[cache_key] = bundle
        return _record_and_retain(bundle)


def _validate_2d_cuda_tensor(
    t: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype | tuple[torch.dtype, ...],
    shape: tuple[int, int],
    device: torch.device,
    align: int = 16,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    if t.dtype not in dtypes:
        raise TypeError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if t.device != device:
        raise ValueError(f"{name} must reside on {device}, got {t.device}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
    if t.numel() > 0 and (t.data_ptr() % align) != 0:
        raise ValueError(f"{name} data_ptr must be {align}-byte aligned")


def launch_fused_act_nvfp4(
    *,
    x: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    activation: str = "silu_and_mul",
    w13_layout: str = "w31",
    global_scale: torch.Tensor | None = None,
    global_scale_out: torch.Tensor | None = None,
    act_out: torch.Tensor | None = None,
    scale_layout: str = "swizzled_128x4",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    fast_math: bool = False,
    use_pdl: bool = True,
    max_m: int | None = None,
    compiled: _FusedActNvfp4Bundle | None = None,
) -> None:
    """Launch ``FusedActNvfp4Kernel`` with strict contract and aliasing validation.

    Notes
    -----
    - ``w13_layout`` defaults to ``"w31"`` (``[gate, up]``; alias ``"gate_up"``),
      matching the gated-FFN convention used across this module's tests and
      benchmarks. Unlike ``b12x.moe._shared.kernels.activations.normalize_w13_layout_for_activation``,
      explicit ``w13_layout="w13"`` (``[up, gate]``; alias ``"up_gate"``) is
      honored for all gated activations including ``"swigluoai"``.
    - Passing ``max_m=None`` sets ``plan_m = x.shape[0]``, which reuses the
      compiled executable from ``_EXEC_CACHE`` across ``M`` but creates one
      ``_KERNEL_CACHE`` bundle wrapper per distinct ``M``. Varying-``M`` or
      CUDA-graph callers should pass a shared ``max_m`` capacity (or a
      precompiled ``compiled`` bundle) to avoid extra bundle entries.
    """
    for name, tensor in (
        ("x", x),
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
        ("act_out", act_out),
        ("global_scale", global_scale),
        ("global_scale_out", global_scale_out),
    ):
        if isinstance(tensor, torch.Tensor) and (tensor.is_neg() or tensor.is_conj()):
            raise ValueError(
                f"{name} must not have a PyTorch negative or conjugate view bit"
            )
    if not isinstance(x, torch.Tensor) or x.dim() != 2:
        raise ValueError("x must be a 2D BF16 tensor [M, width]")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"x must have dtype bfloat16, got {x.dtype}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    m, x_width = int(x.shape[0]), int(x.shape[1])
    device = x.device
    if m > FUSED_ACT_NVFP4_MAX_M:
        raise ValueError(
            f"Fused Act NVFP4 m must be <= {FUSED_ACT_NVFP4_MAX_M}, got {m}"
        )

    is_gated = activation in FUSED_ACT_NVFP4_GATED_ACTIVATIONS
    if is_gated:
        if x_width % 2 != 0:
            raise ValueError(
                f"Gated activation {activation!r} requires even x width (2*I), got {x_width}"
            )
        inter = x_width // 2
    else:
        inter = x_width

    dynamic_gs = global_scale_out is not None
    if dynamic_gs and global_scale is not None:
        raise ValueError(
            "Pass either global_scale (static) or global_scale_out (dynamic), not both"
        )
    if (not dynamic_gs) and global_scale is None:
        raise ValueError("Must provide either global_scale or global_scale_out")

    act, eff_layout, lim_f, alpha_f, beta_f = _validate_fused_act_params(
        intermediate_size=inter,
        activation=activation,
        w13_layout=w13_layout,
        scale_layout=scale_layout,
        dynamic_global_scale=dynamic_gs,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )

    if m > 0 and (x.data_ptr() % 16) != 0:
        raise ValueError("x data_ptr must be 16-byte aligned")

    emit_act = act_out is not None
    if act_out is not None:
        _validate_2d_cuda_tensor(
            act_out,
            name="act_out",
            dtype=torch.bfloat16,
            shape=(m, inter),
            device=device,
            align=16,
        )

    _validate_2d_cuda_tensor(
        fp4_out,
        name="fp4_out",
        dtype=torch.uint8,
        shape=(m, inter // 2),
        device=device,
        align=16,
    )

    exp_sf_shape = fused_act_nvfp4_scale_shape(m, inter, scale_layout=scale_layout)
    _validate_2d_cuda_tensor(
        scale_out,
        name="scale_out",
        dtype=(torch.uint8, torch.float8_e4m3fn),
        shape=exp_sf_shape,
        device=device,
        align=16,
    )

    if compiled is not None and not isinstance(compiled, _FusedActNvfp4Bundle):
        raise TypeError(
            f"compiled must be a bundle from compile_fused_act_nvfp4, got {type(compiled).__name__}"
        )
    if max_m is not None:
        if (
            not _is_valid_int(max_m)
            or max_m < max(m, 1)
            or max_m > FUSED_ACT_NVFP4_MAX_M
        ):
            raise ValueError(
                f"max_m must be an int in [{max(m, 1)}, {FUSED_ACT_NVFP4_MAX_M}], got {max_m!r}"
            )
        if compiled is not None and int(max_m) != compiled.max_m:
            raise ValueError(
                f"explicit max_m={max_m} does not match compiled.max_m={compiled.max_m}"
            )

    per_row_gs = False
    if dynamic_gs:
        assert global_scale_out is not None
        if (
            not isinstance(global_scale_out, torch.Tensor)
            or global_scale_out.dtype != torch.float32
            or global_scale_out.device != device
            or not global_scale_out.is_contiguous()
            or tuple(global_scale_out.shape) != (m,)
        ):
            raise ValueError(
                f"global_scale_out must be contiguous float32 tensor of shape ({m},) on {device}"
            )
        if m > 0 and (global_scale_out.data_ptr() % 4) != 0:
            raise ValueError("global_scale_out data_ptr must be 4-byte aligned")
    else:
        assert global_scale is not None
        if (
            not isinstance(global_scale, torch.Tensor)
            or global_scale.dtype != torch.float32
            or global_scale.device != device
            or not global_scale.is_contiguous()
        ):
            raise ValueError(
                f"global_scale must be a contiguous float32 tensor on {device}"
            )
        if global_scale.dim() == 1 and int(global_scale.shape[0]) == 1:
            per_row_gs = (
                bool(compiled.per_row_global_scale)
                if (compiled is not None and m == 1)
                else False
            )
        elif global_scale.dim() == 0:
            per_row_gs = False
        elif global_scale.dim() == 1 and int(global_scale.shape[0]) == m:
            per_row_gs = True
        else:
            raise ValueError(
                f"global_scale must have shape (), (1,), or ({m},), "
                f"got {tuple(global_scale.shape)}"
            )
        if global_scale.numel() > 0 and (global_scale.data_ptr() % 4) != 0:
            raise ValueError("global_scale data_ptr must be 4-byte aligned")

    # Destructive buffer aliasing checks.
    inputs_ro: list[tuple[str, torch.Tensor]] = [("x", x)]
    if global_scale is not None:
        inputs_ro.append(("global_scale", global_scale))
    outputs: list[tuple[str, torch.Tensor]] = [
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
    ]
    if act_out is not None:
        outputs.append(("act_out", act_out))
    if global_scale_out is not None:
        outputs.append(("global_scale_out", global_scale_out))

    for idx_a, (name_a, t_a) in enumerate(outputs):
        rng_a = _tensor_byte_range(t_a)
        for name_b, t_b in outputs[idx_a + 1 :]:
            if _ranges_overlap(rng_a, _tensor_byte_range(t_b)):
                raise ValueError(f"Output buffers {name_a} and {name_b} must not alias")
        for name_in, t_in in inputs_ro:
            if _ranges_overlap(rng_a, _tensor_byte_range(t_in)):
                raise ValueError(
                    f"Output buffer {name_a} must not alias input buffer {name_in}"
                )

    if compiled is not None:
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
            or compiled.dynamic_global_scale != dynamic_gs
            or compiled.per_row_global_scale != per_row_gs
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

    if m == 0:
        return

    if device.type != "cuda":
        raise ValueError(f"launch_fused_act_nvfp4 requires CUDA tensors, got {device}")

    dev_ord = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    if compiled is None:
        plan_m = m if max_m is None else int(max_m)
        if plan_m < m or plan_m > FUSED_ACT_NVFP4_MAX_M:
            raise ValueError(
                f"max_m={plan_m} must be in [{m}, {FUSED_ACT_NVFP4_MAX_M}]"
            )
        compiled = compile_fused_act_nvfp4(
            max_m=plan_m,
            intermediate_size=inter,
            activation=act,
            w13_layout=eff_layout,
            scale_layout=scale_layout,
            emit_act=emit_act,
            dynamic_global_scale=dynamic_gs,
            per_row_global_scale=per_row_gs,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

    # Dummy pointers for disabled optional arguments (never dereferenced).
    gs_in_src = global_scale if global_scale is not None else global_scale_out
    assert gs_in_src is not None
    gs_in_ptr = _ptr_gmem(gs_in_src, Float32, align=4)
    gs_out_ptr = (
        _ptr_gmem(global_scale_out, Float32, align=4)
        if global_scale_out is not None
        else gs_in_ptr
    )
    act_out_ptr = (
        _ptr_gmem(act_out, BFloat16) if act_out is not None else _ptr_gmem(x, BFloat16)
    )

    runtime_rows_padded = align_up(m, 128) if scale_layout == "swizzled_128x4" else m
    runtime_grid_ctas = min(runtime_rows_padded, FUSED_ACT_NVFP4_MAX_GRID_CTAS)
    c_kernel = compiled._kernels[0]

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(x, BFloat16),
                gs_in_ptr,
                gs_out_ptr,
                act_out_ptr,
                _ptr_gmem(fp4_out, Uint8),
                _ptr_gmem(scale_out, Uint8),
                Float32(lim_f),
                Float32(alpha_f),
                Float32(beta_f),
                Int32(m),
                Int32(runtime_rows_padded),
                Int32(runtime_grid_ctas),
                current_cuda_stream(),
            ),
        )
