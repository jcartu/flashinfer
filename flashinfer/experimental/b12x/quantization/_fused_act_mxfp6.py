# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused activation and MXFP6 E3M2 quantization.

Fuses gated (``silu_and_mul``, ``gelu_and_mul``) or ungated (``gelu_tanh``,
``relu2``) FP32 activations directly into OCP MXFP6 (``float6_e3m2fn``)
4-in-3-byte packed codes and per-32-element ``float8_e8m0fnu`` (UE8M0) block
scales in either ``"linear"`` or 128x4 MMA ``"swizzled"`` layout.

Matches shipping ``b12x.quantization.mxfp6`` and ``b12x._lib.fp6`` conventions:
  - FP6 E3M2 format: 1 sign bit, 3 exponent bits (bias 3), 2 mantissa bits,
    no Inf/NaN, max representable magnitude ``28.0`` (distinct from FP6 E2M3
    ``7.5``, FP8 E4M3 ``448.0``, and FP4 E2M1 ``6.0``).
  - Packed code layout: 4 consecutive 6-bit codes packed little-endian into
    3 bytes (``(3 * I) // 4`` bytes per row, 24 bytes per 32-element block).
  - Block-32 UE8M0 scale: exact ceil-log2 containment
    ``ceil(log2(amax / 28.0)) + 127`` clamped to ``[0, 255]`` with all-zero
    blocks encoded as ``ue8m0 == 0`` and zero packed codes.
  - Scale layout:
    - ``"linear"``: row-major ``(M, I // 32)`` ``uint8`` UE8M0 bytes.
    - ``"swizzled"``: 128x4 MMA block-scale layout matching
      ``b12x._lib.fp6.mxfp6_swizzled_scale_offset`` and
      ``b12x._lib.intrinsics.reference.swizzle_block_scale`` with shape
      ``(align_up(M, 128), align_up(I // 32, 4))`` (or flat 1D of equal size).
  - Gated layout (matching ``b12x`` ``normalize_w13_layout``):
    - ``"w13"``: ``[up, gate]`` -> ``act(x[:, I:]) * x[:, :I]``.
    - ``"w31"``: ``[gate, up]`` -> ``act(x[:, :I]) * x[:, I:]``.

Compilation is specialized only on static width/activation/layout/dtype/PDL/math
options; token count ``M`` and launch ``grid_x`` are dynamic runtime scalars so
a single compiled program serves every ``M``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
import torch

from b12x._lib.compile_plan import (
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
from b12x._lib.fp6 import (
    FLOAT6_E3M2_MAX,
    SF_VEC_SIZE_FP6,
    cvt_f32_to_e3m2x2,
    fp6_block_ue8m0_exact,
    mxfp6_swizzled_scale_offset,
    ue8m0_output_scale_exact,
)
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import f16x2_to_f32x2
from b12x._lib.intrinsics.math import (
    align_up,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    rcp_approx_ftz,
)
from b12x._lib.intrinsics.memory import (
    ld_global_u16,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u32,
    st_global_u64,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_num_sm
from b12x._lib.utils.fp6_geometry import mxfp6_packed_k_bytes
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

MXFP6_BLOCK_SIZE = SF_VEC_SIZE_FP6
MXFP6_E3M2_MAX = FLOAT6_E3M2_MAX
MXFP6_PACKED_BYTES_PER_BLOCK = 24
FUSED_ACT_MXFP6_COMPILE_ID = "quantization.fused_act_mxfp6"
FUSED_ACT_MXFP6_COMPILE_VERSION = 1
FUSED_ACT_MXFP6_THREADS = 128
FUSED_ACT_MXFP6_WARPS = FUSED_ACT_MXFP6_THREADS // 32
_MAX_GRID_CTAS_PER_SM = 8
_MAX_CUDA_DEVICE_ORDINAL = 127  # torch DeviceIndex is signed int8_t (< 128)
_INT32_MAX = (1 << 31) - 1

SUPPORTED_ACTIVATIONS = ("silu_and_mul", "gelu_and_mul", "gelu_tanh", "relu2")
GATED_ACTIVATIONS = ("silu_and_mul", "gelu_and_mul")
UNGATED_ACTIVATIONS = ("gelu_tanh", "relu2")
SUPPORTED_GATE_LAYOUTS = ("w13", "w31")
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled")
SUPPORTED_INPUT_DTYPES = (torch.bfloat16, torch.float16)

GELU_TANH_SQRT_2_OVER_PI = 0.7978845608028654
GELU_TANH_COEFF = 0.044715
GELU_TANH_SATURATION_BOUND = 10.5

_CUDA_ORDINAL_STR_RE = re.compile(r"\Acuda:(?:0|[1-9][0-9]{0,2})\Z")


def _require_strict_int(
    name: str, value: object, *, min_value: int = 1, max_value: int | None = None
) -> int:
    if type(value) is not int:
        raise TypeError(
            f"{name} must be an int (got {type(value).__name__}: {value!r})"
        )
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_strict_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(
            f"{name} must be a bool (got {type(value).__name__}: {value!r})"
        )
    return value


def _parse_cuda_device_ordinal(
    device: torch.device | str | int | None,
) -> tuple[bool, int | None]:
    """Parse a CUDA device specification without signed int8 wraparound.

    Returns ``(is_valid_cuda_spec, explicit_ordinal_or_none)``. Rejects bool,
    whitespace/newlines, leading zeros, digit-overflow strings, non-CUDA types,
    and ordinals outside ``[0, 127]`` before calling ``torch.device(...)``.
    """
    if device is None:
        return True, None
    if isinstance(device, bool):
        return False, None
    if type(device) is int:
        if 0 <= device <= _MAX_CUDA_DEVICE_ORDINAL:
            return True, device
        return False, None
    if isinstance(device, str):
        if "\n" in device or "\r" in device:
            return False, None
        if device == "cuda":
            return True, None
        if not _CUDA_ORDINAL_STR_RE.fullmatch(device):
            return False, None
        ordinal = int(device.split(":", 1)[1])
        if 0 <= ordinal <= _MAX_CUDA_DEVICE_ORDINAL:
            return True, ordinal
        return False, None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False, None
        if device.index is None:
            return True, None
        idx = int(device.index)
        if 0 <= idx <= _MAX_CUDA_DEVICE_ORDINAL:
            return True, idx
        return False, None
    return False, None


def _resolve_cuda_device(device: torch.device | str | int | None) -> torch.device:
    valid, ordinal = _parse_cuda_device_ordinal(device)
    if not valid:
        raise ValueError(
            f"CUDA device must be None, 'cuda', 'cuda:<0..{_MAX_CUDA_DEVICE_ORDINAL}>', "
            f"int in [0, {_MAX_CUDA_DEVICE_ORDINAL}], or CUDA torch.device; got {device!r}"
        )
    if ordinal is None:
        ordinal = int(torch.cuda.current_device())
        if not (0 <= ordinal <= _MAX_CUDA_DEVICE_ORDINAL):
            raise ValueError(
                f"Resolved CUDA device ordinal {ordinal} outside [0, {_MAX_CUDA_DEVICE_ORDINAL}]"
            )
    return torch.device("cuda", ordinal)


def _normalize_input_dtype(input_dtype: torch.dtype | str) -> tuple[torch.dtype, str]:
    if input_dtype is torch.bfloat16 or input_dtype == "bf16":
        return torch.bfloat16, "bf16"
    if input_dtype is torch.float16 or input_dtype == "fp16":
        return torch.float16, "fp16"
    raise ValueError(
        f"input_dtype must be torch.bfloat16/'bf16' or torch.float16/'fp16', got {input_dtype!r}"
    )


def _validate_common_options(
    *,
    activation: str,
    gate_layout: str,
    scale_layout: str,
    fast_math: bool,
) -> tuple[str, str, str, bool]:
    if type(activation) is not str or activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    if type(gate_layout) is not str or gate_layout not in SUPPORTED_GATE_LAYOUTS:
        raise ValueError(
            f"gate_layout must be one of {SUPPORTED_GATE_LAYOUTS}, got {gate_layout!r}"
        )
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    fast_flag = _require_strict_bool("fast_math", fast_math)
    eff_gate_layout = gate_layout if activation in GATED_ACTIVATIONS else "w13"
    return activation, eff_gate_layout, scale_layout, fast_flag


def validate_fused_act_mxfp6_config(
    *,
    intermediate_size: int,
    activation: str = "silu_and_mul",
    gate_layout: str = "w13",
    scale_layout: str = "linear",
    input_dtype: torch.dtype | str = torch.bfloat16,
    use_pdl: bool = False,
    fast_math: bool = False,
) -> tuple[int, str, str, str, torch.dtype, str, bool, bool]:
    """Validate and canonicalize static ``FusedActMxfp6Kernel`` parameters."""
    width = _require_strict_int(
        "intermediate_size",
        intermediate_size,
        min_value=MXFP6_BLOCK_SIZE,
        max_value=_INT32_MAX // 2,
    )
    if width % MXFP6_BLOCK_SIZE != 0:
        raise ValueError(
            f"intermediate_size must be divisible by {MXFP6_BLOCK_SIZE}, got {width}"
        )
    activation, eff_gate_layout, scale_layout, fast_flag = _validate_common_options(
        activation=activation,
        gate_layout=gate_layout,
        scale_layout=scale_layout,
        fast_math=fast_math,
    )
    torch_dtype, dtype_name = _normalize_input_dtype(input_dtype)
    pdl_flag = _require_strict_bool("use_pdl", use_pdl)
    return (
        width,
        activation,
        eff_gate_layout,
        scale_layout,
        torch_dtype,
        dtype_name,
        pdl_flag,
        fast_flag,
    )


def mxfp6_output_shapes(
    num_tokens: int,
    intermediate_size: int,
    *,
    scale_layout: str = "linear",
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return canonical ``(packed_shape, scale_shape)`` for MXFP6 E3M2 outputs."""
    m = _require_strict_int("num_tokens", num_tokens, min_value=0, max_value=_INT32_MAX)
    width = _require_strict_int(
        "intermediate_size",
        intermediate_size,
        min_value=MXFP6_BLOCK_SIZE,
        max_value=_INT32_MAX // 2,
    )
    if width % MXFP6_BLOCK_SIZE != 0:
        raise ValueError(
            f"intermediate_size must be divisible by {MXFP6_BLOCK_SIZE}, got {width}"
        )
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    packed_cols = mxfp6_packed_k_bytes(width)
    num_blocks = width // MXFP6_BLOCK_SIZE
    if scale_layout == "linear":
        return (m, packed_cols), (m, num_blocks)
    rows_pad = align_up(m, 128)
    if rows_pad > _INT32_MAX:
        raise ValueError(
            f"swizzled padded row count {rows_pad} exceeds signed Int32 limit"
        )
    cols_pad_sf = align_up(num_blocks, 4)
    return (m, packed_cols), (rows_pad, cols_pad_sf)


def allocate_fused_act_mxfp6_outputs(
    num_tokens: int,
    intermediate_size: int,
    *,
    scale_layout: str = "linear",
    device: torch.device | str | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate contiguous ``(packed_out, scale_out)`` uint8 buffers."""
    packed_shape, scale_shape = mxfp6_output_shapes(
        num_tokens, intermediate_size, scale_layout=scale_layout
    )
    if device is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    elif isinstance(device, torch.device) and device.type == "cpu":
        dev = device
    elif device == "cpu":
        dev = torch.device("cpu")
    else:
        dev = _resolve_cuda_device(device)
    packed_out = torch.empty(packed_shape, dtype=torch.uint8, device=dev)
    scale_out = torch.empty(scale_shape, dtype=torch.uint8, device=dev)
    return packed_out, scale_out


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` is a valid SM120/SM121 CUDA device with CUTLASS DSL."""
    valid, ordinal = _parse_cuda_device_ordinal(device)
    if not valid:
        return False
    try:
        if not torch.cuda.is_available():
            return False
        count = int(torch.cuda.device_count())
        if count <= 0:
            return False
        if ordinal is not None:
            if ordinal >= count:
                return False
            target = torch.device("cuda", ordinal)
        else:
            target = None
        return bool(default_is_supported(target))
    except Exception:
        return False


def _build_compile_spec(
    *,
    intermediate_size: int,
    activation: str,
    gate_layout: str,
    scale_layout: str,
    dtype_name: str,
    use_pdl: bool,
    fast_math: bool,
) -> KernelCompileSpec:
    """Construct a pure-POD ``KernelCompileSpec`` (``spec.legacy is False``)."""
    pod_key = (
        int(intermediate_size),
        str(activation),
        str(gate_layout),
        str(scale_layout),
        str(dtype_name),
        bool(use_pdl),
        bool(fast_math),
    )
    return KernelCompileSpec.from_key(
        FUSED_ACT_MXFP6_COMPILE_ID,
        FUSED_ACT_MXFP6_COMPILE_VERSION,
        pod_key,
    )


class FusedActMxfp6Kernel:
    """Single-launch SM120 CuTe-DSL fused activation + MXFP6 E3M2 quantizer.

    Maps one 4-lane subgroup (8 elements per lane) to each 32-element MX block,
    8 subgroups per warp, 4 warps (128 threads) per CTA, with dynamic runtime
    ``m`` and ``grid_x``. All global loads are coherent (no ``ld.global.nc``).
    """

    def __init__(
        self,
        *,
        intermediate_size: int,
        activation: str = "silu_and_mul",
        gate_layout: str = "w13",
        scale_layout: str = "linear",
        input_dtype: torch.dtype | str = torch.bfloat16,
        use_pdl: bool = False,
        fast_math: bool = False,
    ) -> None:
        (
            width,
            act,
            eff_gate_layout,
            s_layout,
            torch_dtype,
            dtype_name,
            pdl_flag,
            fast_flag,
        ) = validate_fused_act_mxfp6_config(
            intermediate_size=intermediate_size,
            activation=activation,
            gate_layout=gate_layout,
            scale_layout=scale_layout,
            input_dtype=input_dtype,
            use_pdl=use_pdl,
            fast_math=fast_math,
        )
        self.intermediate_size = width
        self.activation = act
        self.is_gated = act in GATED_ACTIVATIONS
        self.gate_layout = eff_gate_layout
        self.scale_layout = s_layout
        self.input_dtype = torch_dtype
        self.input_dtype_name = dtype_name
        self.is_bf16 = dtype_name == "bf16"
        self.use_pdl = pdl_flag
        self.fast_math = fast_flag

        self.in_cols = width * 2 if self.is_gated else width
        self.num_blocks = width // MXFP6_BLOCK_SIZE
        self.group_tiles = (self.num_blocks + 7) // 8
        self.packed_k_bytes = mxfp6_packed_k_bytes(width)
        self.cols_pad_sf = align_up(self.num_blocks, 4)
        self.k_tiles = self.cols_pad_sf // 4
        self.threads = FUSED_ACT_MXFP6_THREADS
        self.warps_per_cta = FUSED_ACT_MXFP6_WARPS

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        packed_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        m: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, packed_ptr, scale_ptr, m).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_1_f32(self, addr: Int64) -> Float32:
        bits16 = ld_global_u16(addr)
        if cutlass.const_expr(self.is_bf16):
            return u32_as_f32(Uint32(bits16) << Uint32(16))
        f_lo, _ = f16x2_to_f32x2(Uint32(bits16))
        return f_lo

    @cute.jit
    def _load_8_f32(
        self, addr: Int64
    ) -> tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
        """Coherent 8-element BF16/FP16 global load as 8 SSA Float32 registers."""
        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        if (addr & Int64(15)) == Int64(0):
            w0, w1, w2, w3 = ld_global_v4_u32(addr)
            if cutlass.const_expr(self.is_bf16):
                v0 = u32_as_f32(w0 << Uint32(16))
                v1 = u32_as_f32(w0 & Uint32(0xFFFF0000))
                v2 = u32_as_f32(w1 << Uint32(16))
                v3 = u32_as_f32(w1 & Uint32(0xFFFF0000))
                v4 = u32_as_f32(w2 << Uint32(16))
                v5 = u32_as_f32(w2 & Uint32(0xFFFF0000))
                v6 = u32_as_f32(w3 << Uint32(16))
                v7 = u32_as_f32(w3 & Uint32(0xFFFF0000))
            else:
                v0, v1 = f16x2_to_f32x2(w0)
                v2, v3 = f16x2_to_f32x2(w1)
                v4, v5 = f16x2_to_f32x2(w2)
                v6, v7 = f16x2_to_f32x2(w3)
        else:
            v0 = self._load_1_f32(addr)
            v1 = self._load_1_f32(addr + Int64(2))
            v2 = self._load_1_f32(addr + Int64(4))
            v3 = self._load_1_f32(addr + Int64(6))
            v4 = self._load_1_f32(addr + Int64(8))
            v5 = self._load_1_f32(addr + Int64(10))
            v6 = self._load_1_f32(addr + Int64(12))
            v7 = self._load_1_f32(addr + Int64(14))
        return v0, v1, v2, v3, v4, v5, v6, v7

    @cute.jit
    def _sigmoid_f32(self, x: Float32) -> Float32:
        """Overflow-safe sign-split sigmoid in FP32."""
        abs_x = fabs_f32(x)
        exp_neg = cute.math.exp(-abs_x, fastmath=self.fast_math)
        denom = Float32(1.0) + exp_neg
        num = Float32(1.0)
        if x < Float32(0.0):
            num = exp_neg
        if cutlass.const_expr(self.fast_math):
            return num * rcp_approx_ftz(denom)
        return div_rn_f32(num, denom)

    @cute.jit
    def _gelu_tanh_f32(self, x: Float32) -> Float32:
        """Overflow-safe tanh-approx GELU in FP32 without cancellation."""
        out = x
        if x <= Float32(-GELU_TANH_SATURATION_BOUND):
            out = Float32(0.0)
        elif x < Float32(GELU_TANH_SATURATION_BOUND):
            x2 = x * x
            u = Float32(GELU_TANH_SQRT_2_OVER_PI) * (
                x + Float32(GELU_TANH_COEFF) * x2 * x
            )
            out = x * self._sigmoid_f32(Float32(2.0) * u)
        return out

    @cute.jit
    def _apply_activation_1(self, a: Float32, b: Float32) -> Float32:
        if cutlass.const_expr(self.activation == "silu_and_mul"):
            return a * self._sigmoid_f32(a) * b
        elif cutlass.const_expr(self.activation == "gelu_and_mul"):
            return self._gelu_tanh_f32(a) * b
        elif cutlass.const_expr(self.activation == "gelu_tanh"):
            return self._gelu_tanh_f32(a)
        v = fmax_f32(a, Float32(0.0))
        return v * v

    @cute.jit
    def _store_u64_aligned_or_bytes(self, addr: Int64, value: Uint64) -> None:
        if (addr & Int64(7)) == Int64(0):
            st_global_u64(addr, value)
        else:
            for bi in cutlass.range_constexpr(8):
                st_global_u8(
                    addr + Int64(bi),
                    Uint8((value >> Uint64(bi * 8)) & Uint64(0xFF)),
                )

    @cute.jit
    def _store_u32_aligned_or_bytes(self, addr: Int64, value: Uint32) -> None:
        if (addr & Int64(3)) == Int64(0):
            st_global_u32(addr, value)
        else:
            for bi in cutlass.range_constexpr(4):
                st_global_u8(
                    addr + Int64(bi),
                    Uint8((value >> Uint32(bi * 8)) & Uint32(0xFF)),
                )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        packed_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        m: Int32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        x_base = Int64(x_ptr.toint())
        packed_base = Int64(packed_ptr.toint())
        scale_base = Int64(scale_ptr.toint())

        in_row_bytes = Int64(self.in_cols * 2)
        packed_row_bytes = Int64(self.packed_k_bytes)
        half_bytes = Int64(self.intermediate_size * 2)

        warp = Int32(tidx) >> Int32(5)
        lane = Int32(tidx) & Int32(31)
        subgroup = lane >> Int32(2)
        lane8 = lane & Int32(3)
        half_lane0 = (lane >> Int32(4)) << Int32(4)

        group_tiles = Int32(self.group_tiles)
        # The last stride may cross INT32_MAX even when every task fits.
        task = Int64(bidx) * Int64(self.warps_per_cta) + Int64(warp)
        task_stride = Int64(gdim) * Int64(self.warps_per_cta)
        total_tasks = Int64(m * group_tiles)

        while task < total_tasks:
            row = Int32(task) // group_tiles
            group_base = (Int32(task) % group_tiles) * Int32(8)
            group = group_base + subgroup
            in_bounds = group < Int32(self.num_blocks)

            v0 = Float32(0.0)
            v1 = Float32(0.0)
            v2 = Float32(0.0)
            v3 = Float32(0.0)
            v4 = Float32(0.0)
            v5 = Float32(0.0)
            v6 = Float32(0.0)
            v7 = Float32(0.0)

            if in_bounds:
                k0 = group * Int32(32) + lane8 * Int32(8)
                row_x_addr = x_base + Int64(row) * in_row_bytes + Int64(k0 * Int32(2))
                if cutlass.const_expr(self.is_gated):
                    if cutlass.const_expr(self.gate_layout == "w13"):
                        u0, u1, u2, u3, u4, u5, u6, u7 = self._load_8_f32(row_x_addr)
                        g0, g1, g2, g3, g4, g5, g6, g7 = self._load_8_f32(
                            row_x_addr + half_bytes
                        )
                    else:
                        g0, g1, g2, g3, g4, g5, g6, g7 = self._load_8_f32(row_x_addr)
                        u0, u1, u2, u3, u4, u5, u6, u7 = self._load_8_f32(
                            row_x_addr + half_bytes
                        )
                    v0 = self._apply_activation_1(g0, u0)
                    v1 = self._apply_activation_1(g1, u1)
                    v2 = self._apply_activation_1(g2, u2)
                    v3 = self._apply_activation_1(g3, u3)
                    v4 = self._apply_activation_1(g4, u4)
                    v5 = self._apply_activation_1(g5, u5)
                    v6 = self._apply_activation_1(g6, u6)
                    v7 = self._apply_activation_1(g7, u7)
                else:
                    s0, s1, s2, s3, s4, s5, s6, s7 = self._load_8_f32(row_x_addr)
                    v0 = self._apply_activation_1(s0, s0)
                    v1 = self._apply_activation_1(s1, s1)
                    v2 = self._apply_activation_1(s2, s2)
                    v3 = self._apply_activation_1(s3, s3)
                    v4 = self._apply_activation_1(s4, s4)
                    v5 = self._apply_activation_1(s5, s5)
                    v6 = self._apply_activation_1(s6, s6)
                    v7 = self._apply_activation_1(s7, s7)

            # Warp-uniform 4-lane subgroup max-abs reduction.
            max_abs = fmax_f32(
                fmax_f32(
                    fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                    fmax_f32(fabs_f32(v2), fabs_f32(v3)),
                ),
                fmax_f32(
                    fmax_f32(fabs_f32(v4), fabs_f32(v5)),
                    fmax_f32(fabs_f32(v6), fabs_f32(v7)),
                ),
            )
            max_abs = fmax_f32(
                max_abs, Float32(cute.arch.shuffle_sync_bfly(max_abs, offset=1))
            )
            max_abs = fmax_f32(
                max_abs, Float32(cute.arch.shuffle_sync_bfly(max_abs, offset=2))
            )

            scale_u32 = fp6_block_ue8m0_exact(
                max_abs, Float32(1.0), Float32(FLOAT6_E3M2_MAX)
            )
            inv_scale = ue8m0_output_scale_exact(scale_u32, Float32(1.0))

            w_lo = Uint32(0)
            w_hi = Uint32(0)
            if in_bounds and (inv_scale != Float32(0.0)):
                p0 = cvt_f32_to_e3m2x2(v1 * inv_scale, v0 * inv_scale)
                p1 = cvt_f32_to_e3m2x2(v3 * inv_scale, v2 * inv_scale)
                p2 = cvt_f32_to_e3m2x2(v5 * inv_scale, v4 * inv_scale)
                p3 = cvt_f32_to_e3m2x2(v7 * inv_scale, v6 * inv_scale)

                c0 = p0 & Uint32(0x3F)
                c1 = (p0 >> Uint32(8)) & Uint32(0x3F)
                c2 = p1 & Uint32(0x3F)
                c3 = (p1 >> Uint32(8)) & Uint32(0x3F)
                c4 = p2 & Uint32(0x3F)
                c5 = (p2 >> Uint32(8)) & Uint32(0x3F)
                c6 = p3 & Uint32(0x3F)
                c7 = (p3 >> Uint32(8)) & Uint32(0x3F)

                bits0 = c0 | (c1 << Uint32(6)) | (c2 << Uint32(12)) | (c3 << Uint32(18))
                bits1 = c4 | (c5 << Uint32(6)) | (c6 << Uint32(12)) | (c7 << Uint32(18))
                w_lo = bits0 | ((bits1 & Uint32(0xFF)) << Uint32(24))
                w_hi = (bits1 >> Uint32(8)) & Uint32(0xFFFF)

            # Warp-uniform shuffle to pack 4 x 6 bytes into 3 x 8-byte u64 lanes.
            next_lo = Uint32(cute.arch.shuffle_sync_down(w_lo, offset=1))
            next_hi = Uint32(cute.arch.shuffle_sync_down(w_hi, offset=1))

            if in_bounds and (lane8 < Int32(3)):
                word0 = w_lo
                word1 = w_hi | ((next_lo & Uint32(0xFFFF)) << Uint32(16))
                if lane8 == Int32(1):
                    word0 = (w_lo >> Uint32(16)) | (w_hi << Uint32(16))
                    word1 = next_lo
                elif lane8 == Int32(2):
                    word0 = w_hi | ((next_lo & Uint32(0xFFFF)) << Uint32(16))
                    word1 = (next_lo >> Uint32(16)) | (next_hi << Uint32(16))
                q64 = Uint64(word0) | (Uint64(word1) << Uint64(32))
                dst_addr = (
                    packed_base
                    + Int64(row) * packed_row_bytes
                    + Int64(group * Int32(MXFP6_PACKED_BYTES_PER_BLOCK))
                    + Int64(lane8 * Int32(8))
                )
                self._store_u64_aligned_or_bytes(dst_addr, q64)

            # Warp-uniform half-warp scale byte pack (4 consecutive blocks -> u32).
            sb0 = scale_u32 & Uint32(0xFF)
            sb1 = Uint32(cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4)))
            sb2 = Uint32(cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8)))
            sb3 = Uint32(cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12)))
            packed_sf = (
                sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
            )
            half_group0 = group_base + ((lane >> Int32(4)) << Int32(2))

            if cutlass.const_expr(self.scale_layout == "swizzled"):
                if ((lane & Int32(15)) == Int32(0)) and (
                    half_group0 < Int32(self.num_blocks)
                ):
                    sf_off = mxfp6_swizzled_scale_offset(
                        row, half_group0, Int32(self.k_tiles)
                    )
                    self._store_u32_aligned_or_bytes(scale_base + sf_off, packed_sf)
            else:
                if half_group0 + Int32(3) < Int32(self.num_blocks):
                    if (lane & Int32(15)) == Int32(0):
                        sf_addr = (
                            scale_base
                            + Int64(row) * Int64(self.num_blocks)
                            + Int64(half_group0)
                        )
                        self._store_u32_aligned_or_bytes(sf_addr, packed_sf)
                elif in_bounds and (lane8 == Int32(0)):
                    sf_addr = (
                        scale_base + Int64(row) * Int64(self.num_blocks) + Int64(group)
                    )
                    st_global_u8(sf_addr, Uint8(sb0))

            task += task_stride

        if cutlass.const_expr(self.scale_layout == "swizzled"):
            rows_pad = ((m + Int32(127)) // Int32(128)) * Int32(128)
            pad_rows = rows_pad - m
            total_pad_slots = pad_rows * Int32(self.k_tiles)
            pad_idx = Int32(bidx) * Int32(self.threads) + Int32(tidx)
            pad_stride = Int32(gdim) * Int32(self.threads)
            while pad_idx < total_pad_slots:
                pad_row = m + (pad_idx // Int32(self.k_tiles))
                pad_kt = pad_idx % Int32(self.k_tiles)
                pad_off = mxfp6_swizzled_scale_offset(
                    pad_row, pad_kt * Int32(4), Int32(self.k_tiles)
                )
                self._store_u32_aligned_or_bytes(scale_base + pad_off, Uint32(0))
                pad_idx += pad_stride

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class FusedActMxfp6Key:
    device_ordinal: int
    intermediate_size: int
    activation: str
    gate_layout: str
    scale_layout: str
    input_dtype_name: str
    use_pdl: bool
    fast_math: bool


@dataclass(frozen=True)
class _CompiledFusedActMxfp6:
    program: object
    device_ordinal: int
    intermediate_size: int
    activation: str
    gate_layout: str
    scale_layout: str
    input_dtype: torch.dtype
    source_cutlass_dtype: object
    use_pdl: bool
    fast_math: bool


_PROGRAM_CACHE: dict[FusedActMxfp6Key, object] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled ``FusedActMxfp6Kernel`` programs from the module cache."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def _record_and_retain(carrier: object) -> None:
    for prog in program_keys(carrier):
        record_program(prog, carrier)
    retain_program_carriers(carrier)


def _is_stream_capturing(stream: cuda.CUstream | None) -> bool:
    if torch.cuda.is_current_stream_capturing():
        return True
    if stream is not None:
        res, status = cuda.cuStreamIsCapturing(stream)
        if (
            res != cuda.CUresult.CUDA_SUCCESS
            or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        ):
            return True
    return False


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(
                device, env_var="B12X_FUSED_ACT_MXFP6_PDL", default=False
            )
        )
    return _require_strict_bool("use_pdl", use_pdl)


def _compile_device(
    dev: torch.device,
    *,
    intermediate_size: int,
    activation: str,
    gate_layout: str,
    scale_layout: str,
    torch_dtype: torch.dtype,
    dtype_name: str,
    use_pdl: bool,
    fast_math: bool,
    is_deferred: bool,
    stream: cuda.CUstream | None,
) -> object:
    spec = _build_compile_spec(
        intermediate_size=intermediate_size,
        activation=activation,
        gate_layout=gate_layout,
        scale_layout=scale_layout,
        dtype_name=dtype_name,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    is_planning = planning()
    raise_if_kernel_resolution_frozen(
        "CuTe compilation planning" if is_planning else "cute.compile",
        target=FusedActMxfp6Kernel,
        cache_key=spec,
    )
    if not is_planning and not is_supported(dev):
        raise RuntimeError(f"fused_act_mxfp6 is not supported on device {dev}")
    source_type = cutlass.BFloat16 if dtype_name == "bf16" else cutlass.Float16
    with torch.cuda.device(dev):
        if not is_deferred and _is_stream_capturing(stream):
            raise RuntimeError(
                "fused_act_mxfp6 encountered a compile cache miss during CUDA Graph "
                "capture; pre-compile via compile_fused_act_mxfp6(...) before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        kernel = FusedActMxfp6Kernel(
            intermediate_size=intermediate_size,
            activation=activation,
            gate_layout=gate_layout,
            scale_layout=scale_layout,
            input_dtype=torch_dtype,
            use_pdl=use_pdl,
            fast_math=fast_math,
        )
        x_fake = make_ptr(source_type, 16, cute.AddressSpace.gmem, assumed_align=2)
        packed_fake = make_ptr(
            cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=1
        )
        scale_fake = make_ptr(
            cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=1
        )
        return b12x_compile(
            kernel,
            x_fake,
            packed_fake,
            scale_fake,
            Int32(1),
            Int32(1),
            cu_stream,
            compile_spec=spec,
        )


def compile_fused_act_mxfp6(
    *,
    intermediate_size: int,
    activation: str = "silu_and_mul",
    gate_layout: str = "w13",
    scale_layout: str = "linear",
    input_dtype: torch.dtype | str = torch.bfloat16,
    use_pdl: bool | None = None,
    fast_math: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> object:
    """Compile and cache ``FusedActMxfp6Kernel`` for a static configuration.

    Dynamic token count ``M`` and ``grid_x`` are runtime parameters, so a single
    compiled artifact serves all ``M``. Under ``plan_compilations()`` or
    ``compile_only_launches()``, returns the deferred carrier without invoking
    ``load_programs()`` or touching ``_PROGRAM_CACHE``.
    """
    if use_pdl is not None:
        _require_strict_bool("use_pdl", use_pdl)
    dev = _resolve_cuda_device(device)
    dev_ordinal = int(dev.index)
    resolved_pdl = _resolve_use_pdl(use_pdl, dev)
    (
        width,
        act,
        eff_gate_layout,
        s_layout,
        torch_dtype,
        dtype_name,
        pdl_flag,
        fast_flag,
    ) = validate_fused_act_mxfp6_config(
        intermediate_size=intermediate_size,
        activation=activation,
        gate_layout=gate_layout,
        scale_layout=scale_layout,
        input_dtype=input_dtype,
        use_pdl=resolved_pdl,
        fast_math=fast_math,
    )

    is_deferred = planning() or compile_only_launches_enabled()
    key = FusedActMxfp6Key(
        device_ordinal=dev_ordinal,
        intermediate_size=width,
        activation=act,
        gate_layout=eff_gate_layout,
        scale_layout=s_layout,
        input_dtype_name=dtype_name,
        use_pdl=pdl_flag,
        fast_math=fast_flag,
    )

    if not is_deferred:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            _record_and_retain(cached)
            return cached

    carrier = _compile_device(
        dev,
        intermediate_size=width,
        activation=act,
        gate_layout=eff_gate_layout,
        scale_layout=s_layout,
        torch_dtype=torch_dtype,
        dtype_name=dtype_name,
        use_pdl=pdl_flag,
        fast_math=fast_flag,
        is_deferred=is_deferred,
        stream=stream,
    )
    if is_deferred:
        retain_program_carriers(carrier)
        return carrier

    source_type = cutlass.BFloat16 if dtype_name == "bf16" else cutlass.Float16
    compiled = attach_programs(
        _CompiledFusedActMxfp6(
            program=carrier,
            device_ordinal=dev_ordinal,
            intermediate_size=width,
            activation=act,
            gate_layout=eff_gate_layout,
            scale_layout=s_layout,
            input_dtype=torch_dtype,
            source_cutlass_dtype=source_type,
            use_pdl=pdl_flag,
            fast_math=fast_flag,
        ),
        carrier,
    )
    load_programs(compiled)
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE[key] = compiled
    _record_and_retain(compiled)
    return compiled


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    base = int(tensor.data_ptr())
    return (base, base + int(tensor.numel()) * int(tensor.element_size()))


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _check_no_aliasing(
    x: torch.Tensor,
    packed_out: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    """Reject any byte-range overlap between input and outputs or between outputs."""
    x_span = _tensor_byte_span(x)
    p_span = _tensor_byte_span(packed_out)
    s_span = _tensor_byte_span(scale_out)
    if _spans_overlap(p_span, x_span):
        raise ValueError("packed_out must not overlap input x")
    if _spans_overlap(s_span, x_span):
        raise ValueError("scale_out must not overlap input x")
    if _spans_overlap(p_span, s_span):
        raise ValueError("packed_out and scale_out must not overlap")


def _validate_runtime_tensors(
    *,
    x: torch.Tensor,
    packed_out: torch.Tensor,
    scale_out: torch.Tensor,
    activation: str,
    scale_layout: str,
) -> tuple[int, int, torch.device]:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not isinstance(packed_out, torch.Tensor):
        raise TypeError(
            f"packed_out must be a torch.Tensor, got {type(packed_out).__name__}"
        )
    if not isinstance(scale_out, torch.Tensor):
        raise TypeError(
            f"scale_out must be a torch.Tensor, got {type(scale_out).__name__}"
        )
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M, K], got shape {tuple(x.shape)}")
    if x.dtype not in SUPPORTED_INPUT_DTYPES:
        raise ValueError(
            f"x must have dtype in {SUPPORTED_INPUT_DTYPES}, got {x.dtype}"
        )
    if x.device.type != "cuda":
        raise ValueError(f"x must be a CUDA tensor, got {x.device}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if x.numel() > 0 and x.data_ptr() % x.element_size() != 0:
        raise ValueError(f"x base pointer must be {x.element_size()}-byte aligned")

    m = int(x.shape[0])
    in_cols = int(x.shape[1])
    if activation in GATED_ACTIVATIONS:
        if in_cols % 2 != 0:
            raise ValueError(
                f"gated activation {activation!r} requires even inner dim 2*I, got {in_cols}"
            )
        width = in_cols // 2
    else:
        width = in_cols

    if width < MXFP6_BLOCK_SIZE or width % MXFP6_BLOCK_SIZE != 0:
        raise ValueError(
            f"intermediate_size must be a positive multiple of {MXFP6_BLOCK_SIZE}, got {width}"
        )
    if width > _INT32_MAX // 2:
        raise ValueError(f"intermediate_size {width} exceeds signed Int32 domain")

    packed_shape, scale_shape = mxfp6_output_shapes(m, width, scale_layout=scale_layout)
    group_tiles = ((width // MXFP6_BLOCK_SIZE) + 7) // 8
    if m * group_tiles > _INT32_MAX:
        raise ValueError(
            f"launch task count {m * group_tiles} exceeds signed Int32 limit"
        )

    device = x.device
    if packed_out.device != device:
        raise ValueError(f"packed_out must be on {device}, got {packed_out.device}")
    if packed_out.dtype != torch.uint8:
        raise ValueError(f"packed_out must have dtype uint8, got {packed_out.dtype}")
    if not packed_out.is_contiguous():
        raise ValueError("packed_out must be contiguous")
    if tuple(packed_out.shape) != packed_shape:
        raise ValueError(
            f"packed_out shape {tuple(packed_out.shape)} does not match expected {packed_shape}"
        )

    if scale_out.device != device:
        raise ValueError(f"scale_out must be on {device}, got {scale_out.device}")
    if scale_out.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(
            f"scale_out must have dtype uint8 or float8_e8m0fnu, got {scale_out.dtype}"
        )
    if not scale_out.is_contiguous():
        raise ValueError("scale_out must be contiguous")
    scale_numel = scale_shape[0] * scale_shape[1]
    if scale_layout == "linear":
        if tuple(scale_out.shape) != scale_shape:
            raise ValueError(
                f"linear scale_out shape {tuple(scale_out.shape)} does not match expected {scale_shape}"
            )
    else:
        if tuple(scale_out.shape) not in (scale_shape, (scale_numel,)):
            raise ValueError(
                f"swizzled scale_out shape {tuple(scale_out.shape)} must be "
                f"{scale_shape} or ({scale_numel},)"
            )

    _check_no_aliasing(x, packed_out, scale_out)
    return m, width, device


def _compute_grid_x(m: int, width: int, device: torch.device) -> int:
    num_blocks = width // MXFP6_BLOCK_SIZE
    group_tiles = (num_blocks + 7) // 8
    total_tasks = m * group_tiles
    natural_grid = max(
        1, (total_tasks + FUSED_ACT_MXFP6_WARPS - 1) // FUSED_ACT_MXFP6_WARPS
    )
    max_grid = max(1, int(get_num_sm(device)) * _MAX_GRID_CTAS_PER_SM)
    return min(natural_grid, max_grid)


def fused_act_mxfp6(
    x: torch.Tensor,
    packed_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    *,
    activation: str = "silu_and_mul",
    gate_layout: str = "w13",
    scale_layout: str = "linear",
    use_pdl: bool | None = None,
    fast_math: bool = False,
    compiled: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute single-launch fused activation and MXFP6 E3M2 quantization.

    Preconditions:
      - Capture-safe for CUDA Graphs once ``packed_out`` and ``scale_out`` are
        caller-allocated and the specialization is pre-compiled via
        ``compile_fused_act_mxfp6(...)``.
      - ``packed_out``, ``scale_out``, and ``x`` must be pairwise non-overlapping.
    """
    activation, eff_gate_layout, scale_layout, fast_flag = _validate_common_options(
        activation=activation,
        gate_layout=gate_layout,
        scale_layout=scale_layout,
        fast_math=fast_math,
    )
    if use_pdl is not None:
        _require_strict_bool("use_pdl", use_pdl)

    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M, K], got shape {tuple(x.shape)}")
    m_in = int(x.shape[0])
    in_cols = int(x.shape[1])
    if activation in GATED_ACTIVATIONS:
        if in_cols % 2 != 0:
            raise ValueError(
                f"gated activation {activation!r} requires even inner dim 2*I, got {in_cols}"
            )
        width_in = in_cols // 2
    else:
        width_in = in_cols

    if packed_out is None or scale_out is None:
        if x.device.type != "cuda":
            raise ValueError(f"x must be a CUDA tensor, got {x.device}")
        p_shape, s_shape = mxfp6_output_shapes(
            m_in, width_in, scale_layout=scale_layout
        )
        if packed_out is None:
            packed_out = torch.empty(p_shape, dtype=torch.uint8, device=x.device)
        if scale_out is None:
            scale_out = torch.empty(s_shape, dtype=torch.uint8, device=x.device)

    m, width, device = _validate_runtime_tensors(
        x=x,
        packed_out=packed_out,
        scale_out=scale_out,
        activation=activation,
        scale_layout=scale_layout,
    )
    pdl_flag = _resolve_use_pdl(use_pdl, device)
    is_deferred = planning() or compile_only_launches_enabled()

    if compiled is not None:
        if is_deferred and not isinstance(compiled, _CompiledFusedActMxfp6):
            if hasattr(compiled, "__b12x_programs__"):
                _record_and_retain(compiled)
                return packed_out, scale_out
            raise TypeError(
                "compiled handle must come from compile_fused_act_mxfp6(...)"
            )
        if not isinstance(compiled, _CompiledFusedActMxfp6):
            raise TypeError(
                "compiled handle must come from compile_fused_act_mxfp6(...)"
            )
        dev_ordinal = int(device.index) if device.index is not None else 0
        if (
            compiled.device_ordinal != dev_ordinal
            or compiled.intermediate_size != width
            or compiled.activation != activation
            or compiled.gate_layout != eff_gate_layout
            or compiled.scale_layout != scale_layout
            or compiled.input_dtype != x.dtype
            or compiled.use_pdl != pdl_flag
            or compiled.fast_math != fast_flag
        ):
            raise ValueError(
                "compiled FusedActMxfp6 handle does not match launch arguments "
                f"(handle device={compiled.device_ordinal}, I={compiled.intermediate_size}, "
                f"act={compiled.activation}, gate={compiled.gate_layout}, "
                f"scale={compiled.scale_layout}, dtype={compiled.input_dtype}, "
                f"pdl={compiled.use_pdl}, fast_math={compiled.fast_math})"
            )
        if is_deferred:
            _record_and_retain(compiled)
            return packed_out, scale_out
        if m == 0:
            return packed_out, scale_out
        handle = compiled
    else:
        if m == 0 and not is_deferred:
            return packed_out, scale_out
        handle = compile_fused_act_mxfp6(
            intermediate_size=width,
            activation=activation,
            gate_layout=eff_gate_layout,
            scale_layout=scale_layout,
            input_dtype=x.dtype,
            use_pdl=pdl_flag,
            fast_math=fast_flag,
            device=device,
        )
        if is_deferred or not isinstance(handle, _CompiledFusedActMxfp6):
            # Deferred handle returned during planning / compile-only discovery.
            return packed_out, scale_out
        if m == 0:
            return packed_out, scale_out

    grid_x = _compute_grid_x(m, width, device)
    x_ptr = make_ptr(
        handle.source_cutlass_dtype,
        x.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=2,
    )
    packed_ptr = make_ptr(
        cutlass.Uint8,
        packed_out.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=1,
    )
    scale_ptr = make_ptr(
        cutlass.Uint8,
        scale_out.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=1,
    )
    with torch.cuda.device(device):
        run_compiled(
            handle.program,
            (
                x_ptr,
                packed_ptr,
                scale_ptr,
                Int32(m),
                Int32(grid_x),
                current_cuda_stream(),
            ),
        )
    return packed_out, scale_out


__all__ = [
    "FUSED_ACT_MXFP6_COMPILE_ID",
    "FUSED_ACT_MXFP6_COMPILE_VERSION",
    "FUSED_ACT_MXFP6_THREADS",
    "FUSED_ACT_MXFP6_WARPS",
    "FusedActMxfp6Kernel",
    "FusedActMxfp6Key",
    "GATED_ACTIVATIONS",
    "GELU_TANH_COEFF",
    "GELU_TANH_SATURATION_BOUND",
    "GELU_TANH_SQRT_2_OVER_PI",
    "MXFP6_BLOCK_SIZE",
    "MXFP6_E3M2_MAX",
    "MXFP6_PACKED_BYTES_PER_BLOCK",
    "SUPPORTED_ACTIVATIONS",
    "SUPPORTED_GATE_LAYOUTS",
    "SUPPORTED_INPUT_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "UNGATED_ACTIVATIONS",
    "allocate_fused_act_mxfp6_outputs",
    "clear_caches",
    "compile_fused_act_mxfp6",
    "fused_act_mxfp6",
    "is_supported",
    "mxfp6_output_shapes",
    "validate_fused_act_mxfp6_config",
]
