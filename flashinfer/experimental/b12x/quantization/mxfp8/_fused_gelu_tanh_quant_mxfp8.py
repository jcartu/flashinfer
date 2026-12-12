# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused ungated GELU(tanh) + block-32 MXFP8 quantization.

Targets DiT FFN / single-stream MLP activations such as FLUX ``proj_mlp`` /
``FeedForward`` and Qwen-Image ``txt_in`` (``[M, K]`` BF16/FP16 inputs with
``K in {3072, 4096, 12288, 15360}`` or any positive multiple of 32):

  1. Coherent 128-bit vectorized loads of ``x`` (8 BF16/FP16 elements/lane
     across four-lane subgroups, eight 32-element MXFP8 blocks per warp).
  2. Optional 1D ``[K]`` bias addition in FP32 (BF16, FP16, or FP32 bias)
     prior to activation.
  3. Exact FP32 ``GELU(tanh)``:
     ``0.5 * v * (1 + tanh(sqrt(2 / pi) * (v + 0.044715 * v^3)))``.
  4. Inline block-32 MXFP8 quantization with power-of-two ceiling UE8M0 scales
     (``pow2_ceil_ue8m0(max_abs / 448.0)``, all-zero blocks mapped to byte 127,
     finite clamp <= 254 so NaN byte 0xFF is never emitted) and 64-bit
     coalesced E4M3 stores.
  5. Half-warp shuffle-packed 32-bit UE8M0 scale stores supporting both
     ``linear`` (``[M, K // 32]``) and ``swizzled_128x4`` (CUTLASS/SM120 MMA
     ``[m_tiles, k_tiles, 32, 4, 4]`` with deterministic zero padding on tail
     rows and tail K-groups) layouts.
  6. Dynamic runtime ``M``, row strides, and ``grid_x`` (zero compile-time
     specialization on token count) plus built-in SM120 Programmatic Dependent
     Launch (PDL): ``griddepcontrol_wait`` at entry and ``sync_threads``
     followed by ``griddepcontrol_launch_dependents`` after all global stores.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
import re
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import (
    BFloat16,
    Float16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
)
import torch
import torch.nn.functional as F

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
    run_compiled,
)
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX, MX_SF_VEC_SIZE
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reference import (
    pow2_ceil_ue8m0_torch,
    swizzle_block_scale,
)
from b12x._lib.program_cache import (
    program_cache,
    register_program_cache,
    retain_program_carriers,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_num_sm
from b12x._lib.utils.pointers import make_ptr
from b12x.preparation import (
    BackendConfig,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    custom_plan,
    make_fixed_contract,
)
from b12x.preparation.types import require_prepared

FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_ID = (
    "quantization.mxfp8.fused_gelu_tanh_quant_mxfp8"
)
FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_VERSION = 1
DEFAULT_THREADS = 256
MIN_THREADS = 32
MAX_THREADS = 1024
_GRID_CTAS_PER_SM = 8
MXFP8_BLOCK_SIZE = MX_SF_VEC_SIZE
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled_128x4")
SUPPORTED_INPUT_DTYPES = ("bf16", "fp16")
SUPPORTED_BIAS_DTYPES = ("bf16", "fp16", "fp32")
DIT_FFN_WIDTHS = (3072, 4096, 12288, 15360)

GELU_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
GELU_CUBIC_COEFF = 0.044715
UE8M0_ZERO_SCALE_BYTE = 127
UE8M0_MAX_FINITE_BYTE = 254

_CUDA_DEVICE_STR_RE = re.compile(r"^cuda(?::(0|[1-9][0-9]{0,2}))?$")
_MAX_CUDA_ORDINAL_EXCLUSIVE = 128
_MAX_INT32 = (1 << 31) - 1


def _validate_strict_int(
    value: object,
    *,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
    multiple_of: int | None = None,
) -> int:
    if type(value) is not int:
        raise TypeError(
            f"{name} must be a strict int (not {type(value).__name__}), got {value!r}"
        )
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    if multiple_of is not None and value % multiple_of != 0:
        raise ValueError(f"{name} must be divisible by {multiple_of}, got {value}")
    return value


def _validate_strict_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(
            f"{name} must be a strict bool (not {type(value).__name__}), got {value!r}"
        )
    return value


def _normalize_input_dtype(dtype: object) -> str:
    if dtype in ("bf16", "bfloat16", torch.bfloat16, BFloat16):
        return "bf16"
    if dtype in ("fp16", "float16", torch.float16, Float16):
        return "fp16"
    raise ValueError(
        f"input_dtype must be bf16 or fp16 (torch.bfloat16/torch.float16), got {dtype!r}"
    )


def _normalize_bias_dtype(
    bias_dtype: object,
    *,
    has_bias: bool,
    default_dtype: str,
) -> str | None:
    if not has_bias:
        if bias_dtype is not None:
            raise ValueError(
                f"bias_dtype must be None when has_bias is False, got {bias_dtype!r}"
            )
        return None
    if bias_dtype is None:
        return default_dtype
    if bias_dtype in ("bf16", "bfloat16", torch.bfloat16, BFloat16):
        return "bf16"
    if bias_dtype in ("fp16", "float16", torch.float16, Float16):
        return "fp16"
    if bias_dtype in ("fp32", "float32", torch.float32, Float32):
        return "fp32"
    raise ValueError(
        "bias_dtype must be bf16, fp16, or fp32 when has_bias is True, "
        f"got {bias_dtype!r}"
    )


def _normalize_scale_layout(scale_layout: object) -> str:
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    return scale_layout


def _cute_dtype_from_name(name: str | None) -> type[cutlass.Numeric]:
    if name == "bf16":
        return BFloat16
    if name == "fp16":
        return Float16
    if name == "fp32":
        return Float32
    return Uint8


def _torch_dtype_from_name(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype name {name!r}")


def _scale_required_align(k: int, scale_layout: str) -> int:
    groups_k = k // MXFP8_BLOCK_SIZE
    return 4 if (scale_layout == "swizzled_128x4" or (groups_k % 4) == 0) else 1


def _validate_cuda_ordinal(ordinal: int, raw: object) -> torch.device:
    if ordinal < 0 or ordinal >= _MAX_CUDA_ORDINAL_EXCLUSIVE:
        raise ValueError(f"invalid CUDA device ordinal {raw!r}")
    if torch.cuda.is_available() and ordinal >= int(torch.cuda.device_count()):
        raise ValueError(
            f"CUDA device ordinal {ordinal} out of range "
            f"(device_count={torch.cuda.device_count()})"
        )
    return torch.device("cuda", ordinal)


def _resolve_cuda_device(
    device: torch.device | str | int | None,
    *,
    allow_unindexed: bool = False,
) -> torch.device:
    """Resolve and validate a CUDA device before ``torch.device`` conversion.

    Rejects booleans, malformed strings, negative ordinals, and ordinals
    ``>= 256`` (which PyTorch 2.14 silently wraps to ``cuda:0`` on string
    parsing) before calling ``torch.device(...)``.
    """
    if isinstance(device, bool):
        raise TypeError(f"device must not be bool, got {device!r}")
    if device is None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA device required when device is None")
        return torch.device("cuda", int(torch.cuda.current_device()))
    if type(device) is int:
        return _validate_cuda_ordinal(device, device)
    if isinstance(device, str):
        match = _CUDA_DEVICE_STR_RE.fullmatch(device)
        if match is None:
            raise ValueError(f"invalid CUDA device string {device!r}")
        if match.group(1) is None:
            if allow_unindexed:
                return torch.device("cuda")
            if not torch.cuda.is_available():
                raise ValueError("CUDA device required for 'cuda'")
            return torch.device("cuda", int(torch.cuda.current_device()))
        return _validate_cuda_ordinal(int(match.group(1)), device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"CUDA device required, got {device!r}")
        if device.index is None:
            if allow_unindexed:
                return device
            if not torch.cuda.is_available():
                raise ValueError("CUDA device required for unindexed cuda device")
            return torch.device("cuda", int(torch.cuda.current_device()))
        return _validate_cuda_ordinal(int(device.index), device)
    raise TypeError(
        f"device must be torch.device, str, int, or None, got {type(device).__name__}"
    )


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True on SM120/SM121 with supported CuTe-DSL; reject invalid devices cleanly."""
    try:
        if device is None:
            return bool(default_is_supported(None))
        resolved = _resolve_cuda_device(device, allow_unindexed=True)
        if resolved.index is not None and resolved.index >= int(
            torch.cuda.device_count()
        ):
            return False
        return bool(default_is_supported(resolved))
    except (RuntimeError, ValueError, TypeError, AssertionError):
        return False


def validate_gelu_tanh_mxfp8_config(
    *,
    k: int,
    input_dtype: str | torch.dtype = "bf16",
    has_bias: bool = False,
    bias_dtype: str | torch.dtype | None = None,
    scale_layout: str = "linear",
    fast_math: bool = False,
    use_pdl: bool = False,
    threads: int = DEFAULT_THREADS,
) -> tuple[int, str, bool, str | None, str, bool, bool, int]:
    """Validate and normalize static configuration for ``FusedGeluTanhQuantMxfp8Kernel``."""
    k_int = _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    in_dt = _normalize_input_dtype(input_dtype)
    has_b = _validate_strict_bool(has_bias, name="has_bias")
    b_dt = _normalize_bias_dtype(bias_dtype, has_bias=has_b, default_dtype=in_dt)
    layout = _normalize_scale_layout(scale_layout)
    fm = _validate_strict_bool(fast_math, name="fast_math")
    pdl = _validate_strict_bool(use_pdl, name="use_pdl")
    th = _validate_strict_int(
        threads,
        name="threads",
        minimum=MIN_THREADS,
        maximum=MAX_THREADS,
        multiple_of=32,
    )
    return k_int, in_dt, has_b, b_dt, layout, fm, pdl, th


def mxfp8_scale_shape(
    m: int,
    k: int,
    scale_layout: str = "linear",
) -> tuple[int, int]:
    """Return the canonical 2D uint8/e8m0 scale tensor shape for ``[M, K]``."""
    m_int = _validate_strict_int(m, name="m", minimum=0, maximum=_MAX_INT32)
    k_int = _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    layout = _normalize_scale_layout(scale_layout)
    groups_k = k_int // MXFP8_BLOCK_SIZE
    if layout == "linear":
        return (m_int, groups_k)
    m_tiles = (m_int + 127) // 128
    k_tiles = (groups_k + 3) // 4
    return (m_tiles * 128, k_tiles * 4)


def mxfp8_scale_nbytes(
    m: int,
    k: int,
    scale_layout: str = "linear",
) -> int:
    """Return physical byte count of the UE8M0 scale output buffer."""
    rows, cols = mxfp8_scale_shape(m, k, scale_layout)
    return rows * cols


def mxfp8_dense_mma_scale_shape(m: int, k: int) -> tuple[int, int, int, int, int, int]:
    """Return dense-GEMM physical 6D MMA scale shape ``(1, m_tiles, k_tiles, 32, 4, 4)``."""
    m_int = _validate_strict_int(m, name="m", minimum=0, maximum=_MAX_INT32)
    k_int = _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    groups_k = k_int // MXFP8_BLOCK_SIZE
    return (1, (m_int + 127) // 128, (groups_k + 3) // 4, 32, 4, 4)


def compute_grid_x(
    m: int,
    k: int,
    *,
    threads: int = DEFAULT_THREADS,
    sm_count: int,
) -> int:
    """Compute dynamic runtime ``grid_x`` for ``FusedGeluTanhQuantMxfp8Kernel``."""
    m_int = _validate_strict_int(m, name="m", minimum=0, maximum=_MAX_INT32)
    k_int = _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    th = _validate_strict_int(
        threads,
        name="threads",
        minimum=MIN_THREADS,
        maximum=MAX_THREADS,
        multiple_of=32,
    )
    sms = _validate_strict_int(sm_count, name="sm_count", minimum=1, maximum=_MAX_INT32)
    if m_int == 0:
        return 0
    groups_k = k_int // MXFP8_BLOCK_SIZE
    group_tiles = (groups_k + 7) // 8
    total_tasks = m_int * group_tiles
    warps_per_cta = th // 32
    max_task_stride = sms * _GRID_CTAS_PER_SM * warps_per_cta
    if total_tasks > _MAX_INT32 - max_task_stride:
        raise ValueError(
            f"m * group_tiles ({total_tasks}) exceeds safe Int32 task domain "
            f"({_MAX_INT32 - max_task_stride}) for m={m_int}, k={k_int}"
        )
    natural_grid = max(1, (total_tasks + warps_per_cta - 1) // warps_per_cta)
    return min(natural_grid, sms * _GRID_CTAS_PER_SM)


class FusedGeluTanhQuantMxfp8Kernel:
    """Single-launch SM120 CuTe-DSL ungated GELU(tanh) + block-32 MXFP8 quantizer.

    Each warp processes eight 32-element MXFP8 blocks (256 elements) per loop
    iteration via eight 4-lane subgroups (8 elements per lane). ``m``, row
    strides, and ``grid_x`` are dynamic runtime ``Int32`` arguments so one
    compiled binary serves every token count ``M``.
    """

    def __init__(
        self,
        *,
        k: int,
        input_dtype: str | torch.dtype = "bf16",
        has_bias: bool = False,
        bias_dtype: str | torch.dtype | None = None,
        scale_layout: str = "linear",
        fast_math: bool = False,
        use_pdl: bool = False,
        threads: int = DEFAULT_THREADS,
    ) -> None:
        (
            k_int,
            in_dt,
            has_b,
            b_dt,
            layout,
            fm,
            pdl,
            th,
        ) = validate_gelu_tanh_mxfp8_config(
            k=k,
            input_dtype=input_dtype,
            has_bias=has_bias,
            bias_dtype=bias_dtype,
            scale_layout=scale_layout,
            fast_math=fast_math,
            use_pdl=use_pdl,
            threads=threads,
        )
        self.k = k_int
        self.groups_k = k_int // MXFP8_BLOCK_SIZE
        self.k_tiles = (self.groups_k + 3) // 4
        self.group_tiles = (self.groups_k + 7) // 8
        self.input_dtype = in_dt
        self.has_bias = has_b
        self.bias_dtype = b_dt
        self.scale_layout = layout
        self.fast_math = fm
        self.use_pdl = pdl
        self.threads = th
        self.warps_per_cta = th // 32
        self._is_swizzled = layout == "swizzled_128x4"
        self._is_input_bf16 = in_dt == "bf16"
        self._bias_is_f32 = has_b and b_dt == "fp32"
        self._bias_is_bf16 = has_b and b_dt == "bf16"

    @cute.jit
    def _gelu_tanh_f32(self, x: Float32) -> Float32:
        inner = Float32(GELU_SQRT_2_OVER_PI) * (
            x + Float32(GELU_CUBIC_COEFF) * x * x * x
        )
        if cutlass.const_expr(self.fast_math):
            t = cute.math.tanh(inner, approx=True)
        else:
            t = cute.math.tanh(inner, fastmath=False)
        return Float32(0.5) * x * (Float32(1.0) + t)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        m: Int32,
        x_row_stride: Int32,
        y_row_stride: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            bias_ptr,
            y_ptr,
            scale_ptr,
            m,
            x_row_stride,
            y_row_stride,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        m: Int32,
        x_row_stride: Int32,
        y_row_stride: Int32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        x_base = Int64(x_ptr.toint())
        bias_base = Int64(bias_ptr.toint())
        y_base = Int64(y_ptr.toint())
        scale_base = Int64(scale_ptr.toint())

        warp = Int32(tidx) // Int32(32)
        lane = Int32(tidx) % Int32(32)
        subgroup = lane // Int32(4)
        lane8 = lane % Int32(4)
        half_lane0 = (lane >> Int32(4)) << Int32(4)
        half_group_off = (lane >> Int32(4)) << Int32(2)

        group_tiles = Int32(self.group_tiles)
        task = Int32(bidx) * Int32(self.warps_per_cta) + warp
        task_stride = Int32(gdim) * Int32(self.warps_per_cta)
        total_tasks = m * group_tiles

        while task < total_tasks:
            row = task // group_tiles
            group_base = (task % group_tiles) * Int32(8)
            group = group_base + subgroup
            in_bounds = group < Int32(self.groups_k)
            k0 = group * Int32(32) + lane8 * Int32(8)

            values = cute.make_rmem_tensor((8,), Float32)
            for elem in cutlass.range_constexpr(8):
                values[elem] = Float32(0.0)

            if in_bounds:
                x_addr = (
                    x_base
                    + Int64(row) * Int64(x_row_stride) * Int64(2)
                    + Int64(k0) * Int64(2)
                )
                w0, w1, w2, w3 = ld_global_v4_u32(x_addr)
                if cutlass.const_expr(self._is_input_bf16):
                    values[0] = u32_as_f32(w0 << Uint32(16))
                    values[1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                    values[2] = u32_as_f32(w1 << Uint32(16))
                    values[3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                    values[4] = u32_as_f32(w2 << Uint32(16))
                    values[5] = u32_as_f32(w2 & Uint32(0xFFFF0000))
                    values[6] = u32_as_f32(w3 << Uint32(16))
                    values[7] = u32_as_f32(w3 & Uint32(0xFFFF0000))
                else:
                    values[0], values[1] = f16x2_to_f32x2(w0)
                    values[2], values[3] = f16x2_to_f32x2(w1)
                    values[4], values[5] = f16x2_to_f32x2(w2)
                    values[6], values[7] = f16x2_to_f32x2(w3)

                if cutlass.const_expr(self.has_bias):
                    if cutlass.const_expr(self._bias_is_f32):
                        b_addr = bias_base + Int64(k0) * Int64(4)
                        b0, b1, b2, b3 = ld_global_nc_v4_f32(b_addr)
                        b4, b5, b6, b7 = ld_global_nc_v4_f32(b_addr + Int64(16))
                        values[0] = values[0] + b0
                        values[1] = values[1] + b1
                        values[2] = values[2] + b2
                        values[3] = values[3] + b3
                        values[4] = values[4] + b4
                        values[5] = values[5] + b5
                        values[6] = values[6] + b6
                        values[7] = values[7] + b7
                    else:
                        b_addr = bias_base + Int64(k0) * Int64(2)
                        bw0, bw1, bw2, bw3 = ld_global_nc_v4_u32(b_addr)
                        if cutlass.const_expr(self._bias_is_bf16):
                            values[0] = values[0] + u32_as_f32(bw0 << Uint32(16))
                            values[1] = values[1] + u32_as_f32(bw0 & Uint32(0xFFFF0000))
                            values[2] = values[2] + u32_as_f32(bw1 << Uint32(16))
                            values[3] = values[3] + u32_as_f32(bw1 & Uint32(0xFFFF0000))
                            values[4] = values[4] + u32_as_f32(bw2 << Uint32(16))
                            values[5] = values[5] + u32_as_f32(bw2 & Uint32(0xFFFF0000))
                            values[6] = values[6] + u32_as_f32(bw3 << Uint32(16))
                            values[7] = values[7] + u32_as_f32(bw3 & Uint32(0xFFFF0000))
                        else:
                            b0, b1 = f16x2_to_f32x2(bw0)
                            b2, b3 = f16x2_to_f32x2(bw1)
                            b4, b5 = f16x2_to_f32x2(bw2)
                            b6, b7 = f16x2_to_f32x2(bw3)
                            values[0] = values[0] + b0
                            values[1] = values[1] + b1
                            values[2] = values[2] + b2
                            values[3] = values[3] + b3
                            values[4] = values[4] + b4
                            values[5] = values[5] + b5
                            values[6] = values[6] + b6
                            values[7] = values[7] + b7

                for elem in cutlass.range_constexpr(8):
                    values[elem] = self._gelu_tanh_f32(values[elem])

            # Keep all warp shuffles outside `if in_bounds:` so partial group
            # tiles execute warp-uniform full-mask shfl.sync instructions.
            max_abs = fabs_f32(values[0])
            for elem in cutlass.range_constexpr(1, 8):
                max_abs = fmax_f32(max_abs, fabs_f32(values[elem]))
            for shift in cutlass.range_constexpr(2):
                max_abs = fmax_f32(
                    max_abs,
                    cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
                )

            _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
            if (max_abs == Float32(0.0)) or (scale_byte == Uint32(0)):
                scale_byte = Uint32(UE8M0_ZERO_SCALE_BYTE)
            if scale_byte > Uint32(UE8M0_MAX_FINITE_BYTE):
                scale_byte = Uint32(UE8M0_MAX_FINITE_BYTE)
            if not in_bounds:
                scale_byte = Uint32(0)

            if in_bounds:
                inv_scale = ue8m0_to_output_scale(scale_byte)
                q0 = cvt_f32x4_to_e4m3x4(
                    values[0] * inv_scale,
                    values[1] * inv_scale,
                    values[2] * inv_scale,
                    values[3] * inv_scale,
                )
                q1 = cvt_f32x4_to_e4m3x4(
                    values[4] * inv_scale,
                    values[5] * inv_scale,
                    values[6] * inv_scale,
                    values[7] * inv_scale,
                )
                st_global_v2_u32(
                    y_base + Int64(row) * Int64(y_row_stride) + Int64(k0),
                    q0,
                    q1,
                )

            # Pack 4 consecutive group scale bytes across each half-warp.
            sb0 = scale_byte & Uint32(0xFF)
            sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
            sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
            sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
            packed_sf = (
                sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
            )
            half_group0 = group_base + half_group_off

            if cutlass.const_expr(self._is_swizzled):
                if half_group0 < Int32(self.groups_k):
                    if (lane & Int32(15)) == Int32(0):
                        row32 = row & Int32(31)
                        row4 = (row >> Int32(5)) & Int32(3)
                        tile_m = row >> Int32(7)
                        tile_k = half_group0 >> Int32(2)
                        scale_off = (
                            Int64(tile_m) * Int64(self.k_tiles * 512)
                            + Int64(tile_k) * Int64(512)
                            + Int64(row32) * Int64(16)
                            + Int64(row4) * Int64(4)
                        )
                        st_global_u32(scale_base + scale_off, packed_sf)
            else:
                if cutlass.const_expr((self.groups_k % 4) == 0):
                    if half_group0 + Int32(3) < Int32(self.groups_k):
                        if (lane & Int32(15)) == Int32(0):
                            st_global_u32(
                                scale_base
                                + Int64(row) * Int64(self.groups_k)
                                + Int64(half_group0),
                                packed_sf,
                            )
                else:
                    if in_bounds and lane8 == Int32(0):
                        st_global_u8(
                            scale_base
                            + Int64(row) * Int64(self.groups_k)
                            + Int64(group),
                            Uint8(scale_byte),
                        )

            task = task + task_stride

        if cutlass.const_expr(self._is_swizzled):
            padded_m = ((m + Int32(127)) // Int32(128)) * Int32(128)
            pad_rows = padded_m - m
            total_pad_words = pad_rows * Int32(self.k_tiles)
            pad_idx = Int32(bidx) * Int32(self.threads) + Int32(tidx)
            pad_stride = Int32(gdim) * Int32(self.threads)
            while pad_idx < total_pad_words:
                pad_row = m + (pad_idx // Int32(self.k_tiles))
                pad_tk = pad_idx % Int32(self.k_tiles)
                p_row32 = pad_row & Int32(31)
                p_row4 = (pad_row >> Int32(5)) & Int32(3)
                p_tile_m = pad_row >> Int32(7)
                pad_off = (
                    Int64(p_tile_m) * Int64(self.k_tiles * 512)
                    + Int64(pad_tk) * Int64(512)
                    + Int64(p_row32) * Int64(16)
                    + Int64(p_row4) * Int64(4)
                )
                st_global_u32(scale_base + pad_off, Uint32(0))
                pad_idx = pad_idx + pad_stride

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class FusedGeluTanhQuantMxfp8Key:
    """Process-wide program cache key (independent of dynamic token count ``M``)."""

    device_ordinal: int
    k: int
    input_dtype: str
    has_bias: bool
    bias_dtype: str | None
    scale_layout: str
    fast_math: bool
    use_pdl: bool
    threads: int


@dataclass(frozen=True)
class CompiledFusedGeluTanhQuantMxfp8:
    """Compiled carrier retaining exact b12x program identities."""

    key: FusedGeluTanhQuantMxfp8Key
    raw: object
    x_cute_dtype: type[cutlass.Numeric]
    bias_cute_dtype: type[cutlass.Numeric]
    scale_align: int


_PROGRAM_CACHE: dict[FusedGeluTanhQuantMxfp8Key, CompiledFusedGeluTanhQuantMxfp8] = {}
_PROGRAM_CACHE_LOCK = threading.RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled ``FusedGeluTanhQuantMxfp8Kernel`` programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def program_cache_size() -> int:
    """Return the current number of cached compiled programs."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


def _stream_is_capturing(stream: cuda.CUstream | None) -> bool:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True
    if stream is not None:
        res, status = cuda.cuStreamIsCapturing(stream)
        if (
            res != cuda.CUresult.CUDA_SUCCESS
            or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        ):
            return True
    return False


def compile_fused_gelu_tanh_quant_mxfp8(
    *,
    k: int,
    input_dtype: str | torch.dtype = "bf16",
    has_bias: bool = False,
    bias_dtype: str | torch.dtype | None = None,
    scale_layout: str = "linear",
    fast_math: bool = False,
    use_pdl: bool = False,
    threads: int = DEFAULT_THREADS,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> CompiledFusedGeluTanhQuantMxfp8:
    """Compile and cache ``FusedGeluTanhQuantMxfp8Kernel`` for static geometry/dtypes."""
    (
        k_int,
        in_dt,
        has_b,
        b_dt,
        layout,
        fm,
        pdl,
        th,
    ) = validate_gelu_tanh_mxfp8_config(
        k=k,
        input_dtype=input_dtype,
        has_bias=has_bias,
        bias_dtype=bias_dtype,
        scale_layout=scale_layout,
        fast_math=fast_math,
        use_pdl=use_pdl,
        threads=threads,
    )
    dev = _resolve_cuda_device(device)
    key = FusedGeluTanhQuantMxfp8Key(
        device_ordinal=int(dev.index),
        k=k_int,
        input_dtype=in_dt,
        has_bias=has_b,
        bias_dtype=b_dt,
        scale_layout=layout,
        fast_math=fm,
        use_pdl=pdl,
        threads=th,
    )
    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(key)
    if cached is not None:
        retain_program_carriers(cached)
        for prog in program_keys(cached):
            record_program(prog)
        return cached

    kernel = FusedGeluTanhQuantMxfp8Kernel(
        k=k_int,
        input_dtype=in_dt,
        has_bias=has_b,
        bias_dtype=b_dt,
        scale_layout=layout,
        fast_math=fm,
        use_pdl=pdl,
        threads=th,
    )
    spec_key = (
        k_int,
        in_dt,
        has_b,
        b_dt,
        layout,
        fm,
        pdl,
        th,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=spec_key)

    x_cute_dtype = _cute_dtype_from_name(in_dt)
    bias_cute_dtype = _cute_dtype_from_name(b_dt if has_b else None)
    scale_align = _scale_required_align(k_int, layout)

    with torch.cuda.device(dev):
        if _stream_is_capturing(stream):
            raise RuntimeError(
                "fused_gelu_tanh_quant_mxfp8 encountered a compile cache miss during "
                "CUDA Graph capture; pre-compile via "
                "compile_fused_gelu_tanh_quant_mxfp8(...) or PreparationSession "
                "before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        raw = b12x_compile(
            kernel,
            make_ptr(x_cute_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(bias_cute_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=scale_align),
            Int32(1),
            Int32(k_int),
            Int32(k_int),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_ID,
                FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_VERSION,
                spec_key,
            ),
        )
        if not planning() and not compile_only_launches_enabled():
            load_programs(raw)

    compiled = CompiledFusedGeluTanhQuantMxfp8(
        key=key,
        raw=raw,
        x_cute_dtype=x_cute_dtype,
        bias_cute_dtype=bias_cute_dtype,
        scale_align=scale_align,
    )
    attach_programs(compiled, raw)
    with _PROGRAM_CACHE_LOCK:
        entry = _PROGRAM_CACHE.setdefault(key, compiled)
    retain_program_carriers(entry)
    for prog in program_keys(entry):
        record_program(prog)
    return entry


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = int(tensor.data_ptr())
    elem_bytes = int(tensor.element_size())
    end = start + elem_bytes
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if size > 1:
            if stride < 0:
                raise ValueError("negative tensor strides are not supported")
            end += (int(size) - 1) * int(stride) * elem_bytes
    return (start, end)


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if not _spans_overlap(span_a, span_b):
        return False
    # Allow genuinely disjoint 2D column slices sharing one backing row stride.
    if (
        a.ndim == 2
        and b.ndim == 2
        and a.shape[0] == b.shape[0]
        and a.stride(1) == 1
        and b.stride(1) == 1
    ):
        rs_a = int(a.stride(0)) * int(a.element_size())
        rs_b = int(b.stride(0)) * int(b.element_size())
        if rs_a == rs_b and rs_a > 0:
            rb_a = int(a.shape[1]) * int(a.element_size())
            rb_b = int(b.shape[1]) * int(b.element_size())
            if rb_a <= rs_a and rb_b <= rs_a:
                mod_diff = (int(b.data_ptr()) - int(a.data_ptr())) % rs_a
                if rb_a <= mod_diff and mod_diff + rb_b <= rs_a:
                    return False
    return True


def _check_no_aliasing(
    *,
    x: torch.Tensor,
    bias: torch.Tensor | None,
    y_fp8: torch.Tensor,
    scale_out: torch.Tensor,
) -> None:
    """Reject any overlap between outputs and inputs or between distinct outputs."""
    inputs: list[tuple[str, torch.Tensor]] = [("x", x)]
    if bias is not None:
        inputs.append(("bias", bias))
    outputs: tuple[tuple[str, torch.Tensor], ...] = (
        ("y_fp8", y_fp8),
        ("scale_out", scale_out),
    )
    for out_name, out_t in outputs:
        for in_name, in_t in inputs:
            if _tensors_overlap(out_t, in_t):
                raise ValueError(f"output {out_name} must not overlap input {in_name}")
    if _tensors_overlap(y_fp8, scale_out):
        raise ValueError("outputs y_fp8 and scale_out must not overlap")


def _validate_2d_activation_layout(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
    expected_shape: tuple[int, int] | None,
    align_bytes: int,
    row_stride_align_bytes: int,
) -> tuple[int, int, int]:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in allowed_dtypes:
        raise TypeError(
            f"{name} must have dtype in {allowed_dtypes}, got {tensor.dtype}"
        )
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D [M, K], got shape {tuple(tensor.shape)}")
    m, k = int(tensor.shape[0]), int(tensor.shape[1])
    if expected_shape is not None and (m, k) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {(m, k)}")
    if m > _MAX_INT32 or k > _MAX_INT32:
        raise ValueError(f"{name} shape {(m, k)} exceeds Int32 domain")
    if tensor.numel() == 0:
        return m, k, k
    if tensor.stride(1) != 1:
        raise ValueError(
            f"{name} must have unit inner stride, got stride {tensor.stride()}"
        )
    row_stride = int(tensor.stride(0))
    if m > 1:
        if row_stride < k:
            raise ValueError(
                f"{name} must have non-overlapping positive row stride >= {k}, "
                f"got {row_stride}"
            )
        if row_stride > _MAX_INT32:
            raise ValueError(f"{name} row stride {row_stride} exceeds Int32 domain")
        if (row_stride * int(tensor.element_size())) % row_stride_align_bytes != 0:
            raise ValueError(
                f"{name} row stride in bytes must be divisible by "
                f"{row_stride_align_bytes}, got stride={row_stride}"
            )
    else:
        row_stride = k
    if int(tensor.data_ptr()) % align_bytes != 0:
        raise ValueError(
            f"{name} base pointer must be {align_bytes}-byte aligned, "
            f"got data_ptr={tensor.data_ptr()}"
        )
    return m, k, row_stride


def _validate_scale_tensor(
    scale_out: torch.Tensor,
    *,
    m: int,
    k: int,
    scale_layout: str,
    device: torch.device,
) -> None:
    if not isinstance(scale_out, torch.Tensor):
        raise TypeError(
            f"scale_out must be a torch.Tensor, got {type(scale_out).__name__}"
        )
    if scale_out.device != device:
        raise ValueError(f"scale_out must be on {device}, got {scale_out.device}")
    if scale_out.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError(
            f"scale_out must have dtype uint8 or float8_e8m0fnu, got {scale_out.dtype}"
        )
    groups_k = k // MXFP8_BLOCK_SIZE
    req_align = _scale_required_align(k, scale_layout)
    if scale_out.numel() > 0 and int(scale_out.data_ptr()) % req_align != 0:
        raise ValueError(
            f"scale_out must be {req_align}-byte aligned for layout {scale_layout!r}"
        )
    if scale_layout == "linear":
        if not scale_out.is_contiguous():
            raise ValueError("linear scale_out must be contiguous")
        if tuple(scale_out.shape) not in ((m, groups_k), (1, m, groups_k)):
            raise ValueError(
                f"linear scale_out must have shape {(m, groups_k)} or "
                f"{(1, m, groups_k)}, got {tuple(scale_out.shape)}"
            )
        return

    m_tiles = (m + 127) // 128
    k_tiles = (groups_k + 3) // 4
    physical_nbytes = m_tiles * k_tiles * 512
    shape = tuple(int(s) for s in scale_out.shape)
    if scale_out.ndim == 1 and scale_out.is_contiguous():
        if scale_out.numel() >= physical_nbytes:
            return
        raise ValueError(
            f"1D swizzled_128x4 scale_out requires at least {physical_nbytes} bytes, "
            f"got {scale_out.numel()}"
        )
    if scale_out.is_contiguous() and shape in (
        (m_tiles * 128, k_tiles * 4),
        (m_tiles, k_tiles, 32, 4, 4),
        (1, m_tiles, k_tiles, 32, 4, 4),
    ):
        return
    expected_6d = (32, 4, m_tiles, 4, k_tiles, 1)
    expected_stride = (16, 4, k_tiles * 512, 1, 512, m_tiles * k_tiles * 512)
    if shape == expected_6d:
        actual_stride = tuple(int(s) for s in scale_out.stride())
        if all(
            actual_stride[d] == expected_stride[d]
            for d in range(6)
            if expected_6d[d] > 1
        ):
            return
    raise ValueError(
        "swizzled_128x4 scale_out must be contiguous 1D (>= physical bytes), "
        f"2D {(m_tiles * 128, k_tiles * 4)}, 5D {(m_tiles, k_tiles, 32, 4, 4)}, "
        f"6D {(1, m_tiles, k_tiles, 32, 4, 4)}, or canonical dense-GEMM view "
        f"{expected_6d} with stride {expected_stride}; got shape={shape}, "
        f"stride={tuple(scale_out.stride())}"
    )


def _validate_bias_tensor(
    bias: torch.Tensor,
    *,
    k: int,
    device: torch.device,
) -> str:
    if not isinstance(bias, torch.Tensor):
        raise TypeError(f"bias must be a torch.Tensor, got {type(bias).__name__}")
    if bias.device != device:
        raise ValueError(f"bias must be on {device}, got {bias.device}")
    if bias.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"bias must have dtype bf16, fp16, or fp32, got {bias.dtype}")
    if bias.ndim != 1 or int(bias.shape[0]) != k or not bias.is_contiguous():
        raise ValueError(
            f"bias must be contiguous 1D [{k}], got shape {tuple(bias.shape)}"
        )
    if int(bias.data_ptr()) % 16 != 0:
        raise ValueError(
            f"bias base pointer must be 16-byte aligned, got data_ptr={bias.data_ptr()}"
        )
    return _normalize_bias_dtype(bias.dtype, has_bias=True, default_dtype="fp32")  # type: ignore[return-value]


@dataclass(frozen=True, kw_only=True)
class FusedGeluTanhQuantMxfp8Query:
    """Immutable preparation query metadata (never specializes on dynamic ``M``)."""

    k: int
    input_dtype: str
    has_bias: bool = False
    bias_dtype: str | None = None
    scale_layout: str = "linear"
    fast_math: bool = False
    use_pdl: bool = False
    threads: int = DEFAULT_THREADS

    def __post_init__(self) -> None:
        k_int, in_dt, has_b, b_dt, layout, fm, pdl, th = (
            validate_gelu_tanh_mxfp8_config(
                k=self.k,
                input_dtype=self.input_dtype,
                has_bias=self.has_bias,
                bias_dtype=self.bias_dtype,
                scale_layout=self.scale_layout,
                fast_math=self.fast_math,
                use_pdl=self.use_pdl,
                threads=self.threads,
            )
        )
        object.__setattr__(self, "k", k_int)
        object.__setattr__(self, "input_dtype", in_dt)
        object.__setattr__(self, "has_bias", has_b)
        object.__setattr__(self, "bias_dtype", b_dt)
        object.__setattr__(self, "scale_layout", layout)
        object.__setattr__(self, "fast_math", fm)
        object.__setattr__(self, "use_pdl", pdl)
        object.__setattr__(self, "threads", th)


FusedGeluTanhQuantMxfp8Config = BackendConfig
TUNING = make_fixed_contract(
    component_id=FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_ID,
    query_type=FusedGeluTanhQuantMxfp8Query,
    backend="cutedsl",
)
_validate_fixed_query = TUNING.validate_query


def _validate_query(query: FusedGeluTanhQuantMxfp8Query, device) -> None:
    _validate_fixed_query(query, device)
    validate_gelu_tanh_mxfp8_config(
        k=query.k,
        input_dtype=query.input_dtype,
        has_bias=query.has_bias,
        bias_dtype=query.bias_dtype,
        scale_layout=query.scale_layout,
        fast_math=query.fast_math,
        use_pdl=query.use_pdl,
        threads=query.threads,
    )


TUNING = replace(
    TUNING,
    query_schema_version=1,
    semantic_version=1,
    validate_query=_validate_query,
)


@program_cache(scope="preparation")
def _compile_for_preparation(
    query_payload: Mapping[str, object] | tuple[tuple[str, object], ...],
    ordinal: int,
) -> CompiledFusedGeluTanhQuantMxfp8:
    query = FusedGeluTanhQuantMxfp8Query(**dict(query_payload))
    return compile_fused_gelu_tanh_quant_mxfp8(
        k=query.k,
        input_dtype=query.input_dtype,
        has_bias=query.has_bias,
        bias_dtype=query.bias_dtype,
        scale_layout=query.scale_layout,
        fast_math=query.fast_math,
        use_pdl=query.use_pdl,
        threads=query.threads,
        device=ordinal,
    )


@dataclass(frozen=True)
class FusedGeluTanhQuantMxfp8State:
    """Prepared execution state bound to one CUDA device and static config."""

    query: FusedGeluTanhQuantMxfp8Query
    device: torch.device
    compiled: CompiledFusedGeluTanhQuantMxfp8
    sm_count: int

    @property
    def __b12x_dependencies__(self):
        return (self.compiled,)

    def run(
        self,
        x: torch.Tensor,
        y_fp8: torch.Tensor,
        scale_out: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        stream: cuda.CUstream | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.query
        expected_in_dtype = _torch_dtype_from_name(query.input_dtype)
        m, k, x_row_stride = _validate_2d_activation_layout(
            "x",
            x,
            device=self.device,
            allowed_dtypes=(expected_in_dtype,),
            expected_shape=None,
            align_bytes=16,
            row_stride_align_bytes=16,
        )
        if k != query.k:
            raise ValueError(f"x width {k} differs from prepared k={query.k}")
        if query.has_bias:
            if bias is None:
                raise ValueError("prepared plan requires bias tensor, got None")
            bias_dt = _validate_bias_tensor(bias, k=k, device=self.device)
            if bias_dt != query.bias_dtype:
                raise TypeError(
                    f"bias dtype {bias_dt!r} differs from prepared "
                    f"bias_dtype={query.bias_dtype!r}"
                )
        elif bias is not None:
            raise ValueError("prepared plan was compiled with has_bias=False")
        _, _, y_row_stride = _validate_2d_activation_layout(
            "y_fp8",
            y_fp8,
            device=self.device,
            allowed_dtypes=(torch.float8_e4m3fn,),
            expected_shape=(m, k),
            align_bytes=8,
            row_stride_align_bytes=8,
        )
        _validate_scale_tensor(
            scale_out,
            m=m,
            k=k,
            scale_layout=query.scale_layout,
            device=self.device,
        )
        _check_no_aliasing(x=x, bias=bias, y_fp8=y_fp8, scale_out=scale_out)
        if m == 0:
            return y_fp8, scale_out
        if compile_only_launches_enabled():
            for prog in program_keys(self.compiled):
                record_program(prog)
            return y_fp8, scale_out
        grid_x = compute_grid_x(
            m,
            k,
            threads=query.threads,
            sm_count=self.sm_count,
        )
        cu_stream = current_cuda_stream() if stream is None else stream
        bias_ptr_val = int(bias.data_ptr()) if bias is not None else int(x.data_ptr())
        launch_args = (
            make_ptr(
                self.compiled.x_cute_dtype,
                int(x.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                self.compiled.bias_cute_dtype,
                bias_ptr_val,
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                Uint8,
                int(y_fp8.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            make_ptr(
                Uint8,
                int(scale_out.data_ptr()),
                cute.AddressSpace.gmem,
                assumed_align=self.compiled.scale_align,
            ),
            Int32(m),
            Int32(x_row_stride),
            Int32(y_row_stride),
            Int32(grid_x),
            cu_stream,
        )
        with torch.cuda.device(self.device):
            run_compiled(self.compiled.raw, launch_args)
        return y_fp8, scale_out


def plan_fused_gelu_tanh_quant_mxfp8(
    query: FusedGeluTanhQuantMxfp8Query,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: FusedGeluTanhQuantMxfp8Config | None = None,
) -> Plan:
    """Declare a session-prepared ``FusedGeluTanhQuantMxfp8Kernel`` plan."""
    if not isinstance(query, FusedGeluTanhQuantMxfp8Query):
        raise TypeError("query must be FusedGeluTanhQuantMxfp8Query")
    if invocation:
        raise ValueError(
            "fused GELU(tanh) + MXFP8 semantics belong in FusedGeluTanhQuantMxfp8Query"
        )
    _validate_query(query, None)

    def materialize(selection, device):
        del selection
        if device.ordinal is None:
            raise RuntimeError(
                "fused GELU(tanh) + MXFP8 quantization requires a CUDA device"
            )
        compiled = _compile_for_preparation(
            TUNING.encode_query(query),
            device.ordinal,
        )
        load_programs(compiled)
        cuda_dev = torch.device("cuda", device.ordinal)
        sm_count = (
            int(device.identity.sm_count)
            if device.identity is not None
            else int(get_num_sm(cuda_dev))
        )
        return FusedGeluTanhQuantMxfp8State(
            query=query,
            device=cuda_dev,
            compiled=compiled,
            sm_count=sm_count,
        )

    return custom_plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(invocation),
        override=override,
        shared=True,
        compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.quantization.mxfp8._fused_gelu_tanh_quant_mxfp8:"
                "_compile_for_preparation",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        memory_requirements=lambda config, device: MemoryRequirements(),
        materialize=materialize,
    )


def fused_gelu_tanh_quant_mxfp8(
    x: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    y_fp8: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    scale_layout: str = "linear",
    fast_math: bool = False,
    use_pdl: bool = False,
    threads: int = DEFAULT_THREADS,
    stream: cuda.CUstream | None = None,
    compiled: CompiledFusedGeluTanhQuantMxfp8 | None = None,
    plan: Plan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused ungated ``GELU(tanh)`` + block-32 MXFP8 quantization on CUDA."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_cuda:
        raise ValueError(f"x must be a CUDA tensor, got device {x.device}")
    device = _resolve_cuda_device(x.device)

    if plan is not None:
        if compiled is not None:
            raise ValueError("pass at most one of plan or compiled")
        if y_fp8 is None or scale_out is None:
            raise ValueError(
                "prepared execution requires caller-owned y_fp8 and scale_out buffers"
            )
        state = require_prepared(plan, FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_ID, device)
        return state.run(x, y_fp8, scale_out, bias=bias, stream=stream)

    layout = _normalize_scale_layout(scale_layout)
    fm = _validate_strict_bool(fast_math, name="fast_math")
    pdl = _validate_strict_bool(use_pdl, name="use_pdl")
    th = _validate_strict_int(
        threads,
        name="threads",
        minimum=MIN_THREADS,
        maximum=MAX_THREADS,
        multiple_of=32,
    )

    m, k, x_row_stride = _validate_2d_activation_layout(
        "x",
        x,
        device=device,
        allowed_dtypes=(torch.bfloat16, torch.float16),
        expected_shape=None,
        align_bytes=16,
        row_stride_align_bytes=16,
    )
    _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    in_dt = _normalize_input_dtype(x.dtype)
    has_b = bias is not None
    b_dt = _validate_bias_tensor(bias, k=k, device=device) if bias is not None else None

    if y_fp8 is None:
        y_fp8 = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    _, _, y_row_stride = _validate_2d_activation_layout(
        "y_fp8",
        y_fp8,
        device=device,
        allowed_dtypes=(torch.float8_e4m3fn,),
        expected_shape=(m, k),
        align_bytes=8,
        row_stride_align_bytes=8,
    )
    if scale_out is None:
        scale_out = torch.empty(
            mxfp8_scale_shape(m, k, layout),
            dtype=torch.uint8,
            device=device,
        )
    _validate_scale_tensor(
        scale_out,
        m=m,
        k=k,
        scale_layout=layout,
        device=device,
    )
    _check_no_aliasing(x=x, bias=bias, y_fp8=y_fp8, scale_out=scale_out)

    expected_key = FusedGeluTanhQuantMxfp8Key(
        device_ordinal=int(device.index),
        k=k,
        input_dtype=in_dt,
        has_bias=has_b,
        bias_dtype=b_dt,
        scale_layout=layout,
        fast_math=fm,
        use_pdl=pdl,
        threads=th,
    )
    if compiled is not None:
        if not isinstance(compiled, CompiledFusedGeluTanhQuantMxfp8):
            raise TypeError(
                "compiled must be CompiledFusedGeluTanhQuantMxfp8, "
                f"got {type(compiled).__name__}"
            )
        if compiled.key != expected_key:
            raise ValueError(
                f"compiled key {compiled.key} does not match call {expected_key}"
            )
        prog_entry = compiled
        retain_program_carriers(prog_entry)
    else:
        prog_entry = compile_fused_gelu_tanh_quant_mxfp8(
            k=k,
            input_dtype=in_dt,
            has_bias=has_b,
            bias_dtype=b_dt,
            scale_layout=layout,
            fast_math=fm,
            use_pdl=pdl,
            threads=th,
            device=device,
            stream=stream,
        )

    if compile_only_launches_enabled():
        for prog in program_keys(prog_entry):
            record_program(prog)
        return y_fp8, scale_out

    if m == 0:
        return y_fp8, scale_out

    sm_count = int(get_num_sm(device))
    grid_x = compute_grid_x(m, k, threads=th, sm_count=sm_count)
    cu_stream = current_cuda_stream() if stream is None else stream
    bias_ptr_val = int(bias.data_ptr()) if bias is not None else int(x.data_ptr())
    launch_args = (
        make_ptr(
            prog_entry.x_cute_dtype,
            int(x.data_ptr()),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            prog_entry.bias_cute_dtype,
            bias_ptr_val,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            Uint8,
            int(y_fp8.data_ptr()),
            cute.AddressSpace.gmem,
            assumed_align=8,
        ),
        make_ptr(
            Uint8,
            int(scale_out.data_ptr()),
            cute.AddressSpace.gmem,
            assumed_align=prog_entry.scale_align,
        ),
        Int32(m),
        Int32(x_row_stride),
        Int32(y_row_stride),
        Int32(grid_x),
        cu_stream,
    )
    with torch.cuda.device(device):
        run_compiled(prog_entry.raw, launch_args)
    return y_fp8, scale_out


def fused_gelu_tanh_quant_mxfp8_reference(
    x: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    scale_layout: str = "linear",
    scale_dtype: torch.dtype = torch.uint8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for ungated GELU(tanh) + block-32 MXFP8 quantization.

    Runs on CPU or CUDA and matches ``FusedGeluTanhQuantMxfp8Kernel`` scale
    semantics bit-for-bit, including ``swizzled_128x4`` zero-padded regions.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got shape {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"x must have dtype bf16 or fp16, got {x.dtype}")
    if scale_dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError(
            f"scale_dtype must be uint8 or float8_e8m0fnu, got {scale_dtype}"
        )
    layout = _normalize_scale_layout(scale_layout)
    m, k = int(x.shape[0]), int(x.shape[1])
    _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError(f"bias must be a torch.Tensor, got {type(bias).__name__}")
        if bias.device != x.device:
            raise ValueError(f"bias must be on {x.device}, got {bias.device}")
        if bias.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(
                f"bias must have dtype bf16, fp16, or fp32, got {bias.dtype}"
            )
        if bias.ndim != 1 or int(bias.shape[0]) != k:
            raise ValueError(f"bias must have shape ({k},), got {tuple(bias.shape)}")

    if m == 0:
        y_empty = torch.empty((0, k), dtype=torch.float8_e4m3fn, device=x.device)
        s_empty = torch.empty(
            mxfp8_scale_shape(0, k, layout),
            dtype=scale_dtype,
            device=x.device,
        )
        return y_empty, s_empty

    v = x.to(torch.float32)
    if bias is not None:
        v = v + bias.to(torch.float32).unsqueeze(0)
    y_f32 = F.gelu(v, approximate="tanh")

    groups_k = k // MXFP8_BLOCK_SIZE
    blocked = y_f32.reshape(m, groups_k, MXFP8_BLOCK_SIZE)
    max_abs = blocked.abs().amax(dim=-1)
    _, scale_u8 = pow2_ceil_ue8m0_torch(max_abs * (1.0 / FLOAT8_E4M3_MAX))
    scale_u8 = torch.where(
        (max_abs == 0.0) | (scale_u8 == 0),
        torch.full_like(scale_u8, UE8M0_ZERO_SCALE_BYTE),
        scale_u8.clamp(max=UE8M0_MAX_FINITE_BYTE),
    )
    inv_scale = torch.where(
        scale_u8 == UE8M0_MAX_FINITE_BYTE,
        torch.full_like(max_abs, 2.0**-127),
        ((254 - scale_u8.to(torch.int32)) << 23).view(torch.float32),
    )
    y_fp8 = (
        (blocked * inv_scale.unsqueeze(-1))
        .clamp(-FLOAT8_E4M3_MAX, FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(m, k)
        .contiguous()
    )
    if layout == "swizzled_128x4":
        scale_u8 = swizzle_block_scale(scale_u8)
    else:
        scale_u8 = scale_u8.contiguous()
    scale_out = scale_u8.view(scale_dtype)
    return y_fp8, scale_out


def dequantize_mxfp8(
    y_fp8: torch.Tensor,
    scale: torch.Tensor,
    *,
    scale_layout: str = "linear",
) -> torch.Tensor:
    """Dequantize MXFP8 ``[M, K]`` E4M3 values with ``linear`` or ``swizzled_128x4`` UE8M0 scales."""
    if y_fp8.ndim != 2 or y_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"y_fp8 must be 2D float8_e4m3fn, got shape={tuple(y_fp8.shape)}, "
            f"dtype={y_fp8.dtype}"
        )
    layout = _normalize_scale_layout(scale_layout)
    m, k = int(y_fp8.shape[0]), int(y_fp8.shape[1])
    _validate_strict_int(
        k,
        name="k",
        minimum=MXFP8_BLOCK_SIZE,
        maximum=_MAX_INT32,
        multiple_of=MXFP8_BLOCK_SIZE,
    )
    if m == 0:
        return torch.empty((0, k), dtype=torch.float32, device=y_fp8.device)
    groups_k = k // MXFP8_BLOCK_SIZE
    scale_u8 = scale.view(torch.uint8)
    if layout == "linear":
        if scale_u8.ndim == 3 and scale_u8.shape[0] == 1:
            scale_u8 = scale_u8[0]
        if tuple(scale_u8.shape) != (m, groups_k):
            raise ValueError(
                f"linear scale shape mismatch: expected {(m, groups_k)}, "
                f"got {tuple(scale_u8.shape)}"
            )
        linear_u8 = scale_u8
    else:
        m_tiles = (m + 127) // 128
        k_tiles = (groups_k + 3) // 4
        if scale_u8.ndim == 6 and tuple(scale_u8.shape) == (
            32,
            4,
            m_tiles,
            4,
            k_tiles,
            1,
        ):
            unswizzled = (
                scale_u8.permute(5, 2, 1, 0, 4, 3)
                .contiguous()
                .reshape(m_tiles * 128, k_tiles * 4)
            )
        else:
            physical = scale_u8.contiguous().reshape(-1)[: m_tiles * k_tiles * 512]
            unswizzled = (
                physical.reshape(m_tiles, k_tiles, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .contiguous()
                .reshape(m_tiles * 128, k_tiles * 4)
            )
        linear_u8 = unswizzled[:m, :groups_k]
    scale_f32 = torch.exp2(linear_u8.to(torch.float32) - 127.0)
    scale_f32 = torch.where(linear_u8 == 0, torch.zeros_like(scale_f32), scale_f32)
    return (
        y_fp8.to(torch.float32).reshape(m, groups_k, MXFP8_BLOCK_SIZE)
        * scale_f32.unsqueeze(-1)
    ).reshape(m, k)


__all__ = [
    "CompiledFusedGeluTanhQuantMxfp8",
    "DEFAULT_THREADS",
    "DIT_FFN_WIDTHS",
    "FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_ID",
    "FUSED_GELU_TANH_QUANT_MXFP8_COMPILE_VERSION",
    "FusedGeluTanhQuantMxfp8Config",
    "FusedGeluTanhQuantMxfp8Kernel",
    "FusedGeluTanhQuantMxfp8Key",
    "FusedGeluTanhQuantMxfp8Query",
    "FusedGeluTanhQuantMxfp8State",
    "GELU_CUBIC_COEFF",
    "GELU_SQRT_2_OVER_PI",
    "MXFP8_BLOCK_SIZE",
    "SUPPORTED_BIAS_DTYPES",
    "SUPPORTED_INPUT_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "TUNING",
    "UE8M0_MAX_FINITE_BYTE",
    "UE8M0_ZERO_SCALE_BYTE",
    "clear_caches",
    "compile_fused_gelu_tanh_quant_mxfp8",
    "compute_grid_x",
    "dequantize_mxfp8",
    "fused_gelu_tanh_quant_mxfp8",
    "fused_gelu_tanh_quant_mxfp8_reference",
    "is_supported",
    "mxfp8_dense_mma_scale_shape",
    "mxfp8_scale_nbytes",
    "mxfp8_scale_shape",
    "plan_fused_gelu_tanh_quant_mxfp8",
    "program_cache_size",
    "validate_gelu_tanh_mxfp8_config",
]
