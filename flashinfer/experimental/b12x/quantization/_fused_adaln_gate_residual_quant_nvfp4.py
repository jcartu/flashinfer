# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused AdaLN gate + residual + norm -> NVFP4.

Collapses an entire DiT inter-sublayer boundary into a single SM120 CTA-per-row
kernel, eliminating 3-4 separate kernel launches and two full ``[M, D]``
BF16/FP16 global-memory round-trips:

  1. Gated residual update in FP32:
     ``h = residual + gate * (sublayer + optional_bias_1d)``,
     writing ``residual_out`` in ``residual.dtype`` (exact-buffer in-place
     ``residual_out is residual`` or out-of-place).
  2. Next-block FP32 normalization (``norm_mode in ("rms", "layer")``):
     exact FP32 RMSNorm or anchor-shifted Chan parallel Welford FP32 LayerNorm
     (using exact ``sqrt`` + ``div.rn.f32`` when ``fast_math=False``) plus
     optional affine ``weight`` and ``bias``.
  3. Optional next-block AdaLN modulation:
     ``y = norm(h) * (1.0 + next_scale) + next_shift`` with ``next_scale`` /
     ``next_shift`` broadcastable from ``[B, D]`` over ``S = M // B`` or
     per-row ``[M, D]``.
  4. Inline register-level block-16 NVFP4 quantization via hardware
     ``cvt.rn.satfinite.e2m1x2.f32`` (2-per-``uint8`` packed ``[M, D // 2]`` +
     ``fp8_e4m3fn`` block-16 scales + static FP32 ``global_scale``), matching
     shipping ``b12x.quantization.nvfp4`` rounding, zero-sign canonicalization,
     zero-block handling, and both ``"linear"`` and 128x4 MMA ``"swizzled"``
     scale layouts with deterministic M-padding and K-tail zeroing.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass import const_expr
import torch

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
from b12x._lib.intrinsics.constants import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    SF_VEC_SIZE,
)
from b12x._lib.intrinsics.conversion import (
    cvt_f32_to_e4m3,
    f16x2_to_f32x2,
    fp8_e4m3_to_f32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import (
    align_up,
    cvt_f32_to_bf16_bits,
    div_rn_f32,
    fmax_f32,
    fmin_f32,
    rcp_approx_ftz,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_u16,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u16,
    st_global_u64,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import (
    max_abs_16,
    quantize_and_pack_16_div_rn,
    quantize_block_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID = (
    "quantization.fused_adaln_gate_residual_quant_nvfp4"
)
FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_VERSION = 1
PDL_ENV_VAR = "B12X_FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_PDL"

SF_BLOCK_SIZE = SF_VEC_SIZE
MMA_TILE_M = 128
MMA_TILE_K_SF = 4

SUPPORTED_NORM_MODES = ("rms", "layer")
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled")
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_PARAM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
SUPPORTED_FP4_DTYPES = (torch.uint8, torch.float4_e2m1fn_x2)
SUPPORTED_SCALE_DTYPES = (torch.float8_e4m3fn, torch.uint8)

_INT32_MAX = (1 << 31) - 1
MAX_HIDDEN_SIZE = 1 << 24  # Exact FP32 integer domain for hidden_size / Welford count
_F32_MIN_NORMAL = 2.0**-126
_F32_MAX = 3.4028234663852886e38
_MAX_DEVICE_ORDINAL = 127  # c10::DeviceIndex is signed int8 (max 127).
_MAX_REG_CACHE_BLOCKS = 2
_ASCII_DIGITS = frozenset("0123456789")
_INVALID_DEVICE = object()

_DTYPE_TO_TAG: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}
_TAG_TO_CUTE_DTYPE = {
    "bf16": BFloat16,
    "fp16": Float16,
    "fp32": Float32,
    "none": Float32,
}
_TAG_TO_ELEM_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
    "none": 4,
}


def _one_tensor(ptr: cute.Pointer) -> cute.Tensor:
    return cute.make_tensor(ptr, cute.make_layout((1,)))


@cute.jit
def _canonicalize_fp4_zero_signs_u32(packed: Uint32) -> Uint32:
    """Clear the sign bit on FP4 nibbles whose magnitude bits are all zero."""
    magnitude = packed & Uint32(0x77777777)
    nonzero = magnitude | (magnitude >> Uint32(1)) | (magnitude >> Uint32(2))
    nonzero = nonzero & Uint32(0x11111111)
    return packed & (Uint32(0x77777777) | (nonzero << Uint32(3)))


def _require_strict_int(value: Any, *, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int (not bool), got {value!r}")
    return value


def _require_strict_bool(value: Any, *, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


def _require_valid_eps(eps: Any) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"eps must be a positive normal FP32 float, got {eps!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or not (_F32_MIN_NORMAL <= eps_f <= _F32_MAX):
        raise ValueError(f"eps must be a positive normal FP32 float, got {eps!r}")
    return eps_f


def _parse_cuda_device_str(text: str) -> torch.device | object:
    """Strictly parse 'cuda' or 'cuda:<ordinal>' without signed-int8 wrap."""
    if text == "cuda":
        return torch.device("cuda")
    if not text.startswith("cuda:"):
        return _INVALID_DEVICE
    suffix = text[5:]
    if not suffix or len(suffix) > 3:
        return _INVALID_DEVICE
    if any(ch not in _ASCII_DIGITS for ch in suffix):
        return _INVALID_DEVICE
    if len(suffix) > 1 and suffix[0] == "0":
        return _INVALID_DEVICE
    ordinal = int(suffix)
    if ordinal < 0 or ordinal > _MAX_DEVICE_ORDINAL:
        return _INVALID_DEVICE
    return torch.device("cuda", ordinal)


def _parse_cuda_device_arg(
    device: torch.device | str | int | None,
) -> torch.device | None | object:
    """Validate device argument before calling torch.device() to avoid wrap."""
    if device is None:
        return None
    if isinstance(device, bool):
        return _INVALID_DEVICE
    if isinstance(device, int):
        if device < 0 or device > _MAX_DEVICE_ORDINAL:
            return _INVALID_DEVICE
        return torch.device("cuda", device)
    if isinstance(device, str):
        return _parse_cuda_device_str(device)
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
    is_deferred: bool,
) -> tuple[torch.device, int]:
    parsed = _parse_cuda_device_arg(device)
    if parsed is _INVALID_DEVICE:
        raise ValueError(
            "device must be None, a CUDA torch.device, 'cuda', 'cuda:<0..127>', "
            f"or an int in [0, {_MAX_DEVICE_ORDINAL}], got {device!r}"
        )
    if parsed is None or parsed.index is None:
        if not torch.cuda.is_available():
            if is_deferred:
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
    try:
        return bool(default_is_supported(parsed))
    except Exception:
        return False


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(device, env_var=PDL_ENV_VAR, default=False)
        )
    return _require_strict_bool(use_pdl, name="use_pdl")


def _normalize_in_dtype_tag(dtype: torch.dtype | str, *, name: str) -> str:
    if isinstance(dtype, torch.dtype):
        if dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"{name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
        return _DTYPE_TO_TAG[dtype]
    if isinstance(dtype, str) and dtype in ("bf16", "fp16"):
        return dtype
    raise ValueError(f"{name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}")


def _normalize_param_dtype_tag(
    dtype: torch.dtype | str | None,
    *,
    in_dtype_tag: str,
    name: str,
    allow_none: bool,
) -> str:
    if dtype is None or dtype == "none":
        if allow_none:
            return "none"
        raise ValueError(f"{name} cannot be None")
    if isinstance(dtype, torch.dtype):
        tag = _DTYPE_TO_TAG.get(dtype)
    elif isinstance(dtype, str) and dtype in ("bf16", "fp16", "fp32"):
        tag = dtype
    else:
        tag = None
    if tag is None or tag not in (in_dtype_tag, "fp32"):
        raise ValueError(
            f"{name} dtype {dtype!r} must match input dtype {in_dtype_tag!r} or 'fp32'"
        )
    return tag


def _select_cta_threads(hidden_size: int) -> int:
    num_blocks = hidden_size // SF_BLOCK_SIZE
    if num_blocks <= 32:
        return 32
    if num_blocks <= 64:
        return 64
    if num_blocks <= 128:
        return 128
    return 256


def validate_geometry(
    *,
    hidden_size: int,
    in_dtype: torch.dtype | str = torch.bfloat16,
    norm_mode: str = "layer",
    gate_dtype: torch.dtype | str | None = None,
    bias_1d_dtype: torch.dtype | str | None = None,
    weight_dtype: torch.dtype | str | None = None,
    bias_dtype: torch.dtype | str | None = None,
    next_scale_dtype: torch.dtype | str | None = None,
    next_shift_dtype: torch.dtype | str | None = None,
    scale_layout: str = "swizzled",
    use_pdl: bool = False,
    fast_math: bool = False,
    vec_io: bool = True,
) -> tuple[int, str, str, str, str, str, str, str, str, str, bool, bool, bool]:
    """Validate and canonicalize static kernel configuration arguments."""
    d = _require_strict_int(hidden_size, name="hidden_size")
    if d <= 0 or d > MAX_HIDDEN_SIZE:
        raise ValueError(
            f"hidden_size must be in [1, {MAX_HIDDEN_SIZE}], got {hidden_size!r}"
        )
    if d % SF_BLOCK_SIZE != 0:
        raise ValueError(f"hidden_size must be a multiple of {SF_BLOCK_SIZE}, got {d}")
    cols_sf = d // SF_BLOCK_SIZE
    cols_sf_padded = align_up(cols_sf, MMA_TILE_K_SF)
    if cols_sf_padded > _INT32_MAX:
        raise ValueError(f"padded scale columns {cols_sf_padded} exceed Int32 domain")

    in_tag = _normalize_in_dtype_tag(in_dtype, name="in_dtype")
    if type(norm_mode) is not str or norm_mode not in SUPPORTED_NORM_MODES:
        raise ValueError(
            f"norm_mode must be one of {SUPPORTED_NORM_MODES}, got {norm_mode!r}"
        )
    gate_tag = _normalize_param_dtype_tag(
        in_tag if gate_dtype is None else gate_dtype,
        in_dtype_tag=in_tag,
        name="gate_dtype",
        allow_none=False,
    )
    b1d_tag = _normalize_param_dtype_tag(
        bias_1d_dtype, in_dtype_tag=in_tag, name="bias_1d_dtype", allow_none=True
    )
    w_tag = _normalize_param_dtype_tag(
        weight_dtype, in_dtype_tag=in_tag, name="weight_dtype", allow_none=True
    )
    b_tag = _normalize_param_dtype_tag(
        bias_dtype, in_dtype_tag=in_tag, name="bias_dtype", allow_none=True
    )
    nsc_tag = _normalize_param_dtype_tag(
        next_scale_dtype,
        in_dtype_tag=in_tag,
        name="next_scale_dtype",
        allow_none=True,
    )
    nsh_tag = _normalize_param_dtype_tag(
        next_shift_dtype,
        in_dtype_tag=in_tag,
        name="next_shift_dtype",
        allow_none=True,
    )

    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    pdl_flag = _require_strict_bool(use_pdl, name="use_pdl")
    fm_flag = _require_strict_bool(fast_math, name="fast_math")
    vec_flag = _require_strict_bool(vec_io, name="vec_io")
    return (
        d,
        in_tag,
        norm_mode,
        gate_tag,
        b1d_tag,
        w_tag,
        b_tag,
        nsc_tag,
        nsh_tag,
        scale_layout,
        pdl_flag,
        fm_flag,
        vec_flag,
    )


def scale_storage_shape(
    m: int,
    d: int,
    *,
    scale_layout: str = "swizzled",
) -> tuple[int, int]:
    """Return the canonical 2D scale-factor storage shape for ``(m, d)``."""
    m_i = _require_strict_int(m, name="m")
    d_i = _require_strict_int(d, name="d")
    if m_i < 0 or m_i > _INT32_MAX:
        raise ValueError(f"m must be in [0, {_INT32_MAX}], got {m!r}")
    if d_i <= 0 or d_i > MAX_HIDDEN_SIZE or d_i % SF_BLOCK_SIZE != 0:
        raise ValueError(
            f"d must be a positive multiple of {SF_BLOCK_SIZE} <= {MAX_HIDDEN_SIZE}, got {d!r}"
        )
    if type(scale_layout) is not str or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    cols_sf = d_i // SF_BLOCK_SIZE
    if scale_layout == "linear":
        return (m_i, cols_sf)
    rows_padded = align_up(m_i, MMA_TILE_M) if m_i > 0 else 0
    cols_padded = align_up(cols_sf, MMA_TILE_K_SF)
    if rows_padded > _INT32_MAX:
        raise ValueError(
            f"padded row count align_up({m_i}, {MMA_TILE_M}) = {rows_padded} "
            f"exceeds signed Int32 limit ({_INT32_MAX})"
        )
    if cols_padded > _INT32_MAX:
        raise ValueError(
            f"padded scale columns {cols_padded} exceed signed Int32 limit ({_INT32_MAX})"
        )
    return (rows_padded, cols_padded)


def allocate_outputs(
    m: int,
    d: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    scale_layout: str = "swizzled",
    device: torch.device | str = "cuda",
    fp4_dtype: torch.dtype = torch.uint8,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate caller-owned ``(residual_out, out_fp4, out_scales)`` buffers."""
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    if fp4_dtype not in SUPPORTED_FP4_DTYPES:
        raise ValueError(
            f"fp4_dtype must be one of {SUPPORTED_FP4_DTYPES}, got {fp4_dtype!r}"
        )
    if scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise ValueError(
            f"scale_dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}"
        )
    s_shape = scale_storage_shape(m, d, scale_layout=scale_layout)
    residual_out = torch.empty((m, d), dtype=dtype, device=device)
    out_fp4 = torch.empty((m, d // 2), dtype=fp4_dtype, device=device)
    out_scales = torch.empty(s_shape, dtype=scale_dtype, device=device)
    return residual_out, out_fp4, out_scales


class FusedAdaLnGateResidualQuantNvfp4Kernel:
    """Single-launch SM120 CuTe-DSL gated residual + norm + AdaLN -> NVFP4 kernel."""

    def __init__(
        self,
        *,
        hidden_size: int,
        in_dtype: torch.dtype | str = torch.bfloat16,
        norm_mode: str = "layer",
        gate_dtype: torch.dtype | str | None = None,
        bias_1d_dtype: torch.dtype | str | None = None,
        weight_dtype: torch.dtype | str | None = None,
        bias_dtype: torch.dtype | str | None = None,
        next_scale_dtype: torch.dtype | str | None = None,
        next_shift_dtype: torch.dtype | str | None = None,
        scale_layout: str = "swizzled",
        use_pdl: bool = False,
        fast_math: bool = False,
        vec_io: bool = True,
    ) -> None:
        (
            d,
            in_tag,
            nmode,
            gate_tag,
            b1d_tag,
            w_tag,
            b_tag,
            nsc_tag,
            nsh_tag,
            layout,
            pdl_flag,
            fm_flag,
            vec_flag,
        ) = validate_geometry(
            hidden_size=hidden_size,
            in_dtype=in_dtype,
            norm_mode=norm_mode,
            gate_dtype=gate_dtype,
            bias_1d_dtype=bias_1d_dtype,
            weight_dtype=weight_dtype,
            bias_dtype=bias_dtype,
            next_scale_dtype=next_scale_dtype,
            next_shift_dtype=next_shift_dtype,
            scale_layout=scale_layout,
            use_pdl=use_pdl,
            fast_math=fast_math,
            vec_io=vec_io,
        )
        self.hidden_size = d
        self.num_blocks = d // SF_BLOCK_SIZE
        self.cols_sf_padded = (
            align_up(self.num_blocks, MMA_TILE_K_SF)
            if layout == "swizzled"
            else self.num_blocks
        )
        self.k_tiles = self.cols_sf_padded // MMA_TILE_K_SF
        self.in_dtype = in_tag
        self.norm_mode = nmode
        self.gate_dtype = gate_tag
        self.bias_1d_dtype = b1d_tag
        self.weight_dtype = w_tag
        self.bias_dtype = b_tag
        self.next_scale_dtype = nsc_tag
        self.next_shift_dtype = nsh_tag
        self.has_bias_1d = b1d_tag != "none"
        self.has_weight = w_tag != "none"
        self.has_bias = b_tag != "none"
        self.has_next_scale = nsc_tag != "none"
        self.has_next_shift = nsh_tag != "none"
        self.scale_layout = layout
        self.use_pdl = pdl_flag
        self.fast_math = fm_flag
        self.vec_io = vec_flag

        self.threads_per_cta = _select_cta_threads(d)
        self.num_warps = self.threads_per_cta // 32
        self.warp_reduce_steps = int(math.log2(self.num_warps))
        self.blocks_per_thread = (
            self.num_blocks + self.threads_per_cta - 1
        ) // self.threads_per_cta
        self.cache_in_regs = self.blocks_per_thread <= _MAX_REG_CACHE_BLOCKS

    @cute.jit
    def __call__(
        self,
        residual_ptr: cute.Pointer,
        sublayer_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        bias_1d_ptr: cute.Pointer,
        residual_out_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        next_scale_ptr: cute.Pointer,
        next_shift_ptr: cute.Pointer,
        global_scale_ptr: cute.Pointer,
        out_fp4_ptr: cute.Pointer,
        out_scales_ptr: cute.Pointer,
        m: Int32,
        gate_seq_len: Int32,
        mod_seq_len: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        if const_expr(self.scale_layout == "swizzled"):
            grid_x = ((m + Int32(MMA_TILE_M - 1)) // Int32(MMA_TILE_M)) * Int32(
                MMA_TILE_M
            )
        else:
            grid_x = m
        self.kernel(
            _one_tensor(residual_ptr),
            _one_tensor(sublayer_ptr),
            _one_tensor(gate_ptr),
            _one_tensor(bias_1d_ptr),
            _one_tensor(residual_out_ptr),
            _one_tensor(weight_ptr),
            _one_tensor(bias_ptr),
            _one_tensor(next_scale_ptr),
            _one_tensor(next_shift_ptr),
            _one_tensor(global_scale_ptr),
            _one_tensor(out_fp4_ptr),
            _one_tensor(out_scales_ptr),
            m,
            gate_seq_len,
            mod_seq_len,
            eps,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_scalar_f32(
        self,
        src: cute.Tensor,
        elem_idx: Int64,
        dtype_tag: cutlass.Constexpr[str],
    ) -> Float32:
        """Coherent scalar load using only side-effecting ld.global.{u16,f32}."""
        addr = get_ptr_as_int64(src, elem_idx)
        if const_expr(dtype_tag == "bf16"):
            raw_u32 = Uint32(ld_global_u16(addr))
            return u32_as_f32(raw_u32 << Uint32(16))
        if const_expr(dtype_tag == "fp16"):
            v0, _ = f16x2_to_f32x2(Uint32(ld_global_u16(addr)))
            return v0
        return ld_global_f32(addr)

    @cute.jit
    def _load_block16_f32(
        self,
        src: cute.Tensor,
        base_elem: Int64,
        dtype_tag: cutlass.Constexpr[str],
    ) -> cute.Tensor:
        out = cute.make_rmem_tensor((16,), Float32)
        if const_expr(self.vec_io):
            if const_expr(dtype_tag == "fp32"):
                for g in cutlass.range_constexpr(4):
                    v0, v1, v2, v3 = ld_global_v4_f32(
                        get_ptr_as_int64(src, base_elem + Int64(g * 4))
                    )
                    out[g * 4 + 0] = v0
                    out[g * 4 + 1] = v1
                    out[g * 4 + 2] = v2
                    out[g * 4 + 3] = v3
            else:
                for half in cutlass.range_constexpr(2):
                    w0, w1, w2, w3 = ld_global_v4_u32(
                        get_ptr_as_int64(src, base_elem + Int64(half * 8))
                    )
                    words = cute.make_rmem_tensor((4,), Uint32)
                    words[0] = w0
                    words[1] = w1
                    words[2] = w2
                    words[3] = w3
                    for j in cutlass.range_constexpr(4):
                        if const_expr(dtype_tag == "bf16"):
                            f0, f1 = bfloat2_to_float2_scaled(words[j], Float32(1.0))
                        else:
                            f0, f1 = f16x2_to_f32x2(words[j])
                        out[half * 8 + j * 2 + 0] = f0
                        out[half * 8 + j * 2 + 1] = f1
        else:
            for e in cutlass.range_constexpr(16):
                out[e] = self._load_scalar_f32(src, base_elem + Int64(e), dtype_tag)
        return out

    @cute.jit
    def _store_block16_in_dtype(
        self,
        dst: cute.Tensor,
        base_elem: Int64,
        vals: cute.Tensor,
    ) -> None:
        if const_expr(self.vec_io):
            for half in cutlass.range_constexpr(2):
                pw = cute.make_rmem_tensor((4,), Uint32)
                for j in cutlass.range_constexpr(4):
                    v0 = vals[half * 8 + j * 2 + 0]
                    v1 = vals[half * 8 + j * 2 + 1]
                    if const_expr(self.in_dtype == "bf16"):
                        pw[j] = pack_f32x2_to_bf16x2(v0, v1)
                    else:
                        pw[j] = pack_f32x2_to_f16x2(v0, v1)
                st_global_v4_u32(
                    get_ptr_as_int64(dst, base_elem + Int64(half * 8)),
                    pw[0],
                    pw[1],
                    pw[2],
                    pw[3],
                )
        else:
            for e in cutlass.range_constexpr(16):
                addr = get_ptr_as_int64(dst, base_elem + Int64(e))
                v = vals[e]
                if const_expr(self.in_dtype == "bf16"):
                    st_global_u16(addr, cvt_f32_to_bf16_bits(v))
                else:
                    st_global_u16(addr, pack_f32x2_to_f16x2(v, Float32(0.0)))

    @cute.jit
    def _load_gated_residual_block16(
        self,
        residual: cute.Tensor,
        sublayer: cute.Tensor,
        gate: cute.Tensor,
        bias_1d: cute.Tensor,
        row_base: Int64,
        gate_base: Int64,
        col0: Int64,
    ) -> cute.Tensor:
        elem0 = row_base + col0
        r_blk = self._load_block16_f32(residual, elem0, self.in_dtype)
        s_blk = self._load_block16_f32(sublayer, elem0, self.in_dtype)
        g_blk = self._load_block16_f32(gate, gate_base + col0, self.gate_dtype)
        if const_expr(self.has_bias_1d):
            b1d_blk = self._load_block16_f32(bias_1d, col0, self.bias_1d_dtype)
            for e in cutlass.range_constexpr(16):
                s_blk[e] = s_blk[e] + b1d_blk[e]
        h_blk = cute.make_rmem_tensor((16,), Float32)
        for e in cutlass.range_constexpr(16):
            h_blk[e] = r_blk[e] + g_blk[e] * s_blk[e]
        return h_blk

    @cute.jit
    def _store_packed_fp4_block(
        self,
        out_fp4: cute.Tensor,
        row: Int32,
        blk: Int32,
        packed64: Uint64,
    ) -> None:
        byte_off = Int64(row) * Int64(self.hidden_size // 2) + Int64(blk) * Int64(8)
        addr = get_ptr_as_int64(out_fp4, byte_off)
        if const_expr(self.vec_io):
            st_global_u64(addr, packed64)
        else:
            for bi in cutlass.range_constexpr(8):
                bval = Uint8((packed64 >> Uint64(bi * 8)) & Uint64(0xFF))
                st_global_u8(addr + Int64(bi), bval)

    @cute.jit
    def _scale_flat_offset(self, row: Int32, sf_col: Int32) -> Int64:
        if const_expr(self.scale_layout == "swizzled"):
            row_tile = row // Int32(MMA_TILE_M)
            row_in_tile = row - row_tile * Int32(MMA_TILE_M)
            im = row_in_tile // Int32(32)
            om = row_in_tile - im * Int32(32)
            ktile = sf_col // Int32(MMA_TILE_K_SF)
            ik = sf_col - ktile * Int32(MMA_TILE_K_SF)
            tile_idx = Int64(row_tile) * Int64(self.k_tiles) + Int64(ktile)
            return tile_idx * Int64(512) + Int64(om * Int32(16) + im * Int32(4) + ik)
        return Int64(row) * Int64(self.num_blocks) + Int64(sf_col)

    @cute.jit
    def _chan_combine(
        self,
        n_a: Int32,
        mean_a: Float32,
        m2_a: Float32,
        n_b: Int32,
        mean_b: Float32,
        m2_b: Float32,
    ):
        """Combine two anchor-shifted (count, shifted_mean, m2) Welford states."""
        n_ab = n_a + n_b
        out_mean = mean_a
        out_m2 = m2_a
        if n_b == Int32(0):
            out_mean = mean_a
            out_m2 = m2_a
        elif n_a == Int32(0):
            out_mean = mean_b
            out_m2 = m2_b
        else:
            delta = mean_b - mean_a
            fn_a = Float32(n_a)
            fn_b = Float32(n_b)
            fn_ab = Float32(n_ab)
            if const_expr(self.fast_math):
                inv_n = rcp_approx_ftz(fn_ab)
                scale_b = fn_b * inv_n
                out_mean = mean_a + delta * scale_b
                out_m2 = m2_a + m2_b + (delta * delta) * (fn_a * scale_b)
            else:
                out_mean = mean_a + delta * div_rn_f32(fn_b, fn_ab)
                out_m2 = m2_a + m2_b + (delta * delta) * div_rn_f32(fn_a * fn_b, fn_ab)
        return n_ab, out_mean, out_m2

    @cute.jit
    def _warp_chan_reduce(
        self,
        w_n: Int32,
        w_mean: Float32,
        w_m2: Float32,
        lane: Int32,
        width: cutlass.Constexpr[int],
        steps: cutlass.Constexpr[int],
    ):
        """Convergent tree reduction of Chan Welford tuples into lane 0."""
        cur_n = w_n
        cur_mean = w_mean
        cur_m2 = w_m2
        for s in cutlass.range_constexpr(steps):
            off = width >> (s + 1)
            pn = Int32(cute.arch.shuffle_sync_down(cur_n, offset=off))
            pm = Float32(cute.arch.shuffle_sync_down(cur_mean, offset=off))
            pm2 = Float32(cute.arch.shuffle_sync_down(cur_m2, offset=off))
            if lane < Int32(off):
                cur_n, cur_mean, cur_m2 = self._chan_combine(
                    cur_n, cur_mean, cur_m2, pn, pm, pm2
                )
        return cur_n, cur_mean, cur_m2

    @cute.jit
    def _warp_sum_reduce(
        self,
        val: Float32,
        lane: Int32,
        width: cutlass.Constexpr[int],
        steps: cutlass.Constexpr[int],
    ) -> Float32:
        """Convergent tree reduction of FP32 sums into lane 0."""
        cur = val
        for s in cutlass.range_constexpr(steps):
            off = width >> (s + 1)
            peer = Float32(cute.arch.shuffle_sync_down(cur, offset=off))
            if lane < Int32(off):
                cur = cur + peer
        return cur

    @cute.jit
    def _block16_shifted_stats(self, d_blk: cute.Tensor) -> tuple[Float32, Float32]:
        """Compute exact shifted (mean, m2) for one 16-element block."""
        s0 = d_blk[0] + d_blk[1]
        s1 = d_blk[2] + d_blk[3]
        s2 = d_blk[4] + d_blk[5]
        s3 = d_blk[6] + d_blk[7]
        s4 = d_blk[8] + d_blk[9]
        s5 = d_blk[10] + d_blk[11]
        s6 = d_blk[12] + d_blk[13]
        s7 = d_blk[14] + d_blk[15]
        s01 = (s0 + s1) + (s2 + s3)
        s23 = (s4 + s5) + (s6 + s7)
        blk_mean = (s01 + s23) * Float32(0.0625)
        blk_m2 = Float32(0.0)
        for e in cutlass.range_constexpr(16):
            diff = d_blk[e] - blk_mean
            blk_m2 = blk_m2 + diff * diff
        return blk_mean, blk_m2

    @cute.jit
    def _block16_sum_sq(self, h_blk: cute.Tensor) -> Float32:
        """Compute sum of squares for one 16-element block."""
        s0 = h_blk[0] * h_blk[0] + h_blk[1] * h_blk[1]
        s1 = h_blk[2] * h_blk[2] + h_blk[3] * h_blk[3]
        s2 = h_blk[4] * h_blk[4] + h_blk[5] * h_blk[5]
        s3 = h_blk[6] * h_blk[6] + h_blk[7] * h_blk[7]
        s4 = h_blk[8] * h_blk[8] + h_blk[9] * h_blk[9]
        s5 = h_blk[10] * h_blk[10] + h_blk[11] * h_blk[11]
        s6 = h_blk[12] * h_blk[12] + h_blk[13] * h_blk[13]
        s7 = h_blk[14] * h_blk[14] + h_blk[15] * h_blk[15]
        return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))

    @cute.jit
    def _quantize_block16_nvfp4(
        self,
        y_blk: cute.Tensor,
        gs_val: Float32,
    ) -> tuple[Uint64, Uint8]:
        """Quantize 16 FP32 values via SM120 cvt.rn.satfinite.e2m1x2.f32."""
        block_max = max_abs_16(y_blk)
        scale_byte = Uint8(0)
        packed64 = Uint64(0)
        if const_expr(self.fast_math):
            if block_max != Float32(0.0) and gs_val != Float32(0.0):
                raw_packed, scale_byte = quantize_block_fp4_fast(
                    y_blk, block_max, gs_val
                )
                packed_lo = _canonicalize_fp4_zero_signs_u32(
                    Uint32(raw_packed & Uint64(0xFFFFFFFF))
                )
                packed_hi = _canonicalize_fp4_zero_signs_u32(
                    Uint32((raw_packed >> Uint64(32)) & Uint64(0xFFFFFFFF))
                )
                packed64 = (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)
        else:
            if block_max != Float32(0.0) and gs_val != Float32(0.0):
                scale_float = div_rn_f32(block_max * gs_val, Float32(FLOAT4_E2M1_MAX))
                scale_float = fmin_f32(scale_float, Float32(FLOAT8_E4M3_MAX))
                scale_u32 = cvt_f32_to_e4m3(scale_float)
                scale_byte = Uint8(scale_u32 & Uint32(0xFF))
                quantized_scale = fp8_e4m3_to_f32(scale_u32)
                if quantized_scale != Float32(0.0):
                    value_scale = div_rn_f32(quantized_scale, gs_val)
                    raw_packed = quantize_and_pack_16_div_rn(y_blk, value_scale)
                    packed_lo = _canonicalize_fp4_zero_signs_u32(
                        Uint32(raw_packed & Uint64(0xFFFFFFFF))
                    )
                    packed_hi = _canonicalize_fp4_zero_signs_u32(
                        Uint32((raw_packed >> Uint64(32)) & Uint64(0xFFFFFFFF))
                    )
                    packed64 = (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)
        return packed64, scale_byte

    @cute.jit
    def _normalize_mod_quant_store_block(
        self,
        val_blk: cute.Tensor,
        row: Int32,
        mod_batch_idx: Int32,
        blk: Int32,
        row_shifted_mean: Float32,
        inv_std: Float32,
        gs_val: Float32,
        weight: cute.Tensor,
        bias: cute.Tensor,
        next_scale: cute.Tensor,
        next_shift: cute.Tensor,
        out_fp4: cute.Tensor,
        out_scales: cute.Tensor,
    ) -> None:
        col0 = Int64(blk) * Int64(SF_BLOCK_SIZE)
        y_blk = cute.make_rmem_tensor((16,), Float32)

        if const_expr(self.norm_mode == "layer"):
            for e in cutlass.range_constexpr(16):
                y_blk[e] = (val_blk[e] - row_shifted_mean) * inv_std
        else:
            for e in cutlass.range_constexpr(16):
                y_blk[e] = val_blk[e] * inv_std

        if const_expr(self.has_weight):
            w_blk = self._load_block16_f32(weight, col0, self.weight_dtype)
            for e in cutlass.range_constexpr(16):
                y_blk[e] = y_blk[e] * w_blk[e]

        if const_expr(self.has_bias):
            b_blk = self._load_block16_f32(bias, col0, self.bias_dtype)
            for e in cutlass.range_constexpr(16):
                y_blk[e] = y_blk[e] + b_blk[e]

        if const_expr(self.has_next_scale or self.has_next_shift):
            mod_base = Int64(mod_batch_idx) * Int64(self.hidden_size) + col0
            if const_expr(self.has_next_scale):
                sc_blk = self._load_block16_f32(
                    next_scale, mod_base, self.next_scale_dtype
                )
                for e in cutlass.range_constexpr(16):
                    y_blk[e] = y_blk[e] * (Float32(1.0) + sc_blk[e])
            if const_expr(self.has_next_shift):
                sh_blk = self._load_block16_f32(
                    next_shift, mod_base, self.next_shift_dtype
                )
                for e in cutlass.range_constexpr(16):
                    y_blk[e] = y_blk[e] + sh_blk[e]

        packed64, scale_byte = self._quantize_block16_nvfp4(y_blk, gs_val)
        self._store_packed_fp4_block(out_fp4, row, blk, packed64)
        sf_off = self._scale_flat_offset(row, blk)
        st_global_u8(get_ptr_as_int64(out_scales, sf_off), scale_byte)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        sublayer: cute.Tensor,
        gate: cute.Tensor,
        bias_1d: cute.Tensor,
        residual_out: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        next_scale: cute.Tensor,
        next_shift: cute.Tensor,
        global_scale: cute.Tensor,
        out_fp4: cute.Tensor,
        out_scales: cute.Tensor,
        m: Int32,
        gate_seq_len: Int32,
        mod_seq_len: Int32,
        eps: Float32,
    ) -> None:
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int32(cute.arch.block_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        s_anchor = smem.allocate_tensor(Float32, cute.make_layout(1), byte_alignment=16)
        s_warp_n = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
        s_warp_mean = smem.allocate_tensor(
            Float32, cute.make_layout(8), byte_alignment=16
        )
        s_warp_m2 = smem.allocate_tensor(
            Float32, cute.make_layout(8), byte_alignment=16
        )
        s_row_stats = smem.allocate_tensor(
            Float32, cute.make_layout(2), byte_alignment=16
        )

        # Under SM120 PDL, wait strictly before all dependent global loads and stores.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if row < m:
            row_base = Int64(row) * Int64(self.hidden_size)
            gate_row = row // gate_seq_len
            gate_base = Int64(gate_row) * Int64(self.hidden_size)
            gs_val = ld_global_f32(get_ptr_as_int64(global_scale, Int64(0)))

            # For LayerNorm, broadcast row anchor h[row, 0] BEFORE any residual_out write.
            anchor = Float32(0.0)
            if const_expr(self.norm_mode == "layer"):
                if tid == Int32(0):
                    r0 = self._load_scalar_f32(residual, row_base, self.in_dtype)
                    s0 = self._load_scalar_f32(sublayer, row_base, self.in_dtype)
                    g0 = self._load_scalar_f32(gate, gate_base, self.gate_dtype)
                    if const_expr(self.has_bias_1d):
                        s0 = s0 + self._load_scalar_f32(
                            bias_1d, Int64(0), self.bias_1d_dtype
                        )
                    a0 = r0 + g0 * s0
                    if const_expr(self.num_warps > 1):
                        s_anchor[Int32(0)] = a0
                    anchor = a0
                if const_expr(self.num_warps > 1):
                    cute.arch.sync_threads()
                    anchor = s_anchor[Int32(0)]
                else:
                    anchor = Float32(cute.arch.shuffle_sync(anchor, offset=0))

            # Pass 1: gated residual + norm statistics (+ register caching when <= 2 blocks/thr).
            t_n = Int32(0)
            t_mean = Float32(0.0)
            t_m2 = Float32(0.0)
            t_sq = Float32(0.0)

            if const_expr(self.cache_in_regs):
                val_cache = cute.make_rmem_tensor(
                    (self.blocks_per_thread * SF_BLOCK_SIZE,), Float32
                )
                for b_it in cutlass.range_constexpr(self.blocks_per_thread):
                    blk = tid + Int32(b_it * self.threads_per_cta)
                    if blk < Int32(self.num_blocks):
                        col0 = Int64(blk) * Int64(SF_BLOCK_SIZE)
                        h_blk = self._load_gated_residual_block16(
                            residual,
                            sublayer,
                            gate,
                            bias_1d,
                            row_base,
                            gate_base,
                            col0,
                        )
                        # Safe for exact in-place residual_out because h_blk is register-cached.
                        self._store_block16_in_dtype(
                            residual_out, row_base + col0, h_blk
                        )
                        if const_expr(self.norm_mode == "layer"):
                            d_blk = cute.make_rmem_tensor((16,), Float32)
                            for e in cutlass.range_constexpr(16):
                                dv = h_blk[e] - anchor
                                d_blk[e] = dv
                                val_cache[b_it * SF_BLOCK_SIZE + e] = dv
                            b_mean, b_m2 = self._block16_shifted_stats(d_blk)
                            t_n, t_mean, t_m2 = self._chan_combine(
                                t_n,
                                t_mean,
                                t_m2,
                                Int32(SF_BLOCK_SIZE),
                                b_mean,
                                b_m2,
                            )
                        else:
                            for e in cutlass.range_constexpr(16):
                                val_cache[b_it * SF_BLOCK_SIZE + e] = h_blk[e]
                            t_sq = t_sq + self._block16_sum_sq(h_blk)
            else:
                blk = tid
                while blk < Int32(self.num_blocks):
                    col0 = Int64(blk) * Int64(SF_BLOCK_SIZE)
                    h_blk = self._load_gated_residual_block16(
                        residual,
                        sublayer,
                        gate,
                        bias_1d,
                        row_base,
                        gate_base,
                        col0,
                    )
                    if const_expr(self.norm_mode == "layer"):
                        d_blk = cute.make_rmem_tensor((16,), Float32)
                        for e in cutlass.range_constexpr(16):
                            d_blk[e] = h_blk[e] - anchor
                        b_mean, b_m2 = self._block16_shifted_stats(d_blk)
                        t_n, t_mean, t_m2 = self._chan_combine(
                            t_n, t_mean, t_m2, Int32(SF_BLOCK_SIZE), b_mean, b_m2
                        )
                    else:
                        t_sq = t_sq + self._block16_sum_sq(h_blk)
                    blk = blk + Int32(self.threads_per_cta)

            # Row reduction across warps.
            row_shifted_mean = Float32(0.0)
            inv_std = Float32(0.0)

            if const_expr(self.norm_mode == "layer"):
                w_n, w_mean, w_m2 = self._warp_chan_reduce(
                    t_n, t_mean, t_m2, lane, 32, 5
                )
                if const_expr(self.num_warps > 1):
                    if lane == Int32(0):
                        s_warp_n[warp] = w_n
                        s_warp_mean[warp] = w_mean
                        s_warp_m2[warp] = w_m2
                    cute.arch.sync_threads()

                    if warp == Int32(0):
                        wn = Int32(0)
                        wm = Float32(0.0)
                        wm2 = Float32(0.0)
                        if lane < Int32(self.num_warps):
                            wn = s_warp_n[lane]
                            wm = s_warp_mean[lane]
                            wm2 = s_warp_m2[lane]
                        _, tot_mean, tot_m2 = self._warp_chan_reduce(
                            wn,
                            wm,
                            wm2,
                            lane,
                            self.num_warps,
                            self.warp_reduce_steps,
                        )
                        if lane == Int32(0):
                            if const_expr(self.fast_math):
                                var = fmax_f32(
                                    tot_m2 * Float32(1.0 / float(self.hidden_size)),
                                    Float32(0.0),
                                )
                                rstd = cute.math.rsqrt(var + eps, fastmath=True)
                            else:
                                var = fmax_f32(
                                    div_rn_f32(tot_m2, Float32(self.hidden_size)),
                                    Float32(0.0),
                                )
                                std = cute.math.sqrt(var + eps, fastmath=False)
                                rstd = div_rn_f32(Float32(1.0), std)
                            s_row_stats[Int32(0)] = tot_mean
                            s_row_stats[Int32(1)] = rstd
                    cute.arch.sync_threads()
                    row_shifted_mean = s_row_stats[Int32(0)]
                    inv_std = s_row_stats[Int32(1)]
                else:
                    if lane == Int32(0):
                        if const_expr(self.fast_math):
                            var = fmax_f32(
                                w_m2 * Float32(1.0 / float(self.hidden_size)),
                                Float32(0.0),
                            )
                            inv_std = cute.math.rsqrt(var + eps, fastmath=True)
                        else:
                            var = fmax_f32(
                                div_rn_f32(w_m2, Float32(self.hidden_size)),
                                Float32(0.0),
                            )
                            std = cute.math.sqrt(var + eps, fastmath=False)
                            inv_std = div_rn_f32(Float32(1.0), std)
                        row_shifted_mean = w_mean
                    row_shifted_mean = Float32(
                        cute.arch.shuffle_sync(row_shifted_mean, offset=0)
                    )
                    inv_std = Float32(cute.arch.shuffle_sync(inv_std, offset=0))
            else:
                w_sq = self._warp_sum_reduce(t_sq, lane, 32, 5)
                if const_expr(self.num_warps > 1):
                    if lane == Int32(0):
                        s_warp_m2[warp] = w_sq
                    cute.arch.sync_threads()

                    if warp == Int32(0):
                        ws = Float32(0.0)
                        if lane < Int32(self.num_warps):
                            ws = s_warp_m2[lane]
                        tot_sq = self._warp_sum_reduce(
                            ws, lane, self.num_warps, self.warp_reduce_steps
                        )
                        if lane == Int32(0):
                            if const_expr(self.fast_math):
                                mean_sq = tot_sq * Float32(
                                    1.0 / float(self.hidden_size)
                                )
                                rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
                            else:
                                mean_sq = div_rn_f32(tot_sq, Float32(self.hidden_size))
                                rms = cute.math.sqrt(mean_sq + eps, fastmath=False)
                                rstd = div_rn_f32(Float32(1.0), rms)
                            s_row_stats[Int32(0)] = rstd
                    cute.arch.sync_threads()
                    inv_std = s_row_stats[Int32(0)]
                else:
                    if lane == Int32(0):
                        if const_expr(self.fast_math):
                            mean_sq = w_sq * Float32(1.0 / float(self.hidden_size))
                            inv_std = cute.math.rsqrt(mean_sq + eps, fastmath=True)
                        else:
                            mean_sq = div_rn_f32(w_sq, Float32(self.hidden_size))
                            rms = cute.math.sqrt(mean_sq + eps, fastmath=False)
                            inv_std = div_rn_f32(Float32(1.0), rms)
                    inv_std = Float32(cute.arch.shuffle_sync(inv_std, offset=0))

            mod_batch_idx = Int32(0)
            if const_expr(self.has_next_scale or self.has_next_shift):
                mod_batch_idx = row // mod_seq_len

            # Pass 2: normalize, affine, AdaLN modulation, inline NVFP4 quant & store.
            if const_expr(self.cache_in_regs):
                for b_it in cutlass.range_constexpr(self.blocks_per_thread):
                    blk = tid + Int32(b_it * self.threads_per_cta)
                    if blk < Int32(self.num_blocks):
                        v_blk = cute.make_rmem_tensor((16,), Float32)
                        for e in cutlass.range_constexpr(16):
                            v_blk[e] = val_cache[b_it * SF_BLOCK_SIZE + e]
                        self._normalize_mod_quant_store_block(
                            v_blk,
                            row,
                            mod_batch_idx,
                            blk,
                            row_shifted_mean,
                            inv_std,
                            gs_val,
                            weight,
                            bias,
                            next_scale,
                            next_shift,
                            out_fp4,
                            out_scales,
                        )
            else:
                blk = tid
                while blk < Int32(self.num_blocks):
                    col0 = Int64(blk) * Int64(SF_BLOCK_SIZE)
                    h_blk = self._load_gated_residual_block16(
                        residual,
                        sublayer,
                        gate,
                        bias_1d,
                        row_base,
                        gate_base,
                        col0,
                    )
                    # Write residual_out in Pass 2 so in-place aliasing stays race-free.
                    self._store_block16_in_dtype(residual_out, row_base + col0, h_blk)
                    if const_expr(self.norm_mode == "layer"):
                        for e in cutlass.range_constexpr(16):
                            h_blk[e] = h_blk[e] - anchor
                    self._normalize_mod_quant_store_block(
                        h_blk,
                        row,
                        mod_batch_idx,
                        blk,
                        row_shifted_mean,
                        inv_std,
                        gs_val,
                        weight,
                        bias,
                        next_scale,
                        next_shift,
                        out_fp4,
                        out_scales,
                    )
                    blk = blk + Int32(self.threads_per_cta)

            # Deterministic K-tail scale zeroing for swizzled MMA layout.
            if const_expr(
                self.scale_layout == "swizzled"
                and self.cols_sf_padded > self.num_blocks
            ):
                pad_col = Int32(self.num_blocks) + tid
                while pad_col < Int32(self.cols_sf_padded):
                    sf_off = self._scale_flat_offset(row, pad_col)
                    st_global_u8(get_ptr_as_int64(out_scales, sf_off), Uint8(0))
                    pad_col = pad_col + Int32(self.threads_per_cta)
        else:
            # Deterministic M-padding scale zeroing for swizzled MMA layout.
            if const_expr(self.scale_layout == "swizzled"):
                sf_col = tid
                while sf_col < Int32(self.cols_sf_padded):
                    sf_off = self._scale_flat_offset(row, sf_col)
                    st_global_u8(get_ptr_as_int64(out_scales, sf_off), Uint8(0))
                    sf_col = sf_col + Int32(self.threads_per_cta)

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass
class _CompiledAdaLnGateResidualNvfp4:
    raw: Any
    spec: KernelCompileSpec
    hidden_size: int
    in_dtype: str
    norm_mode: str
    gate_dtype: str
    bias_1d_dtype: str
    weight_dtype: str
    bias_dtype: str
    next_scale_dtype: str
    next_shift_dtype: str
    scale_layout: str
    use_pdl: bool
    fast_math: bool
    vec_io: bool
    device_index: int


_PROGRAM_CACHE: dict[tuple[object, ...], _CompiledAdaLnGateResidualNvfp4] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)

_SPEC_LABELS = (
    "hidden_size",
    "in_dtype",
    "norm_mode",
    "gate_dtype",
    "bias_1d_dtype",
    "weight_dtype",
    "bias_dtype",
    "next_scale_dtype",
    "next_shift_dtype",
    "scale_layout",
    "use_pdl",
    "fast_math",
    "vec_io",
)


def clear_caches() -> None:
    """Clear compiled ``FusedAdaLnGateResidualQuantNvfp4Kernel`` entries."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def cache_size() -> int:
    """Return the number of cached compiled programs."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


def make_compile_args(
    *,
    in_dtype: str,
    gate_dtype: str,
    bias_1d_dtype: str,
    weight_dtype: str,
    bias_dtype: str,
    next_scale_dtype: str,
    next_shift_dtype: str,
    vec_io: bool,
) -> tuple[object, ...]:
    """Construct representative compile-time pointer and scalar ABI arguments."""
    in_ct = _TAG_TO_CUTE_DTYPE[in_dtype]
    in_align = 16 if vec_io else _TAG_TO_ELEM_BYTES[in_dtype]

    def _opt_ptr(tag: str):
        ct = _TAG_TO_CUTE_DTYPE[tag]
        align = 4 if tag == "none" else (16 if vec_io else _TAG_TO_ELEM_BYTES[tag])
        return make_ptr(ct, 16, cute.AddressSpace.gmem, assumed_align=align)

    res_p = make_ptr(in_ct, 16, cute.AddressSpace.gmem, assumed_align=in_align)
    sub_p = make_ptr(in_ct, 16, cute.AddressSpace.gmem, assumed_align=in_align)
    gate_p = _opt_ptr(gate_dtype)
    b1d_p = _opt_ptr(bias_1d_dtype)
    res_out_p = make_ptr(in_ct, 16, cute.AddressSpace.gmem, assumed_align=in_align)
    w_p = _opt_ptr(weight_dtype)
    b_p = _opt_ptr(bias_dtype)
    nsc_p = _opt_ptr(next_scale_dtype)
    nsh_p = _opt_ptr(next_shift_dtype)
    gs_p = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    fp4_align = 8 if vec_io else 1
    out_fp4_p = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=fp4_align)
    out_sf_p = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    return (
        res_p,
        sub_p,
        gate_p,
        b1d_p,
        res_out_p,
        w_p,
        b_p,
        nsc_p,
        nsh_p,
        gs_p,
        out_fp4_p,
        out_sf_p,
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1e-5),
    )


def _record_and_retain(carrier: Any) -> None:
    for program in program_keys(carrier):
        record_program(program, carrier)
    retain_program_carriers(carrier)


def _compile_device(
    spec_key: tuple[object, ...],
    dev: torch.device,
    dev_idx: int,
    *,
    is_deferred: bool,
    stream: cuda.CUstream | None,
):
    (
        d,
        in_tag,
        nmode,
        gate_tag,
        b1d_tag,
        w_tag,
        b_tag,
        nsc_tag,
        nsh_tag,
        layout,
        pdl_flag,
        fm_flag,
        vec_flag,
    ) = spec_key

    compile_spec = KernelCompileSpec.from_key(
        FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID,
        FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_VERSION,
        spec_key,
        labels=_SPEC_LABELS,
    )
    compile_args = make_compile_args(
        in_dtype=in_tag,
        gate_dtype=gate_tag,
        bias_1d_dtype=b1d_tag,
        weight_dtype=w_tag,
        bias_dtype=b_tag,
        next_scale_dtype=nsc_tag,
        next_shift_dtype=nsh_tag,
        vec_io=vec_flag,
    )

    if is_deferred:
        kernel = FusedAdaLnGateResidualQuantNvfp4Kernel(
            hidden_size=d,
            in_dtype=in_tag,
            norm_mode=nmode,
            gate_dtype=gate_tag,
            bias_1d_dtype=b1d_tag,
            weight_dtype=w_tag,
            bias_dtype=b_tag,
            next_scale_dtype=nsc_tag,
            next_shift_dtype=nsh_tag,
            scale_layout=layout,
            use_pdl=pdl_flag,
            fast_math=fm_flag,
            vec_io=vec_flag,
        )
        has_cuda = torch.cuda.is_available()
        dev_ctx = torch.cuda.device(dev) if has_cuda else nullcontext()
        with dev_ctx:
            cu_stream = (
                stream
                if stream is not None
                else (
                    current_cuda_stream()
                    if has_cuda
                    else cute.runtime.make_fake_stream()
                )
            )
            raw = b12x_compile(
                kernel,
                *compile_args,
                cu_stream,
                compile_spec=compile_spec,
            )
        _record_and_retain(raw)
        return raw

    with torch.cuda.device(dev):
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing and stream is not None:
            res, status = cuda.cuStreamIsCapturing(stream)
            if (
                res != cuda.CUresult.CUDA_SUCCESS
                or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
            ):
                capturing = True
        if capturing:
            raise RuntimeError(
                "fused_adaln_gate_residual_quant_nvfp4 encountered a compile "
                "cache miss during CUDA Graph capture; pre-compile via "
                "compile_fused_adaln_gate_residual_quant_nvfp4(...) before capturing"
            )
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=FusedAdaLnGateResidualQuantNvfp4Kernel,
            cache_key=spec_key,
        )
        kernel = FusedAdaLnGateResidualQuantNvfp4Kernel(
            hidden_size=d,
            in_dtype=in_tag,
            norm_mode=nmode,
            gate_dtype=gate_tag,
            bias_1d_dtype=b1d_tag,
            weight_dtype=w_tag,
            bias_dtype=b_tag,
            next_scale_dtype=nsc_tag,
            next_shift_dtype=nsh_tag,
            scale_layout=layout,
            use_pdl=pdl_flag,
            fast_math=fm_flag,
            vec_io=vec_flag,
        )
        cu_stream = current_cuda_stream() if stream is None else stream
        raw = b12x_compile(
            kernel,
            *compile_args,
            cu_stream,
            compile_spec=compile_spec,
        )
        carrier = _CompiledAdaLnGateResidualNvfp4(
            raw=raw,
            spec=compile_spec,
            hidden_size=d,
            in_dtype=in_tag,
            norm_mode=nmode,
            gate_dtype=gate_tag,
            bias_1d_dtype=b1d_tag,
            weight_dtype=w_tag,
            bias_dtype=b_tag,
            next_scale_dtype=nsc_tag,
            next_shift_dtype=nsh_tag,
            scale_layout=layout,
            use_pdl=pdl_flag,
            fast_math=fm_flag,
            vec_io=vec_flag,
            device_index=dev_idx,
        )
        attach_programs(carrier, raw)
        load_programs(carrier)
    return carrier


def compile_fused_adaln_gate_residual_quant_nvfp4(
    *,
    hidden_size: int,
    in_dtype: torch.dtype | str = torch.bfloat16,
    norm_mode: str = "layer",
    gate_dtype: torch.dtype | str | None = None,
    bias_1d_dtype: torch.dtype | str | None = None,
    weight_dtype: torch.dtype | str | None = None,
    bias_dtype: torch.dtype | str | None = None,
    next_scale_dtype: torch.dtype | str | None = None,
    next_shift_dtype: torch.dtype | str | None = None,
    scale_layout: str = "swizzled",
    use_pdl: bool | None = None,
    fast_math: bool = False,
    vec_io: bool = True,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
):
    """Compile and cache ``FusedAdaLnGateResidualQuantNvfp4Kernel`` for a static spec.

    Dynamic runtime ``M``, ``gate_seq_len``, ``mod_seq_len``, and ``eps`` are
    excluded from both the compile spec and program cache keys.
    """
    is_deferred = planning() or compile_only_launches_enabled()
    # Validate static non-device arguments before touching device or compiler.
    validate_geometry(
        hidden_size=hidden_size,
        in_dtype=in_dtype,
        norm_mode=norm_mode,
        gate_dtype=gate_dtype,
        bias_1d_dtype=bias_1d_dtype,
        weight_dtype=weight_dtype,
        bias_dtype=bias_dtype,
        next_scale_dtype=next_scale_dtype,
        next_shift_dtype=next_shift_dtype,
        scale_layout=scale_layout,
        use_pdl=False if use_pdl is None else use_pdl,
        fast_math=fast_math,
        vec_io=vec_io,
    )
    dev, dev_idx = _resolve_cuda_device_for_compile(device, is_deferred=is_deferred)
    resolved_pdl = _resolve_use_pdl(use_pdl, dev)
    spec_key = validate_geometry(
        hidden_size=hidden_size,
        in_dtype=in_dtype,
        norm_mode=norm_mode,
        gate_dtype=gate_dtype,
        bias_1d_dtype=bias_1d_dtype,
        weight_dtype=weight_dtype,
        bias_dtype=bias_dtype,
        next_scale_dtype=next_scale_dtype,
        next_shift_dtype=next_shift_dtype,
        scale_layout=scale_layout,
        use_pdl=resolved_pdl,
        fast_math=fast_math,
        vec_io=vec_io,
    )
    cache_key = (dev_idx, *spec_key)

    if is_deferred:
        if not planning() and not is_supported(dev):
            raise RuntimeError(
                "fused_adaln_gate_residual_quant_nvfp4 requires SM120/SM121; "
                f"unsupported device {dev!r}"
            )
        return _compile_device(spec_key, dev, dev_idx, is_deferred=True, stream=stream)

    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(cache_key)
    if cached is not None:
        _record_and_retain(cached)
        return cached

    if not is_supported(dev):
        raise RuntimeError(
            "fused_adaln_gate_residual_quant_nvfp4 requires SM120/SM121; "
            f"unsupported device {dev!r}"
        )

    carrier = _compile_device(spec_key, dev, dev_idx, is_deferred=False, stream=stream)
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE[cache_key] = carrier
    _record_and_retain(carrier)
    return carrier


def _contiguous_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = int(tensor.data_ptr())
    return (start, start + int(tensor.numel()) * int(tensor.element_size()))


def _spans_overlap(lhs: tuple[int, int] | None, rhs: tuple[int, int] | None) -> bool:
    if lhs is None or rhs is None:
        return False
    return lhs[0] < rhs[1] and rhs[0] < lhs[1]


def _is_exact_same_buffer(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    return (
        int(lhs.data_ptr()) == int(rhs.data_ptr())
        and lhs.dtype == rhs.dtype
        and tuple(lhs.shape) == tuple(rhs.shape)
        and tuple(lhs.stride()) == tuple(rhs.stride())
    )


def _validate_contiguous_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    expected_shape: tuple[int, ...] | None = None,
    allowed_shapes: tuple[tuple[int, ...], ...] | None = None,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
    if expected_shape is not None and tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}"
        )
    if allowed_shapes is not None and tuple(tensor.shape) not in allowed_shapes:
        raise ValueError(
            f"{name} must have shape in {allowed_shapes}, got {tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.numel() > 0 and (int(tensor.data_ptr()) % tensor.element_size()) != 0:
        raise ValueError(
            f"{name} base pointer must be {tensor.element_size()}-byte aligned"
        )


def _check_aliasing(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    bias_1d: torch.Tensor | None,
    residual_out: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    next_scale: torch.Tensor | None,
    next_shift: torch.Tensor | None,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_scales: torch.Tensor,
) -> None:
    """Enforce output non-aliasing while allowing read-only input-to-input aliasing.

    Exact same-buffer in-place ``residual_out`` aliasing ``residual`` is
    permitted; partial/mixed-dtype overlaps, output-to-output
    overlaps, and output overlaps with parameters or ``global_scale`` are
    rejected.
    """
    ro_span = _contiguous_byte_span(residual_out)
    fp4_span = _contiguous_byte_span(out_fp4)
    sf_span = _contiguous_byte_span(out_scales)

    if _spans_overlap(fp4_span, sf_span):
        raise ValueError("out_fp4 and out_scales must not overlap")
    if _spans_overlap(ro_span, fp4_span):
        raise ValueError("residual_out must not overlap out_fp4")
    if _spans_overlap(ro_span, sf_span):
        raise ValueError("residual_out must not overlap out_scales")

    all_inputs: list[tuple[str, torch.Tensor]] = [
        ("residual", residual),
        ("sublayer", sublayer),
        ("gate", gate),
        ("global_scale", global_scale),
    ]
    for pname, ptensor in (
        ("bias_1d", bias_1d),
        ("weight", weight),
        ("bias", bias),
        ("next_scale", next_scale),
        ("next_shift", next_shift),
    ):
        if ptensor is not None:
            all_inputs.append((pname, ptensor))

    for out_name, out_span in (("out_fp4", fp4_span), ("out_scales", sf_span)):
        for in_name, in_tensor in all_inputs:
            if _spans_overlap(out_span, _contiguous_byte_span(in_tensor)):
                raise ValueError(f"Output {out_name} must not overlap input {in_name}")

    for pname, ptensor in (
        ("gate", gate),
        ("bias_1d", bias_1d),
        ("weight", weight),
        ("bias", bias),
        ("next_scale", next_scale),
        ("next_shift", next_shift),
        ("global_scale", global_scale),
    ):
        if ptensor is not None and _spans_overlap(
            ro_span, _contiguous_byte_span(ptensor)
        ):
            raise ValueError(f"residual_out must not overlap parameter {pname}")

    if _spans_overlap(ro_span, _contiguous_byte_span(sublayer)):
        raise ValueError("residual_out must not overlap sublayer")
    if _spans_overlap(
        ro_span, _contiguous_byte_span(residual)
    ) and not _is_exact_same_buffer(residual_out, residual):
        raise ValueError("residual_out partially or mixed-dtype overlaps residual")


def _can_use_vec_io(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    bias_1d: torch.Tensor | None,
    residual_out: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    next_scale: torch.Tensor | None,
    next_shift: torch.Tensor | None,
    out_fp4: torch.Tensor,
) -> bool:
    for tensor in (
        residual,
        sublayer,
        gate,
        bias_1d,
        residual_out,
        weight,
        bias,
        next_scale,
        next_shift,
    ):
        if tensor is not None and (int(tensor.data_ptr()) & 15) != 0:
            return False
    if (int(out_fp4.data_ptr()) & 7) != 0:
        return False
    return True


def _tensor_cuda_device(tensor: torch.Tensor) -> torch.device:
    if tensor.device.type != "cuda":
        raise ValueError(f"CUDA device required, got {tensor.device!r}")
    return tensor.device


def _validate_runtime_inputs(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    global_scale: torch.Tensor,
    residual_out: torch.Tensor | None,
    out_fp4: torch.Tensor | None,
    out_scales: torch.Tensor | None,
    bias_1d: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    next_scale: torch.Tensor | None,
    next_shift: torch.Tensor | None,
    norm_mode: str,
    eps: float,
    scale_layout: str,
    use_pdl: bool | None,
    fast_math: bool,
    require_cuda: bool,
) -> tuple[
    int, int, int, int, float, torch.device, torch.Tensor, torch.Tensor, torch.Tensor
]:
    if not isinstance(residual, torch.Tensor):
        raise TypeError(
            f"residual must be a torch.Tensor, got {type(residual).__name__}"
        )
    if residual.ndim != 2:
        raise ValueError(
            f"residual must be 2D [M, D], got shape {tuple(residual.shape)}"
        )
    m = int(residual.shape[0])
    d = int(residual.shape[1])
    if m < 0 or m > _INT32_MAX:
        raise ValueError(f"M must be in [0, {_INT32_MAX}], got {m}")
    if residual.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"residual must have dtype in {SUPPORTED_DTYPES}, got {residual.dtype}"
        )
    device = residual.device
    cuda_dev = _tensor_cuda_device(residual) if require_cuda else device

    eps_f = _require_valid_eps(eps)
    if use_pdl is not None:
        _require_strict_bool(use_pdl, name="use_pdl")
    _require_strict_bool(fast_math, name="fast_math")

    s_shape = scale_storage_shape(m, d, scale_layout=scale_layout)
    if not isinstance(gate, torch.Tensor):
        raise TypeError(f"gate must be a torch.Tensor, got {type(gate).__name__}")

    validate_geometry(
        hidden_size=d,
        in_dtype=residual.dtype,
        norm_mode=norm_mode,
        gate_dtype=gate.dtype,
        bias_1d_dtype=None if bias_1d is None else bias_1d.dtype,
        weight_dtype=None if weight is None else weight.dtype,
        bias_dtype=None if bias is None else bias.dtype,
        next_scale_dtype=None if next_scale is None else next_scale.dtype,
        next_shift_dtype=None if next_shift is None else next_shift.dtype,
        scale_layout=scale_layout,
        use_pdl=False if use_pdl is None else use_pdl,
        fast_math=fast_math,
    )

    _validate_contiguous_tensor(
        residual,
        name="residual",
        device=device,
        dtypes=SUPPORTED_DTYPES,
        expected_shape=(m, d),
    )
    _validate_contiguous_tensor(
        sublayer,
        name="sublayer",
        device=device,
        dtypes=(residual.dtype,),
        expected_shape=(m, d),
    )
    _validate_contiguous_tensor(
        global_scale,
        name="global_scale",
        device=device,
        dtypes=(torch.float32,),
        allowed_shapes=((1,), ()),
    )

    param_dtypes = (residual.dtype, torch.float32)

    if gate.ndim != 2 or int(gate.shape[1]) != d:
        raise ValueError(f"gate must be 2D [B, {d}], got shape {tuple(gate.shape)}")
    gate_b = int(gate.shape[0])
    if m > 0:
        if gate_b <= 0 or m % gate_b != 0:
            raise ValueError(f"gate batch dim B={gate_b} must divide M={m} evenly")
    elif gate_b < 0:
        raise ValueError(f"gate batch dim must be non-negative, got {gate_b}")
    _validate_contiguous_tensor(
        gate,
        name="gate",
        device=device,
        dtypes=param_dtypes,
        expected_shape=(gate_b, d),
    )

    for name_1d, t_1d in (
        ("bias_1d", bias_1d),
        ("weight", weight),
        ("bias", bias),
    ):
        if t_1d is not None:
            _validate_contiguous_tensor(
                t_1d,
                name=name_1d,
                device=device,
                dtypes=param_dtypes,
                expected_shape=(d,),
            )

    mod_batch: int | None = None
    for mod_name, mod_t in (("next_scale", next_scale), ("next_shift", next_shift)):
        if mod_t is None:
            continue
        if not isinstance(mod_t, torch.Tensor):
            raise TypeError(
                f"{mod_name} must be a torch.Tensor, got {type(mod_t).__name__}"
            )
        if mod_t.ndim != 2 or int(mod_t.shape[1]) != d:
            raise ValueError(
                f"{mod_name} must be 2D [B, {d}], got shape {tuple(mod_t.shape)}"
            )
        b_dim = int(mod_t.shape[0])
        if m > 0:
            if b_dim <= 0 or m % b_dim != 0:
                raise ValueError(
                    f"{mod_name} batch dim B={b_dim} must divide M={m} evenly"
                )
        elif b_dim < 0:
            raise ValueError(f"{mod_name} batch dim must be non-negative, got {b_dim}")
        if mod_batch is not None and b_dim != mod_batch:
            raise ValueError(
                f"next_scale and next_shift must share batch size B, "
                f"got {mod_batch} and {b_dim}"
            )
        mod_batch = b_dim
        _validate_contiguous_tensor(
            mod_t,
            name=mod_name,
            device=device,
            dtypes=param_dtypes,
            expected_shape=(b_dim, d),
        )

    res_out_t = (
        torch.empty((m, d), dtype=residual.dtype, device=device)
        if residual_out is None
        else residual_out
    )
    fp4_t = (
        torch.empty((m, d // 2), dtype=torch.uint8, device=device)
        if out_fp4 is None
        else out_fp4
    )
    sf_t = (
        torch.empty(s_shape, dtype=torch.float8_e4m3fn, device=device)
        if out_scales is None
        else out_scales
    )

    _validate_contiguous_tensor(
        res_out_t,
        name="residual_out",
        device=device,
        dtypes=(residual.dtype,),
        expected_shape=(m, d),
    )
    _validate_contiguous_tensor(
        fp4_t,
        name="out_fp4",
        device=device,
        dtypes=SUPPORTED_FP4_DTYPES,
        expected_shape=(m, d // 2),
    )
    allowed_scale_shapes: tuple[tuple[int, ...], ...] = (
        (s_shape, (s_shape[0] * s_shape[1],))
        if scale_layout == "swizzled"
        else (s_shape,)
    )
    _validate_contiguous_tensor(
        sf_t,
        name="out_scales",
        device=device,
        dtypes=SUPPORTED_SCALE_DTYPES,
        allowed_shapes=allowed_scale_shapes,
    )

    _check_aliasing(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        bias_1d=bias_1d,
        residual_out=res_out_t,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        global_scale=global_scale,
        out_fp4=fp4_t,
        out_scales=sf_t,
    )

    gate_seq_len = (m // gate_b) if (m > 0 and gate_b > 0) else 1
    mod_seq_len = (m // mod_batch) if (m > 0 and mod_batch is not None) else 1
    return m, d, gate_seq_len, mod_seq_len, eps_f, cuda_dev, res_out_t, fp4_t, sf_t


def fused_adaln_gate_residual_quant_nvfp4(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    global_scale: torch.Tensor,
    bias_1d: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    out_fp4: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
    norm_mode: str = "layer",
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
    use_pdl: bool | None = None,
    fast_math: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute fused gated residual + LayerNorm/RMSNorm + AdaLN -> NVFP4.

    Returns ``(residual_out, out_fp4, out_scales)``. Capture-safe for CUDA
    Graphs when pre-compiled and given caller-owned output buffers.
    """
    (
        m,
        d,
        gate_seq_len,
        mod_seq_len,
        eps_f,
        cuda_dev,
        res_out_t,
        fp4_t,
        sf_t,
    ) = _validate_runtime_inputs(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        global_scale=global_scale,
        residual_out=residual_out,
        out_fp4=out_fp4,
        out_scales=out_scales,
        bias_1d=bias_1d,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        norm_mode=norm_mode,
        eps=eps,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
        require_cuda=True,
    )
    if m == 0:
        return res_out_t, fp4_t, sf_t

    vec_io = _can_use_vec_io(
        residual,
        sublayer,
        gate,
        bias_1d,
        res_out_t,
        weight,
        bias,
        next_scale,
        next_shift,
        fp4_t,
    )
    in_tag = _DTYPE_TO_TAG[residual.dtype]
    gate_tag = _DTYPE_TO_TAG[gate.dtype]
    b1d_tag = "none" if bias_1d is None else _DTYPE_TO_TAG[bias_1d.dtype]
    w_tag = "none" if weight is None else _DTYPE_TO_TAG[weight.dtype]
    b_tag = "none" if bias is None else _DTYPE_TO_TAG[bias.dtype]
    nsc_tag = "none" if next_scale is None else _DTYPE_TO_TAG[next_scale.dtype]
    nsh_tag = "none" if next_shift is None else _DTYPE_TO_TAG[next_shift.dtype]

    carrier = compile_fused_adaln_gate_residual_quant_nvfp4(
        hidden_size=d,
        in_dtype=in_tag,
        norm_mode=norm_mode,
        gate_dtype=gate_tag,
        bias_1d_dtype=b1d_tag,
        weight_dtype=w_tag,
        bias_dtype=b_tag,
        next_scale_dtype=nsc_tag,
        next_shift_dtype=nsh_tag,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
        vec_io=vec_io,
        device=cuda_dev,
    )

    if (
        isinstance(carrier, DeferredCuTeKernel)
        or planning()
        or compile_only_launches_enabled()
    ):
        _record_and_retain(carrier)
        return res_out_t, fp4_t, sf_t

    assert isinstance(carrier, _CompiledAdaLnGateResidualNvfp4)
    in_ct = _TAG_TO_CUTE_DTYPE[in_tag]
    in_align = 16 if vec_io else _TAG_TO_ELEM_BYTES[in_tag]
    gs_addr = int(global_scale.data_ptr())

    def _ptr_for_opt(tensor: torch.Tensor | None, tag: str):
        if tensor is None:
            return make_ptr(Float32, gs_addr, cute.AddressSpace.gmem, assumed_align=4)
        ct = _TAG_TO_CUTE_DTYPE[tag]
        align = 16 if vec_io else _TAG_TO_ELEM_BYTES[tag]
        return make_ptr(
            ct, int(tensor.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
        )

    res_p = make_ptr(
        in_ct, int(residual.data_ptr()), cute.AddressSpace.gmem, assumed_align=in_align
    )
    sub_p = make_ptr(
        in_ct, int(sublayer.data_ptr()), cute.AddressSpace.gmem, assumed_align=in_align
    )
    gate_p = _ptr_for_opt(gate, gate_tag)
    b1d_p = _ptr_for_opt(bias_1d, b1d_tag)
    res_out_p = make_ptr(
        in_ct, int(res_out_t.data_ptr()), cute.AddressSpace.gmem, assumed_align=in_align
    )
    w_p = _ptr_for_opt(weight, w_tag)
    b_p = _ptr_for_opt(bias, b_tag)
    nsc_p = _ptr_for_opt(next_scale, nsc_tag)
    nsh_p = _ptr_for_opt(next_shift, nsh_tag)
    gs_p = make_ptr(Float32, gs_addr, cute.AddressSpace.gmem, assumed_align=4)
    fp4_align = 8 if vec_io else 1
    out_fp4_p = make_ptr(
        Uint8, int(fp4_t.data_ptr()), cute.AddressSpace.gmem, assumed_align=fp4_align
    )
    out_sf_p = make_ptr(
        Uint8, int(sf_t.data_ptr()), cute.AddressSpace.gmem, assumed_align=1
    )

    with torch.cuda.device(cuda_dev):
        cu_stream = current_cuda_stream()
        run_compiled(
            carrier.raw,
            (
                res_p,
                sub_p,
                gate_p,
                b1d_p,
                res_out_p,
                w_p,
                b_p,
                nsc_p,
                nsh_p,
                gs_p,
                out_fp4_p,
                out_sf_p,
                Int32(m),
                Int32(gate_seq_len),
                Int32(mod_seq_len),
                Float32(eps_f),
                cu_stream,
            ),
        )
    return res_out_t, fp4_t, sf_t


__all__ = [
    "FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_ID",
    "FUSED_ADALN_GATE_RESIDUAL_QUANT_NVFP4_COMPILE_VERSION",
    "FusedAdaLnGateResidualQuantNvfp4Kernel",
    "MAX_HIDDEN_SIZE",
    "MMA_TILE_K_SF",
    "MMA_TILE_M",
    "PDL_ENV_VAR",
    "SF_BLOCK_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_FP4_DTYPES",
    "SUPPORTED_NORM_MODES",
    "SUPPORTED_PARAM_DTYPES",
    "SUPPORTED_SCALE_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "allocate_outputs",
    "cache_size",
    "clear_caches",
    "compile_fused_adaln_gate_residual_quant_nvfp4",
    "fused_adaln_gate_residual_quant_nvfp4",
    "is_supported",
    "make_compile_args",
    "scale_storage_shape",
    "validate_geometry",
]
