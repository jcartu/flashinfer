# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused LayerNorm (+ residual + affine/AdaLN) -> NVFP4.

Collapses optional residual add/writeback, FP32 anchor-shifted Chan parallel
Welford LayerNorm, optional affine (``weight``/``bias``), optional AdaLN
modulation (``norm * (1.0 + scale) + shift``), and inline register-level
block-16 NVFP4 quantization (packed ``fp4_e2m1`` + ``fp8_e4m3`` scales in
either ``"linear"`` or 128x4 MMA ``"swizzled"`` layout with deterministic
M-padding and K-tail zeroing) into a single SM120 CTA-per-row kernel.

Design highlights:
  - Anchor-shifted Chan parallel Welford keeps the row anchor ``h[row, 0]``
    separate from the shifted mean through block accumulation, warp reduction,
    inter-warp reduction, and Pass-2 centering ``(h - anchor) - shifted_mean``.
    This prevents catastrophic cancellation under large DC offsets (such as
    ``1000.0 + eps`` with a BF16 DC base plus residual) and yields exact zero
    variance on constant inputs.
  - Exact ``sqrt`` + ``div_rn_f32`` when ``fast_math=False`` (default), and
    live native ``b12x._lib.intrinsics.quantization.quantize_block_fp4``
    for exact E2M1 midpoint ties, zero blocks, and saturated blocks.
  - Dynamic runtime ``M``, ``seq_len = M // B``, and ``eps`` (never compiled
    into kernel keys), preserving cache size 1 across varying token counts.
  - Coherent global loads only (zero ``ld.global.nc``), optional SM120 PDL
    (``griddepcontrol_wait`` before the first global load/store and
    ``griddepcontrol_launch_dependents`` after the final store), and full
    alignment fallback for contiguous non-16B-aligned slices.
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
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.intrinsics.constants import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    SF_VEC_SIZE,
    _FP4_MAG_LUT,
)
from b12x._lib.intrinsics.conversion import (
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import (
    align_up,
    cvt_f32_to_bf16_bits,
    div_rn_f32,
    rcp_approx_ftz,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_bf16,
    ld_global_f32,
    ld_global_u16,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u8,
    st_global_u16,
    st_global_u64,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import (
    max_abs_16,
    quantize_block_fp4,
    quantize_block_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

FUSED_LAYERNORM_NVFP4_COMPILE_ID = "quantization.fused_layer_norm_quant_nvfp4"
FUSED_LAYERNORM_NVFP4_COMPILE_VERSION = 1
SF_BLOCK_SIZE = SF_VEC_SIZE
MMA_TILE_M = 128
MMA_TILE_K_SF = 4
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled")
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
SUPPORTED_FP4_DTYPES = (torch.uint8, torch.float4_e2m1fn_x2)
SUPPORTED_SCALE_DTYPES = (torch.float8_e4m3fn, torch.uint8)

_INT32_MAX = (1 << 31) - 1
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
        raise ValueError(f"eps must be a finite positive float, got {eps!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be a finite positive float, got {eps!r}")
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
    if parsed is None:
        if not torch.cuda.is_available():
            if is_deferred:
                return torch.device("cuda", 0), 0
            raise RuntimeError("CUDA device is unavailable for compilation")
        idx = int(torch.cuda.current_device())
        if idx < 0 or idx > _MAX_DEVICE_ORDINAL:
            raise ValueError(f"CUDA device ordinal {idx} out of signed int8 range")
        return torch.device("cuda", idx), idx

    assert isinstance(parsed, torch.device)
    if parsed.index is None:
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
    return bool(default_is_supported(parsed))


def _normalize_dtype_tag(dtype: torch.dtype | str, *, name: str) -> str:
    if isinstance(dtype, torch.dtype):
        tag = _DTYPE_TO_TAG.get(dtype)
        if tag is None:
            raise ValueError(f"{name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
        return tag
    if isinstance(dtype, str) and dtype in ("bf16", "fp16", "fp32"):
        return dtype
    raise ValueError(f"{name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}")


def _normalize_opt_param_dtype_tag(
    dtype: torch.dtype | str | None,
    *,
    in_dtype_tag: str,
    name: str,
) -> str:
    if dtype is None or dtype == "none":
        return "none"
    tag = _normalize_dtype_tag(dtype, name=name)
    if tag not in (in_dtype_tag, "fp32"):
        raise ValueError(
            f"{name} dtype {tag!r} must match input dtype {in_dtype_tag!r} or 'fp32'"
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


def validate_layer_norm_nvfp4_geometry(
    *,
    hidden_size: int,
    in_dtype: torch.dtype | str,
    has_residual: bool = False,
    has_residual_out: bool = False,
    weight_dtype: torch.dtype | str | None = None,
    bias_dtype: torch.dtype | str | None = None,
    shift_dtype: torch.dtype | str | None = None,
    scale_dtype: torch.dtype | str | None = None,
    scale_layout: str = "swizzled",
    use_pdl: bool = False,
    fast_math: bool = False,
    vec_io: bool = True,
) -> tuple[int, str, bool, bool, str, str, str, str, str, bool, bool, bool]:
    """Validate and canonicalize static kernel configuration arguments."""
    n = _require_strict_int(hidden_size, name="hidden_size")
    if n <= 0 or n > _INT32_MAX:
        raise ValueError(
            f"hidden_size must be in [1, {_INT32_MAX}], got {hidden_size!r}"
        )
    if n % SF_BLOCK_SIZE != 0:
        raise ValueError(f"hidden_size must be a multiple of {SF_BLOCK_SIZE}, got {n}")
    cols_sf = n // SF_BLOCK_SIZE
    cols_sf_padded = align_up(cols_sf, MMA_TILE_K_SF)
    if cols_sf_padded > _INT32_MAX:
        raise ValueError(f"padded scale columns {cols_sf_padded} exceed Int32 domain")

    in_tag = _normalize_dtype_tag(in_dtype, name="in_dtype")
    res_flag = _require_strict_bool(has_residual, name="has_residual")
    res_out_flag = _require_strict_bool(has_residual_out, name="has_residual_out")
    if res_out_flag and not res_flag:
        raise ValueError("has_residual_out=True requires has_residual=True")

    w_tag = _normalize_opt_param_dtype_tag(
        weight_dtype, in_dtype_tag=in_tag, name="weight_dtype"
    )
    b_tag = _normalize_opt_param_dtype_tag(
        bias_dtype, in_dtype_tag=in_tag, name="bias_dtype"
    )
    sh_tag = _normalize_opt_param_dtype_tag(
        shift_dtype, in_dtype_tag=in_tag, name="shift_dtype"
    )
    sc_tag = _normalize_opt_param_dtype_tag(
        scale_dtype, in_dtype_tag=in_tag, name="scale_dtype"
    )

    if scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    pdl_flag = _require_strict_bool(use_pdl, name="use_pdl")
    fm_flag = _require_strict_bool(fast_math, name="fast_math")
    vec_flag = _require_strict_bool(vec_io, name="vec_io")
    return (
        n,
        in_tag,
        res_flag,
        res_out_flag,
        w_tag,
        b_tag,
        sh_tag,
        sc_tag,
        scale_layout,
        pdl_flag,
        fm_flag,
        vec_flag,
    )


def scale_storage_shape(
    m: int,
    n: int,
    *,
    scale_layout: str = "swizzled",
) -> tuple[int, int]:
    """Return the canonical 2D scale-factor storage shape for ``(m, n)``."""
    m_i = _require_strict_int(m, name="m")
    n_i = _require_strict_int(n, name="n")
    if m_i < 0 or m_i > _INT32_MAX:
        raise ValueError(f"m must be in [0, {_INT32_MAX}], got {m!r}")
    if n_i <= 0 or n_i > _INT32_MAX or n_i % SF_BLOCK_SIZE != 0:
        raise ValueError(
            f"n must be a positive multiple of {SF_BLOCK_SIZE} in Int32 range, got {n!r}"
        )
    if scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, "
            f"got {scale_layout!r}"
        )
    cols_sf = n_i // SF_BLOCK_SIZE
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
    n: int,
    *,
    scale_layout: str = "swizzled",
    device: torch.device | str = "cuda",
    fp4_dtype: torch.dtype = torch.uint8,
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate caller-owned ``(out_fp4, out_scales)`` buffers."""
    if fp4_dtype not in SUPPORTED_FP4_DTYPES:
        raise ValueError(
            f"fp4_dtype must be one of {SUPPORTED_FP4_DTYPES}, got {fp4_dtype!r}"
        )
    if scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise ValueError(
            f"scale_dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}"
        )
    s_shape = scale_storage_shape(m, n, scale_layout=scale_layout)
    out_fp4 = torch.empty((m, n // 2), dtype=fp4_dtype, device=device)
    out_scales = torch.empty(s_shape, dtype=scale_dtype, device=device)
    return out_fp4, out_scales


class FusedLayerNormQuantNvfp4Kernel:
    """Single-launch SM120 CuTe-DSL anchor-shifted Chan Welford LayerNorm -> NVFP4 kernel."""

    def __init__(
        self,
        *,
        hidden_size: int,
        in_dtype: torch.dtype | str = torch.bfloat16,
        has_residual: bool = False,
        has_residual_out: bool = False,
        weight_dtype: torch.dtype | str | None = None,
        bias_dtype: torch.dtype | str | None = None,
        shift_dtype: torch.dtype | str | None = None,
        scale_dtype: torch.dtype | str | None = None,
        scale_layout: str = "swizzled",
        use_pdl: bool = False,
        fast_math: bool = False,
        vec_io: bool = True,
    ) -> None:
        (
            n,
            in_tag,
            res_flag,
            res_out_flag,
            w_tag,
            b_tag,
            sh_tag,
            sc_tag,
            layout,
            pdl_flag,
            fm_flag,
            vec_flag,
        ) = validate_layer_norm_nvfp4_geometry(
            hidden_size=hidden_size,
            in_dtype=in_dtype,
            has_residual=has_residual,
            has_residual_out=has_residual_out,
            weight_dtype=weight_dtype,
            bias_dtype=bias_dtype,
            shift_dtype=shift_dtype,
            scale_dtype=scale_dtype,
            scale_layout=scale_layout,
            use_pdl=use_pdl,
            fast_math=fast_math,
            vec_io=vec_io,
        )
        self.hidden_size = n
        self.num_blocks = n // SF_BLOCK_SIZE
        self.cols_sf_padded = (
            align_up(self.num_blocks, MMA_TILE_K_SF)
            if layout == "swizzled"
            else self.num_blocks
        )
        self.k_tiles = self.cols_sf_padded // MMA_TILE_K_SF
        self.in_dtype = in_tag
        self.has_residual = res_flag
        self.has_residual_out = res_out_flag
        self.weight_dtype = w_tag
        self.bias_dtype = b_tag
        self.shift_dtype = sh_tag
        self.scale_dtype = sc_tag
        self.has_weight = w_tag != "none"
        self.has_bias = b_tag != "none"
        self.has_shift = sh_tag != "none"
        self.has_scale = sc_tag != "none"
        self.scale_layout = layout
        self.use_pdl = pdl_flag
        self.fast_math = fm_flag
        self.vec_io = vec_flag

        self.threads_per_cta = _select_cta_threads(n)
        self.num_warps = self.threads_per_cta // 32
        self.warp_reduce_steps = int(math.log2(self.num_warps))
        self.blocks_per_thread = (
            self.num_blocks + self.threads_per_cta - 1
        ) // self.threads_per_cta
        self.cache_in_regs = self.blocks_per_thread <= _MAX_REG_CACHE_BLOCKS

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        res_out_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        shift_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        global_scale_ptr: cute.Pointer,
        out_fp4_ptr: cute.Pointer,
        out_scales_ptr: cute.Pointer,
        m: Int32,
        seq_len: Int32,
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
            _one_tensor(x_ptr),
            _one_tensor(res_ptr),
            _one_tensor(res_out_ptr),
            _one_tensor(weight_ptr),
            _one_tensor(bias_ptr),
            _one_tensor(shift_ptr),
            _one_tensor(scale_ptr),
            _one_tensor(global_scale_ptr),
            _one_tensor(out_fp4_ptr),
            _one_tensor(out_scales_ptr),
            m,
            seq_len,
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
        addr = get_ptr_as_int64(src, elem_idx)
        if const_expr(dtype_tag == "bf16"):
            return Float32(ld_global_bf16(addr))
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
    def _store_block16_from_f32(
        self,
        dst: cute.Tensor,
        base_elem: Int64,
        vals: cute.Tensor,
        dtype_tag: cutlass.Constexpr[str],
    ) -> None:
        if const_expr(self.vec_io):
            if const_expr(dtype_tag == "fp32"):
                for g in cutlass.range_constexpr(4):
                    st_global_v4_f32(
                        get_ptr_as_int64(dst, base_elem + Int64(g * 4)),
                        vals[g * 4 + 0],
                        vals[g * 4 + 1],
                        vals[g * 4 + 2],
                        vals[g * 4 + 3],
                    )
            else:
                for half in cutlass.range_constexpr(2):
                    pw = cute.make_rmem_tensor((4,), Uint32)
                    for j in cutlass.range_constexpr(4):
                        v0 = vals[half * 8 + j * 2 + 0]
                        v1 = vals[half * 8 + j * 2 + 1]
                        if const_expr(dtype_tag == "bf16"):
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
                if const_expr(dtype_tag == "bf16"):
                    st_global_u16(addr, cvt_f32_to_bf16_bits(v))
                elif const_expr(dtype_tag == "fp16"):
                    st_global_u16(addr, pack_f32x2_to_f16x2(v, Float32(0.0)))
                else:
                    st_global_f32(addr, v)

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
        # 1/16 = 0.0625 is an exact power of two in IEEE-754 FP32.
        blk_mean = (s01 + s23) * Float32(0.0625)
        blk_m2 = Float32(0.0)
        for e in cutlass.range_constexpr(16):
            diff = d_blk[e] - blk_mean
            blk_m2 = blk_m2 + diff * diff
        return blk_mean, blk_m2

    @cute.jit
    def _quantize_and_store_block(
        self,
        d_blk: cute.Tensor,
        row: Int32,
        batch_idx: Int32,
        blk: Int32,
        row_shifted_mean: Float32,
        inv_std: Float32,
        gs_val: Float32,
        weight: cute.Tensor,
        bias: cute.Tensor,
        shift: cute.Tensor,
        scale: cute.Tensor,
        out_fp4: cute.Tensor,
        out_scales: cute.Tensor,
    ) -> None:
        col0 = Int64(blk) * Int64(SF_BLOCK_SIZE)
        y_blk = cute.make_rmem_tensor((16,), Float32)

        for e in cutlass.range_constexpr(16):
            y_blk[e] = (d_blk[e] - row_shifted_mean) * inv_std

        if const_expr(self.has_weight):
            w_blk = self._load_block16_f32(weight, col0, self.weight_dtype)
            for e in cutlass.range_constexpr(16):
                y_blk[e] = y_blk[e] * w_blk[e]

        if const_expr(self.has_bias):
            b_blk = self._load_block16_f32(bias, col0, self.bias_dtype)
            for e in cutlass.range_constexpr(16):
                y_blk[e] = y_blk[e] + b_blk[e]

        if const_expr(self.has_scale or self.has_shift):
            mod_base = Int64(batch_idx) * Int64(self.hidden_size) + col0
            if const_expr(self.has_scale):
                sc_blk = self._load_block16_f32(scale, mod_base, self.scale_dtype)
                for e in cutlass.range_constexpr(16):
                    y_blk[e] = y_blk[e] * (Float32(1.0) + sc_blk[e])
            if const_expr(self.has_shift):
                sh_blk = self._load_block16_f32(shift, mod_base, self.shift_dtype)
                for e in cutlass.range_constexpr(16):
                    y_blk[e] = y_blk[e] + sh_blk[e]

        block_max = max_abs_16(y_blk)
        if const_expr(self.fast_math):
            packed64, scale_byte = quantize_block_fp4_fast(y_blk, block_max, gs_val)
        else:
            packed64, scale_byte = quantize_block_fp4(y_blk, block_max, gs_val)

        self._store_packed_fp4_block(out_fp4, row, blk, packed64)
        sf_off = self._scale_flat_offset(row, blk)
        st_global_u8(get_ptr_as_int64(out_scales, sf_off), scale_byte)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        residual_out: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        shift: cute.Tensor,
        scale: cute.Tensor,
        global_scale: cute.Tensor,
        out_fp4: cute.Tensor,
        out_scales: cute.Tensor,
        m: Int32,
        seq_len: Int32,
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

        # Under SM120 PDL, wait strictly before the first global load or store.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if row < m:
            row_base = Int64(row) * Int64(self.hidden_size)
            gs_val = ld_global_f32(get_ptr_as_int64(global_scale, Int64(0)))

            # Broadcast row anchor h[row, 0] in FP32 to remove large DC offsets.
            anchor = Float32(0.0)
            if tid == Int32(0):
                a0 = self._load_scalar_f32(x, row_base, self.in_dtype)
                if const_expr(self.has_residual):
                    a0 = a0 + self._load_scalar_f32(residual, row_base, self.in_dtype)
                if const_expr(self.num_warps > 1):
                    s_anchor[Int32(0)] = a0
                anchor = a0
            if const_expr(self.num_warps > 1):
                cute.arch.sync_threads()
                anchor = s_anchor[Int32(0)]
            else:
                anchor = Float32(cute.arch.shuffle_sync(anchor, offset=0))

            # Pass 1: anchor-shifted block-16 statistics (+ optional register cache).
            t_n = Int32(0)
            t_mean = Float32(0.0)
            t_m2 = Float32(0.0)

            if const_expr(self.cache_in_regs):
                d_cache = cute.make_rmem_tensor(
                    (self.blocks_per_thread * SF_BLOCK_SIZE,), Float32
                )
                for b_it in cutlass.range_constexpr(self.blocks_per_thread):
                    blk = tid + Int32(b_it * self.threads_per_cta)
                    if blk < Int32(self.num_blocks):
                        elem0 = row_base + Int64(blk) * Int64(SF_BLOCK_SIZE)
                        h_blk = self._load_block16_f32(x, elem0, self.in_dtype)
                        if const_expr(self.has_residual):
                            r_blk = self._load_block16_f32(
                                residual, elem0, self.in_dtype
                            )
                            for e in cutlass.range_constexpr(16):
                                h_blk[e] = h_blk[e] + r_blk[e]
                        if const_expr(self.has_residual_out):
                            self._store_block16_from_f32(
                                residual_out, elem0, h_blk, self.in_dtype
                            )
                        d_blk = cute.make_rmem_tensor((16,), Float32)
                        for e in cutlass.range_constexpr(16):
                            dv = h_blk[e] - anchor
                            d_blk[e] = dv
                            d_cache[b_it * SF_BLOCK_SIZE + e] = dv
                        b_mean, b_m2 = self._block16_shifted_stats(d_blk)
                        t_n, t_mean, t_m2 = self._chan_combine(
                            t_n, t_mean, t_m2, Int32(SF_BLOCK_SIZE), b_mean, b_m2
                        )
            else:
                blk = tid
                while blk < Int32(self.num_blocks):
                    elem0 = row_base + Int64(blk) * Int64(SF_BLOCK_SIZE)
                    h_blk = self._load_block16_f32(x, elem0, self.in_dtype)
                    if const_expr(self.has_residual):
                        r_blk = self._load_block16_f32(residual, elem0, self.in_dtype)
                        for e in cutlass.range_constexpr(16):
                            h_blk[e] = h_blk[e] + r_blk[e]
                    d_blk = cute.make_rmem_tensor((16,), Float32)
                    for e in cutlass.range_constexpr(16):
                        d_blk[e] = h_blk[e] - anchor
                    b_mean, b_m2 = self._block16_shifted_stats(d_blk)
                    t_n, t_mean, t_m2 = self._chan_combine(
                        t_n, t_mean, t_m2, Int32(SF_BLOCK_SIZE), b_mean, b_m2
                    )
                    blk = blk + Int32(self.threads_per_cta)

            # Warp-level Chan reduction (shifted mean preserved separate from anchor).
            w_n, w_mean, w_m2 = self._warp_chan_reduce(t_n, t_mean, t_m2, lane, 32, 5)

            row_shifted_mean = Float32(0.0)
            inv_std = Float32(0.0)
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
                            var = tot_m2 * Float32(1.0 / float(self.hidden_size))
                            rstd = cute.math.rsqrt(var + eps, fastmath=True)
                        else:
                            var = div_rn_f32(tot_m2, Float32(self.hidden_size))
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
                        var = w_m2 * Float32(1.0 / float(self.hidden_size))
                        inv_std = cute.math.rsqrt(var + eps, fastmath=True)
                    else:
                        var = div_rn_f32(w_m2, Float32(self.hidden_size))
                        std = cute.math.sqrt(var + eps, fastmath=False)
                        inv_std = div_rn_f32(Float32(1.0), std)
                    row_shifted_mean = w_mean
                row_shifted_mean = Float32(
                    cute.arch.shuffle_sync(row_shifted_mean, offset=0)
                )
                inv_std = Float32(cute.arch.shuffle_sync(inv_std, offset=0))

            batch_idx = Int32(0)
            if const_expr(self.has_shift or self.has_scale):
                batch_idx = row // seq_len

            # Pass 2: centered normalize, affine/AdaLN, block-16 NVFP4 quant & store.
            if const_expr(self.cache_in_regs):
                for b_it in cutlass.range_constexpr(self.blocks_per_thread):
                    blk = tid + Int32(b_it * self.threads_per_cta)
                    if blk < Int32(self.num_blocks):
                        d_blk = cute.make_rmem_tensor((16,), Float32)
                        for e in cutlass.range_constexpr(16):
                            d_blk[e] = d_cache[b_it * SF_BLOCK_SIZE + e]
                        self._quantize_and_store_block(
                            d_blk,
                            row,
                            batch_idx,
                            blk,
                            row_shifted_mean,
                            inv_std,
                            gs_val,
                            weight,
                            bias,
                            shift,
                            scale,
                            out_fp4,
                            out_scales,
                        )
            else:
                blk = tid
                while blk < Int32(self.num_blocks):
                    elem0 = row_base + Int64(blk) * Int64(SF_BLOCK_SIZE)
                    h_blk = self._load_block16_f32(x, elem0, self.in_dtype)
                    if const_expr(self.has_residual):
                        r_blk = self._load_block16_f32(residual, elem0, self.in_dtype)
                        for e in cutlass.range_constexpr(16):
                            h_blk[e] = h_blk[e] + r_blk[e]
                    if const_expr(self.has_residual_out):
                        self._store_block16_from_f32(
                            residual_out, elem0, h_blk, self.in_dtype
                        )
                    d_blk = cute.make_rmem_tensor((16,), Float32)
                    for e in cutlass.range_constexpr(16):
                        d_blk[e] = h_blk[e] - anchor
                    self._quantize_and_store_block(
                        d_blk,
                        row,
                        batch_idx,
                        blk,
                        row_shifted_mean,
                        inv_std,
                        gs_val,
                        weight,
                        bias,
                        shift,
                        scale,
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
class _CompiledLayerNormNvfp4:
    raw: Any
    spec: KernelCompileSpec
    hidden_size: int
    in_dtype: str
    has_residual: bool
    has_residual_out: bool
    weight_dtype: str
    bias_dtype: str
    shift_dtype: str
    scale_dtype: str
    scale_layout: str
    use_pdl: bool
    fast_math: bool
    vec_io: bool
    device_index: int


_PROGRAM_CACHE: dict[tuple[object, ...], _CompiledLayerNormNvfp4] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)

_SPEC_LABELS = (
    "hidden_size",
    "in_dtype",
    "has_residual",
    "has_residual_out",
    "weight_dtype",
    "bias_dtype",
    "shift_dtype",
    "scale_dtype",
    "scale_layout",
    "use_pdl",
    "fast_math",
    "vec_io",
)


def clear_caches() -> None:
    """Clear compiled LayerNorm -> NVFP4 program entries."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def cache_size() -> int:
    """Return the number of compiled LayerNorm -> NVFP4 programs cached."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


def make_compile_args(
    *,
    in_dtype: str,
    weight_dtype: str,
    bias_dtype: str,
    shift_dtype: str,
    scale_dtype: str,
    vec_io: bool,
) -> tuple[object, ...]:
    """Construct representative compile-time pointer and scalar ABI arguments."""
    in_ct = _TAG_TO_CUTE_DTYPE[in_dtype]
    in_align = 16 if vec_io else _TAG_TO_ELEM_BYTES[in_dtype]

    def _opt_ptr(tag: str):
        ct = _TAG_TO_CUTE_DTYPE[tag]
        align = 4 if tag == "none" else (16 if vec_io else _TAG_TO_ELEM_BYTES[tag])
        return make_ptr(ct, 16, cute.AddressSpace.gmem, assumed_align=align)

    x_p = make_ptr(in_ct, 16, cute.AddressSpace.gmem, assumed_align=in_align)
    res_p = make_ptr(in_ct, 16, cute.AddressSpace.gmem, assumed_align=in_align)
    res_out_p = make_ptr(in_ct, 16, cute.AddressSpace.gmem, assumed_align=in_align)
    w_p = _opt_ptr(weight_dtype)
    b_p = _opt_ptr(bias_dtype)
    sh_p = _opt_ptr(shift_dtype)
    sc_p = _opt_ptr(scale_dtype)
    gs_p = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    fp4_align = 8 if vec_io else 1
    out_fp4_p = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=fp4_align)
    out_sf_p = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
    return (
        x_p,
        res_p,
        res_out_p,
        w_p,
        b_p,
        sh_p,
        sc_p,
        gs_p,
        out_fp4_p,
        out_sf_p,
        Int32(1),
        Int32(1),
        Float32(1e-5),
    )


_PDL_ENV_VAR = "B12X_FUSED_LN_QUANT_NVFP4_PDL"


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(device, env_var=_PDL_ENV_VAR, default=False)
        )
    return _require_strict_bool(use_pdl, name="use_pdl")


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
        n,
        in_tag,
        res_flag,
        res_out_flag,
        w_tag,
        b_tag,
        sh_tag,
        sc_tag,
        layout,
        pdl_flag,
        fm_flag,
        vec_flag,
    ) = spec_key

    compile_spec = KernelCompileSpec.from_key(
        FUSED_LAYERNORM_NVFP4_COMPILE_ID,
        FUSED_LAYERNORM_NVFP4_COMPILE_VERSION,
        spec_key,
        labels=_SPEC_LABELS,
    )
    compile_args = make_compile_args(
        in_dtype=in_tag,
        weight_dtype=w_tag,
        bias_dtype=b_tag,
        shift_dtype=sh_tag,
        scale_dtype=sc_tag,
        vec_io=vec_flag,
    )

    if is_deferred:
        kernel = FusedLayerNormQuantNvfp4Kernel(
            hidden_size=n,
            in_dtype=in_tag,
            has_residual=res_flag,
            has_residual_out=res_out_flag,
            weight_dtype=w_tag,
            bias_dtype=b_tag,
            shift_dtype=sh_tag,
            scale_dtype=sc_tag,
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

    if not is_supported(dev):
        raise RuntimeError(
            f"fused_layer_norm_quant_nvfp4 requires an SM120/SM121 CUDA device, got {dev}"
        )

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
                "fused_layer_norm_quant_nvfp4 encountered a compile cache miss "
                "during CUDA Graph capture; pre-compile via "
                "compile_fused_layer_norm_quant_nvfp4(...) before capturing"
            )
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=FusedLayerNormQuantNvfp4Kernel,
            cache_key=spec_key,
        )
        kernel = FusedLayerNormQuantNvfp4Kernel(
            hidden_size=n,
            in_dtype=in_tag,
            has_residual=res_flag,
            has_residual_out=res_out_flag,
            weight_dtype=w_tag,
            bias_dtype=b_tag,
            shift_dtype=sh_tag,
            scale_dtype=sc_tag,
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
        carrier = _CompiledLayerNormNvfp4(
            raw=raw,
            spec=compile_spec,
            hidden_size=n,
            in_dtype=in_tag,
            has_residual=res_flag,
            has_residual_out=res_out_flag,
            weight_dtype=w_tag,
            bias_dtype=b_tag,
            shift_dtype=sh_tag,
            scale_dtype=sc_tag,
            scale_layout=layout,
            use_pdl=pdl_flag,
            fast_math=fm_flag,
            vec_io=vec_flag,
            device_index=dev_idx,
        )
        attach_programs(carrier, raw)
        load_programs(carrier)
    return carrier


def _compile_or_get_cached(
    spec_key: tuple[Any, ...],
    dev: torch.device,
    dev_idx: int,
    *,
    is_deferred: bool,
    stream: cuda.CUstream | None = None,
):
    cache_key = (dev_idx, *spec_key)

    if is_deferred:
        return _compile_device(spec_key, dev, dev_idx, is_deferred=True, stream=stream)

    with _PROGRAM_CACHE_LOCK:
        cached = _PROGRAM_CACHE.get(cache_key)
    if cached is not None:
        _record_and_retain(cached)
        return cached

    carrier = _compile_device(spec_key, dev, dev_idx, is_deferred=False, stream=stream)
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE[cache_key] = carrier
    _record_and_retain(carrier)
    return carrier


def compile_fused_layer_norm_quant_nvfp4(
    *,
    hidden_size: int,
    in_dtype: torch.dtype | str = torch.bfloat16,
    has_residual: bool = False,
    has_residual_out: bool = False,
    weight_dtype: torch.dtype | str | None = None,
    bias_dtype: torch.dtype | str | None = None,
    shift_dtype: torch.dtype | str | None = None,
    scale_dtype: torch.dtype | str | None = None,
    scale_layout: str = "swizzled",
    use_pdl: bool | None = None,
    fast_math: bool = False,
    vec_io: bool = True,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
):
    """Compile and cache ``FusedLayerNormQuantNvfp4Kernel`` for a static spec.

    Dynamic runtime ``M``, ``seq_len = M // B``, and ``eps`` are excluded from
    both the compile spec and program cache keys.
    """
    is_deferred = planning() or compile_only_launches_enabled()
    dev, dev_idx = _resolve_cuda_device_for_compile(device, is_deferred=is_deferred)
    pdl_flag = _resolve_use_pdl(use_pdl, dev)
    spec_key = validate_layer_norm_nvfp4_geometry(
        hidden_size=hidden_size,
        in_dtype=in_dtype,
        has_residual=has_residual,
        has_residual_out=has_residual_out,
        weight_dtype=weight_dtype,
        bias_dtype=bias_dtype,
        shift_dtype=shift_dtype,
        scale_dtype=scale_dtype,
        scale_layout=scale_layout,
        use_pdl=pdl_flag,
        fast_math=fast_math,
        vec_io=vec_io,
    )
    return _compile_or_get_cached(
        spec_key, dev, dev_idx, is_deferred=is_deferred, stream=stream
    )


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
    x: torch.Tensor,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_scales: torch.Tensor,
) -> None:
    """Enforce strict non-aliasing for outputs, parameters, and scalar scales.

    Exact same-buffer in-place ``residual_out`` aliasing ``x`` or ``residual``
    is permitted; all partial, mixed-dtype, parameter, scalar, and quantized
    output overlaps are rejected.
    """
    fp4_span = _contiguous_byte_span(out_fp4)
    sf_span = _contiguous_byte_span(out_scales)
    if _spans_overlap(fp4_span, sf_span):
        raise ValueError("out_fp4 and out_scales must not overlap")

    named_inputs: list[tuple[str, torch.Tensor]] = [
        ("x", x),
        ("global_scale", global_scale),
    ]
    if residual is not None:
        named_inputs.append(("residual", residual))
    for pname, ptensor in (
        ("weight", weight),
        ("bias", bias),
        ("shift", shift),
        ("scale", scale),
    ):
        if ptensor is not None:
            named_inputs.append((pname, ptensor))

    for out_name, out_span in (("out_fp4", fp4_span), ("out_scales", sf_span)):
        for in_name, in_tensor in named_inputs:
            if _spans_overlap(out_span, _contiguous_byte_span(in_tensor)):
                raise ValueError(f"Output {out_name} must not overlap input {in_name}")

    if residual_out is not None:
        ro_span = _contiguous_byte_span(residual_out)
        if _spans_overlap(ro_span, fp4_span):
            raise ValueError("residual_out must not overlap out_fp4")
        if _spans_overlap(ro_span, sf_span):
            raise ValueError("residual_out must not overlap out_scales")
        for pname, ptensor in (
            ("weight", weight),
            ("bias", bias),
            ("shift", shift),
            ("scale", scale),
            ("global_scale", global_scale),
        ):
            if ptensor is not None and _spans_overlap(
                ro_span, _contiguous_byte_span(ptensor)
            ):
                raise ValueError(f"residual_out must not overlap parameter {pname}")
        for in_name, in_tensor in (("x", x), ("residual", residual)):
            if in_tensor is None:
                continue
            if _spans_overlap(ro_span, _contiguous_byte_span(in_tensor)):
                if not _is_exact_same_buffer(residual_out, in_tensor):
                    raise ValueError(
                        f"residual_out partially or mixed-dtype overlaps {in_name}"
                    )


def _can_use_vec_io(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    out_fp4: torch.Tensor,
) -> bool:
    for tensor in (x, residual, residual_out, weight, bias, shift, scale):
        if tensor is not None and (int(tensor.data_ptr()) & 15) != 0:
            return False
    if (int(out_fp4.data_ptr()) & 7) != 0:
        return False
    return True


def _validate_runtime_inputs(
    *,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_scales: torch.Tensor,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    eps: float,
    scale_layout: str,
    use_pdl: bool | None,
    fast_math: bool,
    require_cuda: bool,
) -> tuple[int, int, int, float, tuple[Any, ...]]:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, N], got shape {tuple(x.shape)}")
    m = int(x.shape[0])
    n = int(x.shape[1])
    if m < 0 or m > _INT32_MAX:
        raise ValueError(f"M must be in [0, {_INT32_MAX}], got {m}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"x must have dtype in {SUPPORTED_DTYPES}, got {x.dtype}")
    device = x.device
    if require_cuda and device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")

    eps_f = _require_valid_eps(eps)
    pdl_flag = _resolve_use_pdl(use_pdl, device)
    _require_strict_bool(fast_math, name="fast_math")

    if residual is None and residual_out is not None:
        raise ValueError("residual_out cannot be specified when residual is None")

    s_shape = scale_storage_shape(m, n, scale_layout=scale_layout)
    spec_key = validate_layer_norm_nvfp4_geometry(
        hidden_size=n,
        in_dtype=x.dtype,
        has_residual=residual is not None,
        has_residual_out=residual_out is not None,
        weight_dtype=None if weight is None else weight.dtype,
        bias_dtype=None if bias is None else bias.dtype,
        shift_dtype=None if shift is None else shift.dtype,
        scale_dtype=None if scale is None else scale.dtype,
        scale_layout=scale_layout,
        use_pdl=pdl_flag,
        fast_math=fast_math,
    )

    _validate_contiguous_tensor(
        x, name="x", device=device, dtypes=SUPPORTED_DTYPES, expected_shape=(m, n)
    )
    _validate_contiguous_tensor(
        global_scale,
        name="global_scale",
        device=device,
        dtypes=(torch.float32,),
        allowed_shapes=((1,), ()),
    )
    _validate_contiguous_tensor(
        out_fp4,
        name="out_fp4",
        device=device,
        dtypes=SUPPORTED_FP4_DTYPES,
        expected_shape=(m, n // 2),
    )
    allowed_scale_shapes: tuple[tuple[int, ...], ...] = (
        (s_shape, (s_shape[0] * s_shape[1],))
        if scale_layout == "swizzled"
        else (s_shape,)
    )
    _validate_contiguous_tensor(
        out_scales,
        name="out_scales",
        device=device,
        dtypes=SUPPORTED_SCALE_DTYPES,
        allowed_shapes=allowed_scale_shapes,
    )
    if residual is not None:
        _validate_contiguous_tensor(
            residual,
            name="residual",
            device=device,
            dtypes=(x.dtype,),
            expected_shape=(m, n),
        )
    if residual_out is not None:
        _validate_contiguous_tensor(
            residual_out,
            name="residual_out",
            device=device,
            dtypes=(x.dtype,),
            expected_shape=(m, n),
        )

    param_dtypes = (
        (x.dtype, torch.float32) if x.dtype != torch.float32 else (torch.float32,)
    )
    if weight is not None:
        _validate_contiguous_tensor(
            weight,
            name="weight",
            device=device,
            dtypes=param_dtypes,
            expected_shape=(n,),
        )
    if bias is not None:
        _validate_contiguous_tensor(
            bias,
            name="bias",
            device=device,
            dtypes=param_dtypes,
            expected_shape=(n,),
        )

    batch_size: int | None = None
    for mod_name, mod_t in (("shift", shift), ("scale", scale)):
        if mod_t is None:
            continue
        if not isinstance(mod_t, torch.Tensor):
            raise TypeError(
                f"{mod_name} must be a torch.Tensor, got {type(mod_t).__name__}"
            )
        if mod_t.ndim != 2 or int(mod_t.shape[1]) != n:
            raise ValueError(
                f"{mod_name} must be 2D [B, {n}], got shape {tuple(mod_t.shape)}"
            )
        b_dim = int(mod_t.shape[0])
        if m > 0:
            if b_dim <= 0 or m % b_dim != 0:
                raise ValueError(
                    f"{mod_name} batch dim B={b_dim} must divide M={m} evenly"
                )
        elif b_dim < 0:
            raise ValueError(f"{mod_name} batch dim must be non-negative, got {b_dim}")
        if batch_size is not None and b_dim != batch_size:
            raise ValueError(
                f"shift and scale must share the same batch size B, "
                f"got {batch_size} and {b_dim}"
            )
        batch_size = b_dim
        _validate_contiguous_tensor(
            mod_t,
            name=mod_name,
            device=device,
            dtypes=param_dtypes,
            expected_shape=(b_dim, n),
        )

    _check_aliasing(
        x=x,
        residual=residual,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        global_scale=global_scale,
        out_fp4=out_fp4,
        out_scales=out_scales,
    )

    seq_len = (m // batch_size) if (batch_size is not None and m > 0) else 1
    return m, n, seq_len, eps_f, spec_key


def fused_layer_norm_quant_nvfp4(
    *,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    out_fp4: torch.Tensor,
    out_scales: torch.Tensor,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
    use_pdl: bool | None = None,
    fast_math: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused LayerNorm (+ residual + affine/AdaLN) -> NVFP4 quantization.

    Preconditions:
      - Capture-safe for CUDA Graphs once pre-compiled via
        ``compile_fused_layer_norm_quant_nvfp4(...)`` (zero allocations, zero
        host syncs, capture-time cache misses fail closed).
      - ``x`` is contiguous 2D ``[M, N]`` with ``N % 16 == 0``.
      - ``out_fp4`` and ``out_scales`` must be pairwise disjoint and disjoint
        from all inputs/parameters; ``residual_out`` may alias ``x`` or
        ``residual`` only when exact same-buffer in-place.
    """
    m, n, seq_len, eps_f, base_spec_key = _validate_runtime_inputs(
        x=x,
        global_scale=global_scale,
        out_fp4=out_fp4,
        out_scales=out_scales,
        residual=residual,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
        require_cuda=True,
    )
    if m == 0:
        return out_fp4, out_scales

    vec_io = _can_use_vec_io(
        x, residual, residual_out, weight, bias, shift, scale, out_fp4
    )
    spec_key = base_spec_key if vec_io else (*base_spec_key[:-1], False)
    in_tag = spec_key[1]
    w_tag = spec_key[4]
    b_tag = spec_key[5]
    sh_tag = spec_key[6]
    sc_tag = spec_key[7]

    is_deferred = planning() or compile_only_launches_enabled()
    x_dev = x.device
    if x_dev.type == "cuda" and x_dev.index is not None:
        dev, dev_idx = x_dev, int(x_dev.index)
    else:
        dev, dev_idx = _resolve_cuda_device_for_compile(x_dev, is_deferred=is_deferred)

    carrier = _compile_or_get_cached(spec_key, dev, dev_idx, is_deferred=is_deferred)

    if is_deferred or isinstance(carrier, DeferredCuTeKernel):
        _record_and_retain(carrier)
        return out_fp4, out_scales

    assert isinstance(carrier, _CompiledLayerNormNvfp4)
    in_ct = _TAG_TO_CUTE_DTYPE[in_tag]
    in_align = 16 if vec_io else _TAG_TO_ELEM_BYTES[in_tag]
    x_addr = int(x.data_ptr())
    gs_addr = int(global_scale.data_ptr())

    def _ptr_for_opt(tensor: torch.Tensor | None, tag: str):
        if tensor is None:
            return make_ptr(Float32, gs_addr, cute.AddressSpace.gmem, assumed_align=4)
        ct = _TAG_TO_CUTE_DTYPE[tag]
        align = 16 if vec_io else _TAG_TO_ELEM_BYTES[tag]
        return make_ptr(
            ct, int(tensor.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
        )

    x_p = make_ptr(in_ct, x_addr, cute.AddressSpace.gmem, assumed_align=in_align)
    res_p = make_ptr(
        in_ct,
        int(residual.data_ptr()) if residual is not None else x_addr,
        cute.AddressSpace.gmem,
        assumed_align=in_align,
    )
    res_out_p = make_ptr(
        in_ct,
        int(residual_out.data_ptr()) if residual_out is not None else x_addr,
        cute.AddressSpace.gmem,
        assumed_align=in_align,
    )
    w_p = _ptr_for_opt(weight, w_tag)
    b_p = _ptr_for_opt(bias, b_tag)
    sh_p = _ptr_for_opt(shift, sh_tag)
    sc_p = _ptr_for_opt(scale, sc_tag)
    gs_p = make_ptr(Float32, gs_addr, cute.AddressSpace.gmem, assumed_align=4)
    fp4_align = 8 if vec_io else 1
    out_fp4_p = make_ptr(
        Uint8, int(out_fp4.data_ptr()), cute.AddressSpace.gmem, assumed_align=fp4_align
    )
    out_sf_p = make_ptr(
        Uint8, int(out_scales.data_ptr()), cute.AddressSpace.gmem, assumed_align=1
    )

    device = x.device
    with torch.cuda.device(device):
        cu_stream = current_cuda_stream()
        run_compiled(
            carrier.raw,
            (
                x_p,
                res_p,
                res_out_p,
                w_p,
                b_p,
                sh_p,
                sc_p,
                gs_p,
                out_fp4_p,
                out_sf_p,
                Int32(m),
                Int32(seq_len),
                Float32(eps_f),
                cu_stream,
            ),
        )
    return out_fp4, out_scales


__all__ = [
    "FUSED_LAYERNORM_NVFP4_COMPILE_ID",
    "FUSED_LAYERNORM_NVFP4_COMPILE_VERSION",
    "FusedLayerNormQuantNvfp4Kernel",
    "MMA_TILE_K_SF",
    "MMA_TILE_M",
    "SF_BLOCK_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_FP4_DTYPES",
    "SUPPORTED_SCALE_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "allocate_outputs",
    "cache_size",
    "clear_caches",
    "compile_fused_layer_norm_quant_nvfp4",
    "fused_layer_norm_quant_nvfp4",
    "is_supported",
    "make_compile_args",
    "scale_storage_shape",
    "validate_layer_norm_nvfp4_geometry",
]
