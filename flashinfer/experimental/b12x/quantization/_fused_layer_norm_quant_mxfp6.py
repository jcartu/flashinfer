# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused LayerNorm + MXFP6 quantization kernel.

Fuses DiT / Transformer ``LayerNorm`` (with optional residual addition and
writeback, optional affine ``weight`` / ``bias``, and optional AdaLN
``shift`` / ``scale`` modulation ``y * (1 + scale) + shift`` with per-row or
sequence broadcast) directly into block-32 MXFP6 quantization (packed 4x6-bit
``fp6_e3m2`` values in ``[M, 3*N//4]`` ``uint8`` and ``ue8m0`` block scales in
``"linear"`` or ``"swizzled"`` 128x4 MMA layout).

Row statistics use explicit per-thread anchor-shifted accumulation followed by
warp- and block-level Chan parallel Welford merges so constant rows and large
DC offsets suffer zero catastrophic cancellation.
"""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import re
import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    program_keys,
    record_program,
)
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.fp6 import (
    FLOAT6_E3M2_MAX,
    SF_VEC_SIZE_FP6,
    cvt_f32_to_e3m2x2,
    fp6_block_ue8m0_exact,
)
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u16,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import (
    register_program_cache,
    retain_program_carriers,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

FUSED_LAYER_NORM_QUANT_MXFP6_COMPILE_ID = "quantization.fused_layer_norm_quant_mxfp6"
FUSED_LAYER_NORM_QUANT_MXFP6_COMPILE_VERSION = 1

MXFP6_BLOCK_SIZE = SF_VEC_SIZE_FP6  # 32
MXFP6_ROW_TILE = 128
MXFP6_K_TILE = 4
MAX_HIDDEN_SIZE = 65536
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled")

_CUDA_ORDINAL_RE = re.compile(r"\Acuda:(0|[1-9][0-9]{0,2})\Z")
_MAX_DEVICE_ORDINAL = 127  # PyTorch DeviceIndex is signed eight-bit.
_MAX_I32 = (1 << 31) - 1
_MAX_F32 = 3.4028234663852886e38
_MAX_SINGLE_PASS_STEPS = 4

_PROGRAM_CACHE: dict[tuple[object, ...], object] = {}
_PROGRAM_CACHE_LOCK = threading.RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


@dsl_user_op
def _sqrt_rn_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even FP32 square root (sqrt.rn.f32)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _ue8m0_inv_scale_exact(scale_byte: Uint32) -> Float32:
    """Exact FP32 reciprocal 2^(127 - scale_byte) with byte 0 -> 0.0 and byte 254 -> 2^-127."""
    inv_scale = Float32(0.0)
    if scale_byte != Uint32(0):
        if scale_byte == Uint32(254):
            inv_scale = u32_as_f32(Uint32(0x00400000))
        else:
            inv_scale = u32_as_f32((Uint32(254) - scale_byte) << Uint32(23))
    return inv_scale


@cute.jit
def _chan_merge_pair(
    count_a: Float32,
    anchor_a: Float32,
    dmean_a: Float32,
    m2_a: Float32,
    count_b: Float32,
    anchor_b: Float32,
    dmean_b: Float32,
    m2_b: Float32,
    fast_math: cutlass.Constexpr[bool],
):
    """Stable anchor-preserved Chan parallel Welford merge handling empty lanes."""
    total = count_a + count_b
    out_anchor = anchor_a
    out_dmean = dmean_a
    out_m2 = m2_a
    if count_b > Float32(0.0):
        if count_a == Float32(0.0):
            out_anchor = anchor_b
            out_dmean = dmean_b
            out_m2 = m2_b
        else:
            delta = (anchor_b - anchor_a) + (dmean_b - dmean_a)
            if const_expr(fast_math):
                ratio_b = count_b * cute.arch.rcp_approx(total)
            else:
                ratio_b = div_rn_f32(count_b, total)
            delta_scaled = delta * ratio_b
            out_dmean = dmean_a + delta_scaled
            out_m2 = m2_a + m2_b + delta * delta_scaled * count_a
    return total, out_anchor, out_dmean, out_m2


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_dtype(dtype: Any, name: str = "dtype") -> torch.dtype:
    if dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"{name} must be torch.bfloat16 or torch.float16, got {dtype!r}"
        )
    return dtype


def _dtype_tag(dtype: torch.dtype) -> str:
    if dtype is torch.bfloat16:
        return "bf16"
    if dtype is torch.float16:
        return "fp16"
    raise TypeError(f"unsupported dtype {dtype!r}")


def _cutlass_dtype(dtype: torch.dtype):
    if dtype is torch.bfloat16:
        return BFloat16
    if dtype is torch.float16:
        return Float16
    raise TypeError(f"unsupported dtype {dtype!r}")


def _validate_hidden_size(hidden_size: Any) -> int:
    n = _require_strict_int(hidden_size, "hidden_size", min_value=MXFP6_BLOCK_SIZE)
    if n % MXFP6_BLOCK_SIZE != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of {MXFP6_BLOCK_SIZE}, got {n}"
        )
    if n > MAX_HIDDEN_SIZE:
        raise ValueError(
            f"hidden_size {n} exceeds maximum supported width {MAX_HIDDEN_SIZE}"
        )
    return n


def _validate_scale_layout(scale_layout: Any) -> str:
    if not isinstance(scale_layout, str) or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    return scale_layout


def _validate_eps(eps: Any) -> float:
    if type(eps) is bool or not isinstance(eps, (int, float)):
        raise TypeError(f"eps must be a finite float > 0, got {eps!r}")
    eps_f = float(eps)
    if not (eps_f > 0.0 and eps_f <= _MAX_F32):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    return eps_f


def mxfp6_packed_cols(hidden_size: int) -> int:
    """Return packed uint8 column count ``3 * N // 4`` for MXFP6 E3M2."""
    n = _validate_hidden_size(hidden_size)
    return (n // 4) * 3


def mxfp6_scale_shape(
    num_rows: int,
    hidden_size: int,
    *,
    scale_layout: str = "linear",
) -> tuple[int, int]:
    """Return the 2D scale-factor tensor shape for ``(num_rows, hidden_size)``."""
    m = _require_strict_int(num_rows, "num_rows", min_value=0)
    n = _validate_hidden_size(hidden_size)
    layout = _validate_scale_layout(scale_layout)
    groups = n // MXFP6_BLOCK_SIZE
    if layout == "linear":
        return (m, groups)
    if m == 0:
        return (0, ((groups + MXFP6_K_TILE - 1) // MXFP6_K_TILE) * MXFP6_K_TILE)
    m_pad = ((m + MXFP6_ROW_TILE - 1) // MXFP6_ROW_TILE) * MXFP6_ROW_TILE
    k_pad = ((groups + MXFP6_K_TILE - 1) // MXFP6_K_TILE) * MXFP6_K_TILE
    if m_pad > _MAX_I32 or k_pad > _MAX_I32:
        raise ValueError(
            f"swizzled scale shape ({m_pad}, {k_pad}) exceeds Int32 domain"
        )
    return (m_pad, k_pad)


def mxfp6_scale_nbytes(
    num_rows: int,
    hidden_size: int,
    *,
    scale_layout: str = "linear",
) -> int:
    """Return total scale-factor byte count for ``(num_rows, hidden_size)``."""
    rows, cols = mxfp6_scale_shape(num_rows, hidden_size, scale_layout=scale_layout)
    return rows * cols


def _normalize_cuda_device(
    device: torch.device | str | int | None,
) -> tuple[torch.device, int] | None:
    """Parse ``device`` safely without raising on malformed/out-of-range inputs."""
    if isinstance(device, bool):
        return None
    if device is None:
        if not torch.cuda.is_available():
            return None
        idx = int(torch.cuda.current_device())
        return torch.device("cuda", idx), idx
    if isinstance(device, int):
        if device < 0 or device > _MAX_DEVICE_ORDINAL:
            return None
        return torch.device("cuda", device), device
    if isinstance(device, str):
        if device == "cuda":
            if not torch.cuda.is_available():
                return None
            idx = int(torch.cuda.current_device())
            return torch.device("cuda", idx), idx
        m = _CUDA_ORDINAL_RE.match(device)
        if m is None:
            return None
        idx = int(m.group(1))
        if idx > _MAX_DEVICE_ORDINAL:
            return None
        return torch.device("cuda", idx), idx
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        if device.index is None:
            if not torch.cuda.is_available():
                return None
            idx = int(torch.cuda.current_device())
            return torch.device("cuda", idx), idx
        idx = int(device.index)
        if idx < 0 or idx > _MAX_DEVICE_ORDINAL:
            return None
        return torch.device("cuda", idx), idx
    return None


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` is a supported SM120/SM121 CUDA device."""
    parsed = _normalize_cuda_device(device)
    if parsed is None:
        return False
    dev, idx = parsed
    if not torch.cuda.is_available():
        return False
    if idx >= torch.cuda.device_count():
        return False
    return bool(default_is_supported(dev))


def _resolve_compile_device(
    device: torch.device | str | int | None,
) -> tuple[torch.device, int]:
    parsed = _normalize_cuda_device(device)
    if parsed is None:
        raise ValueError(f"Unsupported or invalid CUDA device: {device!r}")
    return parsed


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(
                device,
                env_var="B12X_FUSED_LAYER_NORM_QUANT_MXFP6_PDL",
                default=False,
            )
        )
    return _require_strict_bool(use_pdl, "use_pdl")


def _select_threads(hidden_size: int) -> int:
    """Choose CTA thread count (multiple of 32, 32..512) for 8-element vectorization."""
    threads_needed = hidden_size // 8
    for candidate in (32, 64, 128, 256, 512):
        if threads_needed <= candidate:
            return candidate
    return 512


class FusedLayerNormQuantMxfp6Kernel:
    """Single-launch SM120 CuTe-DSL fused LayerNorm -> MXFP6 E3M2 kernel."""

    def __init__(
        self,
        *,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        has_residual: bool = False,
        write_residual_out: bool = False,
        has_weight: bool = False,
        has_bias: bool = False,
        has_shift: bool = False,
        has_scale: bool = False,
        weight_is_fp32: bool = False,
        bias_is_fp32: bool = False,
        shift_is_fp32: bool = False,
        scale_is_fp32: bool = False,
        scale_layout: str = "linear",
        use_pdl: bool = False,
        fast_math: bool = False,
    ) -> None:
        self.hidden_size = _validate_hidden_size(hidden_size)
        self.dtype = _require_dtype(dtype, "dtype")
        self.is_bf16 = self.dtype is torch.bfloat16
        self.has_residual = _require_strict_bool(has_residual, "has_residual")
        self.write_residual_out = _require_strict_bool(
            write_residual_out, "write_residual_out"
        )
        if self.write_residual_out and not self.has_residual:
            raise ValueError("write_residual_out=True requires has_residual=True")
        self.has_weight = _require_strict_bool(has_weight, "has_weight")
        self.has_bias = _require_strict_bool(has_bias, "has_bias")
        self.has_shift = _require_strict_bool(has_shift, "has_shift")
        self.has_scale = _require_strict_bool(has_scale, "has_scale")
        self.weight_is_fp32 = (
            _require_strict_bool(weight_is_fp32, "weight_is_fp32") and self.has_weight
        )
        self.bias_is_fp32 = (
            _require_strict_bool(bias_is_fp32, "bias_is_fp32") and self.has_bias
        )
        self.shift_is_fp32 = (
            _require_strict_bool(shift_is_fp32, "shift_is_fp32") and self.has_shift
        )
        self.scale_is_fp32 = (
            _require_strict_bool(scale_is_fp32, "scale_is_fp32") and self.has_scale
        )
        self.scale_layout = _validate_scale_layout(scale_layout)
        self.is_swizzled = self.scale_layout == "swizzled"
        self.use_pdl = _require_strict_bool(use_pdl, "use_pdl")
        self.fast_math = _require_strict_bool(fast_math, "fast_math")

        self.groups_k = self.hidden_size // MXFP6_BLOCK_SIZE
        self.packed_cols = (self.hidden_size // 4) * 3
        self.k_tiles = (self.groups_k + MXFP6_K_TILE - 1) // MXFP6_K_TILE
        self.threads = _select_threads(self.hidden_size)
        self.warps = self.threads // 32
        self.elems_per_step = self.threads * 8
        self.num_steps = (
            self.hidden_size + self.elems_per_step - 1
        ) // self.elems_per_step
        self.single_pass = self.num_steps <= _MAX_SINGLE_PASS_STEPS

    @cute.jit
    def _decode_u32_pair(self, packed: Uint32):
        if const_expr(self.is_bf16):
            lo = u32_as_f32((packed & Uint32(0xFFFF)) << Uint32(16))
            hi = u32_as_f32(packed & Uint32(0xFFFF0000))
            return lo, hi
        return f16x2_to_f32x2(packed)

    @cute.jit
    def _load_8_x(self, base: Int64, elem_off: Int64):
        byte_addr = base + elem_off * Int64(2)
        p0 = Uint32(0)
        p1 = Uint32(0)
        p2 = Uint32(0)
        p3 = Uint32(0)
        if (byte_addr & Int64(15)) == Int64(0):
            p0, p1, p2, p3 = ld_global_v4_u32(byte_addr)
        else:
            u0 = Uint32(ld_global_u16(byte_addr + Int64(0)))
            u1 = Uint32(ld_global_u16(byte_addr + Int64(2)))
            u2 = Uint32(ld_global_u16(byte_addr + Int64(4)))
            u3 = Uint32(ld_global_u16(byte_addr + Int64(6)))
            u4 = Uint32(ld_global_u16(byte_addr + Int64(8)))
            u5 = Uint32(ld_global_u16(byte_addr + Int64(10)))
            u6 = Uint32(ld_global_u16(byte_addr + Int64(12)))
            u7 = Uint32(ld_global_u16(byte_addr + Int64(14)))
            p0 = u0 | (u1 << Uint32(16))
            p1 = u2 | (u3 << Uint32(16))
            p2 = u4 | (u5 << Uint32(16))
            p3 = u6 | (u7 << Uint32(16))
        v0, v1 = self._decode_u32_pair(p0)
        v2, v3 = self._decode_u32_pair(p1)
        v4, v5 = self._decode_u32_pair(p2)
        v6, v7 = self._decode_u32_pair(p3)
        return v0, v1, v2, v3, v4, v5, v6, v7

    @cute.jit
    def _load_8_param(
        self,
        base: Int64,
        elem_off: Int64,
        is_fp32: cutlass.Constexpr[bool],
    ):
        if const_expr(is_fp32):
            byte_addr = base + elem_off * Int64(4)
            v0 = Float32(0.0)
            v1 = Float32(0.0)
            v2 = Float32(0.0)
            v3 = Float32(0.0)
            v4 = Float32(0.0)
            v5 = Float32(0.0)
            v6 = Float32(0.0)
            v7 = Float32(0.0)
            if (byte_addr & Int64(15)) == Int64(0):
                v0, v1, v2, v3 = ld_global_v4_f32(byte_addr)
                v4, v5, v6, v7 = ld_global_v4_f32(byte_addr + Int64(16))
            else:
                v0 = ld_global_f32(byte_addr + Int64(0))
                v1 = ld_global_f32(byte_addr + Int64(4))
                v2 = ld_global_f32(byte_addr + Int64(8))
                v3 = ld_global_f32(byte_addr + Int64(12))
                v4 = ld_global_f32(byte_addr + Int64(16))
                v5 = ld_global_f32(byte_addr + Int64(20))
                v6 = ld_global_f32(byte_addr + Int64(24))
                v7 = ld_global_f32(byte_addr + Int64(28))
            return v0, v1, v2, v3, v4, v5, v6, v7
        return self._load_8_x(base, elem_off)

    @cute.jit
    def _store_8_x(
        self,
        base: Int64,
        elem_off: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        v4: Float32,
        v5: Float32,
        v6: Float32,
        v7: Float32,
    ) -> None:
        byte_addr = base + elem_off * Int64(2)
        if const_expr(self.is_bf16):
            p0 = pack_f32x2_to_bf16x2(v0, v1)
            p1 = pack_f32x2_to_bf16x2(v2, v3)
            p2 = pack_f32x2_to_bf16x2(v4, v5)
            p3 = pack_f32x2_to_bf16x2(v6, v7)
        else:
            p0 = pack_f32x2_to_f16x2(v0, v1)
            p1 = pack_f32x2_to_f16x2(v2, v3)
            p2 = pack_f32x2_to_f16x2(v4, v5)
            p3 = pack_f32x2_to_f16x2(v6, v7)
        if (byte_addr & Int64(15)) == Int64(0):
            st_global_v4_u32(byte_addr, p0, p1, p2, p3)
        else:
            st_global_u16(byte_addr + Int64(0), p0 & Uint32(0xFFFF))
            st_global_u16(byte_addr + Int64(2), p0 >> Uint32(16))
            st_global_u16(byte_addr + Int64(4), p1 & Uint32(0xFFFF))
            st_global_u16(byte_addr + Int64(6), p1 >> Uint32(16))
            st_global_u16(byte_addr + Int64(8), p2 & Uint32(0xFFFF))
            st_global_u16(byte_addr + Int64(10), p2 >> Uint32(16))
            st_global_u16(byte_addr + Int64(12), p3 & Uint32(0xFFFF))
            st_global_u16(byte_addr + Int64(14), p3 >> Uint32(16))

    @cute.jit
    def _store_u32_or_bytes(self, addr: Int64, packed: Uint32) -> None:
        if (addr & Int64(3)) == Int64(0):
            st_global_u32(addr, packed)
        else:
            st_global_u8(addr + Int64(0), Uint8(packed & Uint32(0xFF)))
            st_global_u8(addr + Int64(1), Uint8((packed >> Uint32(8)) & Uint32(0xFF)))
            st_global_u8(addr + Int64(2), Uint8((packed >> Uint32(16)) & Uint32(0xFF)))
            st_global_u8(addr + Int64(3), Uint8((packed >> Uint32(24)) & Uint32(0xFF)))

    @cute.jit
    def _store_scale_u32(
        self,
        sf_base: Int64,
        row_i32: Int32,
        group0: Int32,
        packed_sf: Uint32,
    ) -> None:
        if const_expr(self.is_swizzled):
            row32 = row_i32 & Int32(31)
            row4 = (row_i32 >> Int32(5)) & Int32(3)
            tile_m = row_i32 >> Int32(7)
            tile_k = group0 >> Int32(2)
            sf_off = (
                Int64(tile_m) * Int64(self.k_tiles * 512)
                + Int64(tile_k) * Int64(512)
                + Int64(row32 * 16 + row4 * 4)
            )
            self._store_u32_or_bytes(sf_base + sf_off, packed_sf)
        else:
            sf_off = Int64(row_i32) * Int64(self.groups_k) + Int64(group0)
            self._store_u32_or_bytes(sf_base + sf_off, packed_sf)

    @cute.jit
    def _pass2_quant_store_step(
        self,
        col: Int32,
        row_i32: Int32,
        row_elem_base: Int64,
        row_q_byte_base: Int64,
        cond_elem_base: Int64,
        lane: Int32,
        lane_in_group: Int32,
        row_anchor: Float32,
        row_dmean: Float32,
        row_rstd: Float32,
        h0: Float32,
        h1: Float32,
        h2: Float32,
        h3: Float32,
        h4: Float32,
        h5: Float32,
        h6: Float32,
        h7: Float32,
        res_out_base: Int64,
        w_base: Int64,
        b_base: Int64,
        scale_base: Int64,
        shift_base: Int64,
        q_base: Int64,
        sf_base: Int64,
    ):
        in_bounds = col < Int32(self.hidden_size)
        y0 = Float32(0.0)
        y1 = Float32(0.0)
        y2 = Float32(0.0)
        y3 = Float32(0.0)
        y4 = Float32(0.0)
        y5 = Float32(0.0)
        y6 = Float32(0.0)
        y7 = Float32(0.0)

        if in_bounds:
            elem_off = row_elem_base + Int64(col)
            if const_expr(self.write_residual_out):
                self._store_8_x(res_out_base, elem_off, h0, h1, h2, h3, h4, h5, h6, h7)

            # Center via (h - anchor) - dmean to preserve large-DC precision.
            y0 = ((h0 - row_anchor) - row_dmean) * row_rstd
            y1 = ((h1 - row_anchor) - row_dmean) * row_rstd
            y2 = ((h2 - row_anchor) - row_dmean) * row_rstd
            y3 = ((h3 - row_anchor) - row_dmean) * row_rstd
            y4 = ((h4 - row_anchor) - row_dmean) * row_rstd
            y5 = ((h5 - row_anchor) - row_dmean) * row_rstd
            y6 = ((h6 - row_anchor) - row_dmean) * row_rstd
            y7 = ((h7 - row_anchor) - row_dmean) * row_rstd

            if const_expr(self.has_weight):
                w0, w1, w2, w3, w4, w5, w6, w7 = self._load_8_param(
                    w_base, Int64(col), self.weight_is_fp32
                )
                y0 = y0 * w0
                y1 = y1 * w1
                y2 = y2 * w2
                y3 = y3 * w3
                y4 = y4 * w4
                y5 = y5 * w5
                y6 = y6 * w6
                y7 = y7 * w7

            if const_expr(self.has_bias):
                b0, b1, b2, b3, b4, b5, b6, b7 = self._load_8_param(
                    b_base, Int64(col), self.bias_is_fp32
                )
                y0 = y0 + b0
                y1 = y1 + b1
                y2 = y2 + b2
                y3 = y3 + b3
                y4 = y4 + b4
                y5 = y5 + b5
                y6 = y6 + b6
                y7 = y7 + b7

            cond_off = cond_elem_base + Int64(col)
            if const_expr(self.has_scale):
                sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7 = self._load_8_param(
                    scale_base, cond_off, self.scale_is_fp32
                )
                y0 = y0 * (Float32(1.0) + sc0)
                y1 = y1 * (Float32(1.0) + sc1)
                y2 = y2 * (Float32(1.0) + sc2)
                y3 = y3 * (Float32(1.0) + sc3)
                y4 = y4 * (Float32(1.0) + sc4)
                y5 = y5 * (Float32(1.0) + sc5)
                y6 = y6 * (Float32(1.0) + sc6)
                y7 = y7 * (Float32(1.0) + sc7)

            if const_expr(self.has_shift):
                sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7 = self._load_8_param(
                    shift_base, cond_off, self.shift_is_fp32
                )
                y0 = y0 + sh0
                y1 = y1 + sh1
                y2 = y2 + sh2
                y3 = y3 + sh3
                y4 = y4 + sh4
                y5 = y5 + sh5
                y6 = y6 + sh6
                y7 = y7 + sh7

        # Block-32 amax across 4 consecutive lanes (all 32 lanes participate).
        amax = fmax_f32(
            fmax_f32(
                fmax_f32(fabs_f32(y0), fabs_f32(y1)),
                fmax_f32(fabs_f32(y2), fabs_f32(y3)),
            ),
            fmax_f32(
                fmax_f32(fabs_f32(y4), fabs_f32(y5)),
                fmax_f32(fabs_f32(y6), fabs_f32(y7)),
            ),
        )
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))

        scale_byte = fp6_block_ue8m0_exact(amax, Float32(1.0), Float32(FLOAT6_E3M2_MAX))
        if scale_byte > Uint32(254):
            scale_byte = Uint32(254)
        inv_scale = _ue8m0_inv_scale_exact(scale_byte)

        # Native SM120 FP32 -> E3M2x2 conversion (8 values -> 2x 24-bit lanes).
        p01 = cvt_f32_to_e3m2x2(y1 * inv_scale, y0 * inv_scale)
        p23 = cvt_f32_to_e3m2x2(y3 * inv_scale, y2 * inv_scale)
        p45 = cvt_f32_to_e3m2x2(y5 * inv_scale, y4 * inv_scale)
        p67 = cvt_f32_to_e3m2x2(y7 * inv_scale, y6 * inv_scale)

        c0 = p01 & Uint32(0x3F)
        c1 = (p01 >> Uint32(8)) & Uint32(0x3F)
        c2 = p23 & Uint32(0x3F)
        c3 = (p23 >> Uint32(8)) & Uint32(0x3F)
        lo24 = c0 | (c1 << Uint32(6)) | (c2 << Uint32(12)) | (c3 << Uint32(18))

        c4 = p45 & Uint32(0x3F)
        c5 = (p45 >> Uint32(8)) & Uint32(0x3F)
        c6 = p67 & Uint32(0x3F)
        c7 = (p67 >> Uint32(8)) & Uint32(0x3F)
        hi24 = c4 | (c5 << Uint32(6)) | (c6 << Uint32(12)) | (c7 << Uint32(18))

        # Warp-pack 4 lanes x 6B -> 6 x uint32 (24B) with 1 butterfly shuffle.
        peer_lo24 = cute.arch.shuffle_sync_bfly(lo24, offset=1)

        group = col >> Int32(5)
        group_q_addr = q_base + row_q_byte_base + Int64(group) * Int64(24)

        if in_bounds:
            if lane_in_group == Int32(0):
                w0 = lo24 | ((hi24 & Uint32(0xFF)) << Uint32(24))
                w1 = (hi24 >> Uint32(8)) | ((peer_lo24 & Uint32(0xFFFF)) << Uint32(16))
                self._store_u32_or_bytes(group_q_addr + Int64(0), w0)
                self._store_u32_or_bytes(group_q_addr + Int64(4), w1)
            elif lane_in_group == Int32(1):
                w2 = (lo24 >> Uint32(16)) | (hi24 << Uint32(8))
                self._store_u32_or_bytes(group_q_addr + Int64(8), w2)
            elif lane_in_group == Int32(2):
                w3 = lo24 | ((hi24 & Uint32(0xFF)) << Uint32(24))
                w4 = (hi24 >> Uint32(8)) | ((peer_lo24 & Uint32(0xFFFF)) << Uint32(16))
                self._store_u32_or_bytes(group_q_addr + Int64(12), w3)
                self._store_u32_or_bytes(group_q_addr + Int64(16), w4)
            else:
                w5 = (lo24 >> Uint32(16)) | (hi24 << Uint32(8))
                self._store_u32_or_bytes(group_q_addr + Int64(20), w5)

        # Pack 4 consecutive group scales across 16 lanes (all 32 lanes participate).
        sf_eff = scale_byte if in_bounds else Uint32(0)
        sf_p4 = cute.arch.shuffle_sync_bfly(sf_eff, offset=4)
        sf_p8 = cute.arch.shuffle_sync_bfly(sf_eff, offset=8)
        sf_p12 = cute.arch.shuffle_sync_bfly(sf_p4, offset=8)

        if (lane & Int32(15)) == Int32(0):
            group0 = group
            if group0 < Int32(self.groups_k):
                if const_expr(self.is_swizzled):
                    packed_sf = (
                        (sf_eff & Uint32(0xFF))
                        | ((sf_p4 & Uint32(0xFF)) << Uint32(8))
                        | ((sf_p8 & Uint32(0xFF)) << Uint32(16))
                        | ((sf_p12 & Uint32(0xFF)) << Uint32(24))
                    )
                    self._store_scale_u32(sf_base, row_i32, group0, packed_sf)
                else:
                    if group0 + Int32(4) <= Int32(self.groups_k):
                        packed_sf = (
                            (sf_eff & Uint32(0xFF))
                            | ((sf_p4 & Uint32(0xFF)) << Uint32(8))
                            | ((sf_p8 & Uint32(0xFF)) << Uint32(16))
                            | ((sf_p12 & Uint32(0xFF)) << Uint32(24))
                        )
                        self._store_scale_u32(sf_base, row_i32, group0, packed_sf)
                    else:
                        row_sf_base = (
                            sf_base
                            + Int64(row_i32) * Int64(self.groups_k)
                            + Int64(group0)
                        )
                        st_global_u8(
                            row_sf_base + Int64(0), Uint8(sf_eff & Uint32(0xFF))
                        )
                        if group0 + Int32(1) < Int32(self.groups_k):
                            st_global_u8(
                                row_sf_base + Int64(1), Uint8(sf_p4 & Uint32(0xFF))
                            )
                        if group0 + Int32(2) < Int32(self.groups_k):
                            st_global_u8(
                                row_sf_base + Int64(2), Uint8(sf_p8 & Uint32(0xFF))
                            )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        residual_out_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        shift_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        out_q_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        eps: Float32,
        num_rows: Int32,
        seq_len: Int32,
    ) -> None:
        row_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        row_i32 = Int32(row_u)
        row = Int64(row_i32)
        tid = Int32(tid_u)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        lane_in_group = lane & Int32(3)

        smem = cutlass.memory.SmemAllocator()
        s_count = smem.allocate_tensor(
            Float32, cute.make_layout((self.warps,), stride=(1,)), 16
        )
        s_anchor = smem.allocate_tensor(
            Float32, cute.make_layout((self.warps,), stride=(1,)), 16
        )
        s_dmean = smem.allocate_tensor(
            Float32, cute.make_layout((self.warps,), stride=(1,)), 16
        )
        s_m2 = smem.allocate_tensor(
            Float32, cute.make_layout((self.warps,), stride=(1,)), 16
        )
        s_row_stats = smem.allocate_tensor(
            Float32, cute.make_layout((3,), stride=(1,)), 16
        )

        # Wait for upstream producer under PDL before any global reads or writes.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        x_base = Int64(x_ptr.toint())
        res_base = Int64(residual_ptr.toint())
        res_out_base = Int64(residual_out_ptr.toint())
        w_base = Int64(weight_ptr.toint())
        b_base = Int64(bias_ptr.toint())
        shift_base = Int64(shift_ptr.toint())
        scale_base = Int64(scale_ptr.toint())
        q_base = Int64(out_q_ptr.toint())
        sf_base = Int64(out_sf_ptr.toint())

        row_elem_base = row * Int64(self.hidden_size)
        row_q_byte_base = row * Int64(self.packed_cols)
        cond_elem_base = Int64(row_i32 // seq_len) * Int64(self.hidden_size)

        h_cache = cute.make_rmem_tensor(
            (self.num_steps * 8 if self.single_pass else 1,), Float32
        )

        # ------------------------------------------------------------------
        # Pass 1: Anchor-shifted per-thread sums + Chan parallel Welford
        # ------------------------------------------------------------------
        t_anchor = Float32(0.0)
        t_has_anchor = Int32(0)
        t_count = Float32(0.0)
        t_sum_d = Float32(0.0)
        t_sum_d2 = Float32(0.0)

        if const_expr(self.single_pass):
            for step in cutlass.range_constexpr(self.num_steps):
                col = Int32(step * self.elems_per_step) + tid * Int32(8)
                if col < Int32(self.hidden_size):
                    elem_off = row_elem_base + Int64(col)
                    h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(x_base, elem_off)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3, r4, r5, r6, r7 = self._load_8_x(
                            res_base, elem_off
                        )
                        h0 = h0 + r0
                        h1 = h1 + r1
                        h2 = h2 + r2
                        h3 = h3 + r3
                        h4 = h4 + r4
                        h5 = h5 + r5
                        h6 = h6 + r6
                        h7 = h7 + r7
                    h_cache[step * 8 + 0] = h0
                    h_cache[step * 8 + 1] = h1
                    h_cache[step * 8 + 2] = h2
                    h_cache[step * 8 + 3] = h3
                    h_cache[step * 8 + 4] = h4
                    h_cache[step * 8 + 5] = h5
                    h_cache[step * 8 + 6] = h6
                    h_cache[step * 8 + 7] = h7
                    if t_has_anchor == Int32(0):
                        t_anchor = h0
                        t_has_anchor = Int32(1)
                    d0 = h0 - t_anchor
                    d1 = h1 - t_anchor
                    d2 = h2 - t_anchor
                    d3 = h3 - t_anchor
                    d4 = h4 - t_anchor
                    d5 = h5 - t_anchor
                    d6 = h6 - t_anchor
                    d7 = h7 - t_anchor
                    t_sum_d = t_sum_d + ((d0 + d1) + (d2 + d3) + (d4 + d5) + (d6 + d7))
                    t_sum_d2 = t_sum_d2 + (
                        (d0 * d0 + d1 * d1)
                        + (d2 * d2 + d3 * d3)
                        + (d4 * d4 + d5 * d5)
                        + (d6 * d6 + d7 * d7)
                    )
                    t_count = t_count + Float32(8.0)
        else:
            for step in cutlass.range(self.num_steps, unroll=1):
                p1_col = Int32(step) * Int32(self.elems_per_step) + tid * Int32(8)
                if p1_col < Int32(self.hidden_size):
                    elem_off = row_elem_base + Int64(p1_col)
                    h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(x_base, elem_off)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3, r4, r5, r6, r7 = self._load_8_x(
                            res_base, elem_off
                        )
                        h0 = h0 + r0
                        h1 = h1 + r1
                        h2 = h2 + r2
                        h3 = h3 + r3
                        h4 = h4 + r4
                        h5 = h5 + r5
                        h6 = h6 + r6
                        h7 = h7 + r7
                    if t_has_anchor == Int32(0):
                        t_anchor = h0
                        t_has_anchor = Int32(1)
                    d0 = h0 - t_anchor
                    d1 = h1 - t_anchor
                    d2 = h2 - t_anchor
                    d3 = h3 - t_anchor
                    d4 = h4 - t_anchor
                    d5 = h5 - t_anchor
                    d6 = h6 - t_anchor
                    d7 = h7 - t_anchor
                    t_sum_d = t_sum_d + ((d0 + d1) + (d2 + d3) + (d4 + d5) + (d6 + d7))
                    t_sum_d2 = t_sum_d2 + (
                        (d0 * d0 + d1 * d1)
                        + (d2 * d2 + d3 * d3)
                        + (d4 * d4 + d5 * d5)
                        + (d6 * d6 + d7 * d7)
                    )
                    t_count = t_count + Float32(8.0)

        t_dmean = Float32(0.0)
        t_m2 = Float32(0.0)
        if t_count > Float32(0.0):
            if const_expr(self.fast_math):
                t_dmean = t_sum_d * cute.arch.rcp_approx(t_count)
            else:
                t_dmean = div_rn_f32(t_sum_d, t_count)
            t_m2 = fmax_f32(t_sum_d2 - t_sum_d * t_dmean, Float32(0.0))

        # Warp-level Chan merge (all 32 lanes participate in shuffles).
        w_count = t_count
        w_anchor = t_anchor
        w_dmean = t_dmean
        w_m2 = t_m2
        for shift_idx in cutlass.range_constexpr(5):
            off = 16 >> shift_idx
            o_count = cute.arch.shuffle_sync_down(w_count, offset=off)
            o_anchor = cute.arch.shuffle_sync_down(w_anchor, offset=off)
            o_dmean = cute.arch.shuffle_sync_down(w_dmean, offset=off)
            o_m2 = cute.arch.shuffle_sync_down(w_m2, offset=off)
            if lane < Int32(off):
                w_count, w_anchor, w_dmean, w_m2 = _chan_merge_pair(
                    w_count,
                    w_anchor,
                    w_dmean,
                    w_m2,
                    o_count,
                    o_anchor,
                    o_dmean,
                    o_m2,
                    self.fast_math,
                )

        row_anchor = Float32(0.0)
        row_dmean = Float32(0.0)
        row_rstd = Float32(0.0)
        if const_expr(self.warps == 1):
            if lane == Int32(0):
                if const_expr(self.fast_math):
                    var = fmax_f32(
                        w_m2 * Float32(1.0 / float(self.hidden_size)), Float32(0.0)
                    )
                    row_rstd = cute.math.rsqrt(var + eps, fastmath=True)
                else:
                    var = fmax_f32(
                        div_rn_f32(w_m2, Float32(float(self.hidden_size))), Float32(0.0)
                    )
                    row_rstd = div_rn_f32(Float32(1.0), _sqrt_rn_f32(var + eps))
                row_anchor = w_anchor
                row_dmean = w_dmean
            row_anchor = cute.arch.shuffle_sync(row_anchor, Int32(0))
            row_dmean = cute.arch.shuffle_sync(row_dmean, Int32(0))
            row_rstd = cute.arch.shuffle_sync(row_rstd, Int32(0))
        else:
            if lane == Int32(0):
                s_count[warp] = w_count
                s_anchor[warp] = w_anchor
                s_dmean[warp] = w_dmean
                s_m2[warp] = w_m2
            cute.arch.barrier()
            if warp == Int32(0):
                b_count = Float32(0.0)
                b_anchor = Float32(0.0)
                b_dmean = Float32(0.0)
                b_m2 = Float32(0.0)
                if lane < Int32(self.warps):
                    b_count = s_count[lane]
                    b_anchor = s_anchor[lane]
                    b_dmean = s_dmean[lane]
                    b_m2 = s_m2[lane]
                for shift_idx in cutlass.range_constexpr(5):
                    off = 16 >> shift_idx
                    ob_count = cute.arch.shuffle_sync_down(b_count, offset=off)
                    ob_anchor = cute.arch.shuffle_sync_down(b_anchor, offset=off)
                    ob_dmean = cute.arch.shuffle_sync_down(b_dmean, offset=off)
                    ob_m2 = cute.arch.shuffle_sync_down(b_m2, offset=off)
                    if lane < Int32(off):
                        b_count, b_anchor, b_dmean, b_m2 = _chan_merge_pair(
                            b_count,
                            b_anchor,
                            b_dmean,
                            b_m2,
                            ob_count,
                            ob_anchor,
                            ob_dmean,
                            ob_m2,
                            self.fast_math,
                        )
                if lane == Int32(0):
                    if const_expr(self.fast_math):
                        var = fmax_f32(
                            b_m2 * Float32(1.0 / float(self.hidden_size)), Float32(0.0)
                        )
                        rstd_val = cute.math.rsqrt(var + eps, fastmath=True)
                    else:
                        var = fmax_f32(
                            div_rn_f32(b_m2, Float32(float(self.hidden_size))),
                            Float32(0.0),
                        )
                        rstd_val = div_rn_f32(Float32(1.0), _sqrt_rn_f32(var + eps))
                    s_row_stats[0] = b_anchor
                    s_row_stats[1] = b_dmean
                    s_row_stats[2] = rstd_val
            cute.arch.barrier()
            row_anchor = s_row_stats[0]
            row_dmean = s_row_stats[1]
            row_rstd = s_row_stats[2]

        # ------------------------------------------------------------------
        # Pass 2: Normalize + Affine/AdaLN + Inline Block-32 MXFP6 Quantize
        # ------------------------------------------------------------------
        if const_expr(self.single_pass):
            for step in cutlass.range_constexpr(self.num_steps):
                col = Int32(step * self.elems_per_step) + tid * Int32(8)
                h0 = h_cache[step * 8 + 0]
                h1 = h_cache[step * 8 + 1]
                h2 = h_cache[step * 8 + 2]
                h3 = h_cache[step * 8 + 3]
                h4 = h_cache[step * 8 + 4]
                h5 = h_cache[step * 8 + 5]
                h6 = h_cache[step * 8 + 6]
                h7 = h_cache[step * 8 + 7]
                self._pass2_quant_store_step(
                    col,
                    row_i32,
                    row_elem_base,
                    row_q_byte_base,
                    cond_elem_base,
                    lane,
                    lane_in_group,
                    row_anchor,
                    row_dmean,
                    row_rstd,
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    h7,
                    res_out_base,
                    w_base,
                    b_base,
                    scale_base,
                    shift_base,
                    q_base,
                    sf_base,
                )
        else:
            for step in cutlass.range(self.num_steps, unroll=1):
                p2_col = Int32(step) * Int32(self.elems_per_step) + tid * Int32(8)
                h0 = Float32(0.0)
                h1 = Float32(0.0)
                h2 = Float32(0.0)
                h3 = Float32(0.0)
                h4 = Float32(0.0)
                h5 = Float32(0.0)
                h6 = Float32(0.0)
                h7 = Float32(0.0)
                if p2_col < Int32(self.hidden_size):
                    elem_off = row_elem_base + Int64(p2_col)
                    h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(x_base, elem_off)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3, r4, r5, r6, r7 = self._load_8_x(
                            res_base, elem_off
                        )
                        h0 = h0 + r0
                        h1 = h1 + r1
                        h2 = h2 + r2
                        h3 = h3 + r3
                        h4 = h4 + r4
                        h5 = h5 + r5
                        h6 = h6 + r6
                        h7 = h7 + r7
                self._pass2_quant_store_step(
                    p2_col,
                    row_i32,
                    row_elem_base,
                    row_q_byte_base,
                    cond_elem_base,
                    lane,
                    lane_in_group,
                    row_anchor,
                    row_dmean,
                    row_rstd,
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    h7,
                    res_out_base,
                    w_base,
                    b_base,
                    scale_base,
                    shift_base,
                    q_base,
                    sf_base,
                )

        # Deterministic M-padding zeroing for swizzled 128x4 MMA scale layout.
        if const_expr(self.is_swizzled):
            if row_i32 == num_rows - Int32(1):
                m_pad = (
                    (num_rows + Int32(MXFP6_ROW_TILE - 1)) // Int32(MXFP6_ROW_TILE)
                ) * Int32(MXFP6_ROW_TILE)
                pad_rows = m_pad - num_rows
                total_pad_words = pad_rows * Int32(self.k_tiles)
                idx = tid
                while idx < total_pad_words:
                    pad_r = num_rows + (idx // Int32(self.k_tiles))
                    tile_k = idx % Int32(self.k_tiles)
                    self._store_scale_u32(sf_base, pad_r, tile_k * Int32(4), Uint32(0))
                    idx = idx + Int32(self.threads)

        # Ensure all CTA stores are issued before releasing PDL dependents.
        if const_expr(self.use_pdl):
            cute.arch.barrier()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        residual_out_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        shift_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        out_q_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        eps: Float32,
        num_rows: Int32,
        seq_len: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            residual_ptr,
            residual_out_ptr,
            weight_ptr,
            bias_ptr,
            shift_ptr,
            scale_ptr,
            out_q_ptr,
            out_sf_ptr,
            eps,
            num_rows,
            seq_len,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


@dataclass
class _CompiledLayerNormQuantMxfp6:
    compiled: object
    hidden_size: int
    dtype: torch.dtype
    scale_layout: str
    use_pdl: bool
    fast_math: bool
    compile_spec: KernelCompileSpec

    def __call__(self, *args: Any) -> Any:
        return run_compiled(self.compiled, args)


def _make_fake_compile_pointers(
    dtype: torch.dtype,
    *,
    weight_is_fp32: bool,
    bias_is_fp32: bool,
    shift_is_fp32: bool,
    scale_is_fp32: bool,
):
    elem_type = _cutlass_dtype(dtype)
    elem_align = elem_type.width // 8

    def _x_ptr() -> cute.Pointer:
        return make_ptr(elem_type, 16, cute.AddressSpace.gmem, assumed_align=elem_align)

    def _p_ptr(is_fp32: bool) -> cute.Pointer:
        if is_fp32:
            return make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
        return make_ptr(elem_type, 16, cute.AddressSpace.gmem, assumed_align=elem_align)

    return (
        _x_ptr(),
        _x_ptr(),
        _x_ptr(),
        _p_ptr(weight_is_fp32),
        _p_ptr(bias_is_fp32),
        _p_ptr(shift_is_fp32),
        _p_ptr(scale_is_fp32),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
    )


def _compile_device(
    *,
    device: torch.device,
    device_ordinal: int,
    hidden_size: int,
    dtype: torch.dtype,
    has_residual: bool,
    write_residual_out: bool,
    has_weight: bool,
    has_bias: bool,
    has_shift: bool,
    has_scale: bool,
    weight_is_fp32: bool,
    bias_is_fp32: bool,
    shift_is_fp32: bool,
    scale_is_fp32: bool,
    scale_layout: str,
    use_pdl: bool,
    fast_math: bool,
    stream: cuda.CUstream | None,
) -> _CompiledLayerNormQuantMxfp6:
    eff_w_fp32 = bool(weight_is_fp32 and has_weight)
    eff_b_fp32 = bool(bias_is_fp32 and has_bias)
    eff_sh_fp32 = bool(shift_is_fp32 and has_shift)
    eff_sc_fp32 = bool(scale_is_fp32 and has_scale)

    spec_tuple: tuple[object, ...] = (
        int(hidden_size),
        _dtype_tag(dtype),
        bool(has_residual),
        bool(write_residual_out),
        bool(has_weight),
        bool(has_bias),
        bool(has_shift),
        bool(has_scale),
        eff_w_fp32,
        eff_b_fp32,
        eff_sh_fp32,
        eff_sc_fp32,
        str(scale_layout),
        bool(use_pdl),
        bool(fast_math),
    )
    cache_key = (int(device_ordinal), *spec_tuple)

    is_deferred = planning() or compile_only_launches_enabled()
    if not is_deferred:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(cache_key)
        if cached is not None:
            for program in program_keys(cached):
                record_program(program, cached.compiled)
            retain_program_carriers(cached)
            return cached

    if not planning() and not is_supported(device):
        raise RuntimeError(
            f"fused_layer_norm_quant_mxfp6 requires an SM120/SM121 CUDA device, got {device}"
        )

    has_cuda = torch.cuda.is_available()
    dev_ctx = (
        torch.cuda.device(device)
        if (not is_deferred or has_cuda)
        else contextlib.nullcontext()
    )
    with dev_ctx:
        if not is_deferred:
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing and stream is not None:
                res, status = cuda.cuStreamIsCapturing(stream)
                if (
                    res != cuda.CUresult.CUDA_SUCCESS
                    or status
                    != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
                ):
                    capturing = True
            if capturing:
                raise RuntimeError(
                    "fused_layer_norm_quant_mxfp6 encountered a compile cache miss "
                    "during CUDA Graph capture; pre-compile via "
                    "compile_fused_layer_norm_quant_mxfp6(...) before capturing"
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
        kernel = FusedLayerNormQuantMxfp6Kernel(
            hidden_size=hidden_size,
            dtype=dtype,
            has_residual=has_residual,
            write_residual_out=write_residual_out,
            has_weight=has_weight,
            has_bias=has_bias,
            has_shift=has_shift,
            has_scale=has_scale,
            weight_is_fp32=eff_w_fp32,
            bias_is_fp32=eff_b_fp32,
            shift_is_fp32=eff_sh_fp32,
            scale_is_fp32=eff_sc_fp32,
            scale_layout=scale_layout,
            use_pdl=use_pdl,
            fast_math=fast_math,
        )
        compile_spec = KernelCompileSpec.from_key(
            FUSED_LAYER_NORM_QUANT_MXFP6_COMPILE_ID,
            FUSED_LAYER_NORM_QUANT_MXFP6_COMPILE_VERSION,
            spec_tuple,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=kernel,
            cache_key=compile_spec,
        )
        fake_ptrs = _make_fake_compile_pointers(
            dtype,
            weight_is_fp32=eff_w_fp32,
            bias_is_fp32=eff_b_fp32,
            shift_is_fp32=eff_sh_fp32,
            scale_is_fp32=eff_sc_fp32,
        )
        compiled = b12x_compile(
            kernel,
            *fake_ptrs,
            Float32(1.0e-5),
            Int32(1),
            Int32(1),
            cu_stream,
            compile_spec=compile_spec,
        )

    carrier = _CompiledLayerNormQuantMxfp6(
        compiled=compiled,
        hidden_size=hidden_size,
        dtype=dtype,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
        compile_spec=compile_spec,
    )
    attach_programs(carrier, compiled)

    if is_deferred:
        retain_program_carriers(carrier)
        return carrier

    load_programs(carrier)
    with _PROGRAM_CACHE_LOCK:
        existing = _PROGRAM_CACHE.setdefault(cache_key, carrier)
    for program in program_keys(existing):
        record_program(program, existing.compiled)
    retain_program_carriers(existing)
    return existing


def compile_fused_layer_norm_quant_mxfp6(
    *,
    hidden_size: int,
    dtype: torch.dtype = torch.bfloat16,
    has_residual: bool = False,
    write_residual_out: bool = False,
    has_weight: bool = False,
    has_bias: bool = False,
    has_shift: bool = False,
    has_scale: bool = False,
    weight_is_fp32: bool = False,
    bias_is_fp32: bool = False,
    shift_is_fp32: bool = False,
    scale_is_fp32: bool = False,
    scale_layout: str = "linear",
    use_pdl: bool | None = None,
    fast_math: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> _CompiledLayerNormQuantMxfp6:
    """Validate static options, compile, and cache ``FusedLayerNormQuantMxfp6Kernel``."""
    n = _validate_hidden_size(hidden_size)
    dt = _require_dtype(dtype, "dtype")
    has_res = _require_strict_bool(has_residual, "has_residual")
    wr_res = _require_strict_bool(write_residual_out, "write_residual_out")
    if wr_res and not has_res:
        raise ValueError("write_residual_out=True requires has_residual=True")
    has_w = _require_strict_bool(has_weight, "has_weight")
    has_b = _require_strict_bool(has_bias, "has_bias")
    has_sh = _require_strict_bool(has_shift, "has_shift")
    has_sc = _require_strict_bool(has_scale, "has_scale")
    w_fp32 = _require_strict_bool(weight_is_fp32, "weight_is_fp32")
    b_fp32 = _require_strict_bool(bias_is_fp32, "bias_is_fp32")
    sh_fp32 = _require_strict_bool(shift_is_fp32, "shift_is_fp32")
    sc_fp32 = _require_strict_bool(scale_is_fp32, "scale_is_fp32")
    layout = _validate_scale_layout(scale_layout)
    fm = _require_strict_bool(fast_math, "fast_math")
    dev, ordinal = _resolve_compile_device(device)
    pdl = _resolve_use_pdl(use_pdl, dev)
    return _compile_device(
        device=dev,
        device_ordinal=ordinal,
        hidden_size=n,
        dtype=dt,
        has_residual=has_res,
        write_residual_out=wr_res,
        has_weight=has_w,
        has_bias=has_b,
        has_shift=has_sh,
        has_scale=has_sc,
        weight_is_fp32=w_fp32,
        bias_is_fp32=b_fp32,
        shift_is_fp32=sh_fp32,
        scale_is_fp32=sc_fp32,
        scale_layout=layout,
        use_pdl=pdl,
        fast_math=fm,
        stream=stream,
    )


def clear_caches() -> None:
    """Clear the in-process compiled kernel cache."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def _check_contiguous_cuda(
    name: str,
    tensor: Any,
    *,
    device: torch.device,
    expected_shape: tuple[int, ...],
    allowed_dtypes: tuple[torch.dtype, ...],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in allowed_dtypes:
        raise TypeError(
            f"{name} must have dtype in {allowed_dtypes}, got {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} shape must be {expected_shape}, got {tuple(tensor.shape)}"
        )
    if tensor.numel() > 0 and tensor.data_ptr() % tensor.element_size() != 0:
        raise ValueError(f"{name} base pointer must be element-aligned")


def _validate_swizzled_scale_tensor(
    out_sf: torch.Tensor, *, num_rows: int, hidden_size: int
) -> None:
    expected_2d = mxfp6_scale_shape(num_rows, hidden_size, scale_layout="swizzled")
    expected_nbytes = expected_2d[0] * expected_2d[1]
    if tuple(out_sf.shape) == expected_2d:
        if not out_sf.is_contiguous():
            raise ValueError("2-D swizzled out_sf must be contiguous")
        return
    if out_sf.ndim == 1 and int(out_sf.numel()) == expected_nbytes:
        if not out_sf.is_contiguous():
            raise ValueError("1-D swizzled out_sf must be contiguous")
        return
    groups = hidden_size // MXFP6_BLOCK_SIZE
    m_tiles = (num_rows + MXFP6_ROW_TILE - 1) // MXFP6_ROW_TILE if num_rows > 0 else 0
    k_tiles = (groups + MXFP6_K_TILE - 1) // MXFP6_K_TILE
    if tuple(out_sf.shape) == (32, 4, m_tiles, 4, k_tiles, 1):
        if num_rows > 0:
            expected_stride = (
                16,
                4,
                k_tiles * 512,
                1,
                512,
                m_tiles * k_tiles * 512,
            )
            if not all(
                s == e
                for sz, s, e in zip(
                    out_sf.shape, out_sf.stride(), expected_stride, strict=True
                )
                if sz > 1
            ):
                raise ValueError(
                    "6-D swizzled out_sf must have canonical MMA strides "
                    f"{expected_stride} (on dims > 1), got {tuple(out_sf.stride())}"
                )
        return
    raise ValueError(
        f"out_sf swizzled shape must be {expected_2d}, ({expected_nbytes},), "
        f"or (32, 4, {m_tiles}, 4, {k_tiles}, 1), got {tuple(out_sf.shape)}"
    )


def _byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return (0, 0)
    start = int(t.data_ptr())
    elem_size = int(t.element_size())
    if t.is_contiguous():
        return (start, start + int(t.numel()) * elem_size)
    max_elem = sum(
        (int(sz) - 1) * int(st)
        for sz, st in zip(t.shape, t.stride(), strict=True)
        if int(sz) > 1
    )
    return (start, start + (max_elem + 1) * elem_size)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    a0, a1 = _byte_span(a)
    b0, b1 = _byte_span(b)
    if a0 == a1 or b0 == b1:
        return False
    return a0 < b1 and b0 < a1


def _is_exact_same_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device == b.device
        and a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and a.data_ptr() == b.data_ptr()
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
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    if _tensors_overlap(out_q, out_sf):
        raise ValueError("Output out_q must not overlap out_sf")

    all_inputs = (
        ("x", x),
        ("residual", residual),
        ("weight", weight),
        ("bias", bias),
        ("shift", shift),
        ("scale", scale),
    )
    for out_name, out_t in (("out_q", out_q), ("out_sf", out_sf)):
        for in_name, in_t in all_inputs:
            if in_t is not None and _tensors_overlap(out_t, in_t):
                raise ValueError(f"Output {out_name} must not overlap input {in_name}")

    if residual_out is not None:
        if _tensors_overlap(residual_out, out_q):
            raise ValueError("Output residual_out must not overlap out_q")
        if _tensors_overlap(residual_out, out_sf):
            raise ValueError("Output residual_out must not overlap out_sf")
        for param_name, param_t in (
            ("weight", weight),
            ("bias", bias),
            ("shift", shift),
            ("scale", scale),
        ):
            if param_t is not None and _tensors_overlap(residual_out, param_t):
                raise ValueError(
                    f"Output residual_out must not overlap parameter {param_name}"
                )
        for src_name, src_t in (("x", x), ("residual", residual)):
            if src_t is not None and _tensors_overlap(residual_out, src_t):
                if not _is_exact_same_buffer(residual_out, src_t):
                    raise ValueError(
                        f"Output residual_out must not partially overlap {src_name}"
                    )


def fused_layer_norm_quant_mxfp6(
    x: torch.Tensor,
    *,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "linear",
    scale_dtype: torch.dtype = torch.uint8,
    use_pdl: bool | None = None,
    fast_math: bool = False,
    stream: cuda.CUstream | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute single-launch fused LayerNorm (+ residual/affine/AdaLN) -> MXFP6.

    Returns ``(out_q, out_sf)`` where ``out_q`` is packed ``[M, 3*N//4]`` uint8
    E3M2 codes and ``out_sf`` is block-32 UE8M0 scales in ``"linear"`` or
    ``"swizzled"`` 128x4 MMA layout. When ``out_q`` / ``out_sf`` are provided,
    they are written in place with zero allocations.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.device.type != "cuda":
        raise ValueError(f"x must be a CUDA tensor, got {x.device}")
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M, N], got shape {tuple(x.shape)}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    dtype = _require_dtype(x.dtype, "x.dtype")
    num_rows = int(x.shape[0])
    hidden_size = _validate_hidden_size(int(x.shape[1]))
    if num_rows > _MAX_I32:
        raise ValueError(f"num_rows {num_rows} exceeds Int32 domain")
    eps_f = _validate_eps(eps)
    layout = _validate_scale_layout(scale_layout)
    if scale_dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError(
            f"scale_dtype must be torch.uint8 or torch.float8_e8m0fnu, got {scale_dtype!r}"
        )
    fm = _require_strict_bool(fast_math, "fast_math")

    device = x.device
    device_ordinal = (
        int(device.index) if device.index is not None else torch.cuda.current_device()
    )
    norm_device = torch.device("cuda", device_ordinal)
    pdl = _resolve_use_pdl(use_pdl, norm_device)

    if x.numel() > 0 and x.data_ptr() % x.element_size() != 0:
        raise ValueError("x base pointer must be element-aligned")

    packed_cols = mxfp6_packed_cols(hidden_size)
    if out_q is None:
        out_q = torch.empty((num_rows, packed_cols), dtype=torch.uint8, device=device)
    else:
        _check_contiguous_cuda(
            "out_q",
            out_q,
            device=device,
            expected_shape=(num_rows, packed_cols),
            allowed_dtypes=(torch.uint8,),
        )

    if out_sf is None:
        sf_shape = mxfp6_scale_shape(num_rows, hidden_size, scale_layout=layout)
        out_sf = torch.empty(sf_shape, dtype=scale_dtype, device=device)
    else:
        if not isinstance(out_sf, torch.Tensor):
            raise TypeError(
                f"out_sf must be a torch.Tensor, got {type(out_sf).__name__}"
            )
        if out_sf.device != device:
            raise ValueError(f"out_sf must be on {device}, got {out_sf.device}")
        if out_sf.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise TypeError(
                f"out_sf must have dtype uint8 or float8_e8m0fnu, got {out_sf.dtype}"
            )
        if layout == "linear":
            expected_sf_shape = mxfp6_scale_shape(
                num_rows, hidden_size, scale_layout="linear"
            )
            if not out_sf.is_contiguous():
                raise ValueError("out_sf must be contiguous")
            if tuple(out_sf.shape) != expected_sf_shape:
                raise ValueError(
                    f"out_sf linear shape must be {expected_sf_shape}, got {tuple(out_sf.shape)}"
                )
        else:
            _validate_swizzled_scale_tensor(
                out_sf, num_rows=num_rows, hidden_size=hidden_size
            )

    has_residual = residual is not None
    write_residual_out = residual_out is not None
    if write_residual_out and not has_residual:
        raise ValueError("residual_out requires residual to be provided")
    if residual is not None:
        _check_contiguous_cuda(
            "residual",
            residual,
            device=device,
            expected_shape=(num_rows, hidden_size),
            allowed_dtypes=(dtype,),
        )
    if residual_out is not None:
        _check_contiguous_cuda(
            "residual_out",
            residual_out,
            device=device,
            expected_shape=(num_rows, hidden_size),
            allowed_dtypes=(dtype,),
        )

    param_dtypes = (dtype, torch.float32)
    has_weight = weight is not None
    has_bias = bias is not None
    if weight is not None:
        _check_contiguous_cuda(
            "weight",
            weight,
            device=device,
            expected_shape=(hidden_size,),
            allowed_dtypes=param_dtypes,
        )
    if bias is not None:
        _check_contiguous_cuda(
            "bias",
            bias,
            device=device,
            expected_shape=(hidden_size,),
            allowed_dtypes=param_dtypes,
        )

    has_shift = shift is not None
    has_scale = scale is not None
    seq_len = 1
    cond_rows: int | None = None
    for name, tensor in (("shift", shift), ("scale", scale)):
        if tensor is None:
            continue
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.ndim != 2:
            raise ValueError(
                f"{name} must be rank-2 [B, N] or [M, N], got shape {tuple(tensor.shape)}"
            )
        t_rows = int(tensor.shape[0])
        _check_contiguous_cuda(
            name,
            tensor,
            device=device,
            expected_shape=(t_rows, hidden_size),
            allowed_dtypes=param_dtypes,
        )
        if cond_rows is None:
            cond_rows = t_rows
        elif cond_rows != t_rows:
            raise ValueError(
                f"shift rows ({cond_rows}) must match scale rows ({t_rows})"
            )
    if cond_rows is not None and num_rows > 0:
        if cond_rows <= 0 or num_rows % cond_rows != 0:
            raise ValueError(
                f"num_rows ({num_rows}) must be divisible by AdaLN batch size ({cond_rows})"
            )
        seq_len = num_rows // cond_rows

    _check_aliasing(
        x=x,
        residual=residual,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        out_q=out_q,
        out_sf=out_sf,
    )

    if num_rows == 0:
        return out_q, out_sf

    w_fp32 = weight is not None and weight.dtype is torch.float32
    b_fp32 = bias is not None and bias.dtype is torch.float32
    sh_fp32 = shift is not None and shift.dtype is torch.float32
    sc_fp32 = scale is not None and scale.dtype is torch.float32

    compiled = _compile_device(
        device=norm_device,
        device_ordinal=device_ordinal,
        hidden_size=hidden_size,
        dtype=dtype,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        has_weight=has_weight,
        has_bias=has_bias,
        has_shift=has_shift,
        has_scale=has_scale,
        weight_is_fp32=w_fp32,
        bias_is_fp32=b_fp32,
        shift_is_fp32=sh_fp32,
        scale_is_fp32=sc_fp32,
        scale_layout=layout,
        use_pdl=pdl,
        fast_math=fm,
        stream=stream,
    )

    if planning() or compile_only_launches_enabled():
        return out_q, out_sf

    elem_type = _cutlass_dtype(dtype)
    elem_align = elem_type.width // 8

    def _x_ptr(t: torch.Tensor | None) -> cute.Pointer:
        addr = 16 if t is None else t.data_ptr()
        return make_ptr(
            elem_type, addr, cute.AddressSpace.gmem, assumed_align=elem_align
        )

    def _param_ptr(t: torch.Tensor | None, is_fp32: bool) -> cute.Pointer:
        addr = 16 if t is None else t.data_ptr()
        if is_fp32:
            return make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=4)
        return make_ptr(
            elem_type, addr, cute.AddressSpace.gmem, assumed_align=elem_align
        )

    with torch.cuda.device(norm_device):
        cu_stream = current_cuda_stream() if stream is None else stream
        compiled(
            _x_ptr(x),
            _x_ptr(residual),
            _x_ptr(residual_out),
            _param_ptr(weight, w_fp32),
            _param_ptr(bias, b_fp32),
            _param_ptr(shift, sh_fp32),
            _param_ptr(scale, sc_fp32),
            make_ptr(Uint8, out_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(Uint8, out_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=1),
            Float32(eps_f),
            Int32(num_rows),
            Int32(seq_len),
            cu_stream,
        )
    return out_q, out_sf


__all__ = [
    "FUSED_LAYER_NORM_QUANT_MXFP6_COMPILE_ID",
    "FUSED_LAYER_NORM_QUANT_MXFP6_COMPILE_VERSION",
    "FusedLayerNormQuantMxfp6Kernel",
    "MAX_HIDDEN_SIZE",
    "MXFP6_BLOCK_SIZE",
    "MXFP6_K_TILE",
    "MXFP6_ROW_TILE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "clear_caches",
    "compile_fused_layer_norm_quant_mxfp6",
    "fused_layer_norm_quant_mxfp6",
    "is_supported",
    "mxfp6_packed_cols",
    "mxfp6_scale_nbytes",
    "mxfp6_scale_shape",
]
