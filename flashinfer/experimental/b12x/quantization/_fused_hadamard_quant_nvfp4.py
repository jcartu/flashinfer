# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused Walsh-Hadamard + NVFP4 quantization kernel.

Fuses optional pre-norm residual addition (with optional ``residual_out``
writeback), optional ``RMSNorm`` (with optional affine ``weight``), optional
Rademacher sign randomization (``signs`` of shape ``[block_size]`` or ``[N]``),
exact normalized radix-2 butterfly Walsh-Hadamard Transform
(``block_size in {16, 32, 64, 128}`` purely in registers + SM120 warp shuffles
``shfl.sync.bfly`` with zero shared-memory staging), and block-16 NVFP4
quantization (packed 2x4-bit ``float4_e2m1fn_x2`` values in ``[M, N // 2]`` and
``float8_e4m3fn`` scales in ``"linear"`` or ``"swizzled"`` 128x4 MMA layout).

When ``apply_rms_norm=False``, the kernel runs as a true single-pass
zero-barrier streaming transform for every width up to ``MAX_HIDDEN_SIZE``.
When ``apply_rms_norm=True``, widths fitting in the register budget
(``<= 16384``) cache ``x + residual`` in registers across Pass 1 and Pass 2,
while wider rows (``<= 65536``) stream in two passes via ``cutlass.range(...,
unroll=1)`` to avoid PTX unroll bloat.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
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
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    f16x2_to_f32x2,
    fp8_e4m3_to_f32,
    fp8_e4m3_to_f32_and_rcp,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import (
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    rcp_approx_ftz,
)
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

FUSED_HADAMARD_QUANT_NVFP4_COMPILE_ID = "quantization.fused_hadamard_quant_nvfp4"
FUSED_HADAMARD_QUANT_NVFP4_COMPILE_VERSION = 1

NVFP4_BLOCK_SIZE = SF_VEC_SIZE  # 16
NVFP4_ROW_TILE = 128
NVFP4_K_TILE = 4
MAX_HIDDEN_SIZE = 65536
SUPPORTED_BLOCK_SIZES = (16, 32, 64, 128)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_OUT_DTYPES = (torch.uint8, torch.float4_e2m1fn_x2)
SUPPORTED_SCALE_DTYPES = (torch.float8_e4m3fn, torch.uint8)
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


def _require_strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_dtype(dtype: Any, name: str = "dtype") -> torch.dtype:
    if not isinstance(dtype, torch.dtype) or dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"{name} must be one of {SUPPORTED_DTYPES}, got {dtype!r}")
    return dtype


def _validate_block_size(block_size: Any) -> int:
    b = _require_strict_int(block_size, "block_size")
    if b not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be one of {SUPPORTED_BLOCK_SIZES}, got {b}")
    return b


def _validate_hidden_size(hidden_size: Any, *, block_size: int = 16) -> int:
    n = _require_strict_int(hidden_size, "hidden_size")
    b = _validate_block_size(block_size)
    if n <= 0 or n > MAX_HIDDEN_SIZE:
        raise ValueError(f"hidden_size must be in [1, {MAX_HIDDEN_SIZE}], got {n}")
    if n % b != 0:
        raise ValueError(f"hidden_size ({n}) must be divisible by block_size ({b})")
    return n


def _validate_scale_layout(scale_layout: Any) -> str:
    if not isinstance(scale_layout, str) or scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    return scale_layout


def _validate_eps(eps: Any) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(f"eps must be a float, got {type(eps).__name__}")
    val = float(eps)
    if not math.isfinite(val) or val < 0.0 or val > _MAX_F32:
        raise ValueError(f"eps must be finite and in [0, {_MAX_F32}], got {eps!r}")
    return val


def _validate_global_scale_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"global_scale must be a CUDA float32 scalar tensor, float, or None, "
            f"got {type(value).__name__}"
        )
    val = float(value)
    if not math.isfinite(val) or val <= 0.0 or val > _MAX_F32:
        raise ValueError(
            f"global_scale must be finite and in (0, {_MAX_F32}], got {value!r}"
        )
    return val


def nvfp4_packed_cols(hidden_size: int) -> int:
    """Return packed FP4 column byte count ``N // 2`` for ``hidden_size``."""
    n = _validate_hidden_size(hidden_size, block_size=NVFP4_BLOCK_SIZE)
    return n // 2


def nvfp4_scale_shape(
    num_rows: int, hidden_size: int, *, scale_layout: str = "swizzled"
) -> tuple[int, int]:
    """Return 2-D scale tensor shape for ``linear`` or ``swizzled`` 128x4 MMA layout."""
    m = _require_strict_int(num_rows, "num_rows")
    if m < 0 or m > _MAX_I32:
        raise ValueError(f"num_rows must be in [0, {_MAX_I32}], got {m}")
    n = _validate_hidden_size(hidden_size, block_size=NVFP4_BLOCK_SIZE)
    layout = _validate_scale_layout(scale_layout)
    groups = n // NVFP4_BLOCK_SIZE
    if layout == "linear":
        return (m, groups)
    m_pad = (
        ((m + NVFP4_ROW_TILE - 1) // NVFP4_ROW_TILE) * NVFP4_ROW_TILE if m > 0 else 0
    )
    k_pad = ((groups + NVFP4_K_TILE - 1) // NVFP4_K_TILE) * NVFP4_K_TILE
    return (m_pad, k_pad)


def nvfp4_scale_nbytes(
    num_rows: int, hidden_size: int, *, scale_layout: str = "swizzled"
) -> int:
    """Return total scale byte count for ``num_rows`` and ``hidden_size``."""
    s0, s1 = nvfp4_scale_shape(num_rows, hidden_size, scale_layout=scale_layout)
    return s0 * s1


def _parse_cuda_device_for_gating(device: Any) -> torch.device | None:
    if device is None:
        return None
    if isinstance(device, bool):
        raise ValueError("device cannot be a bool")
    if isinstance(device, int):
        if device < 0 or device > _MAX_DEVICE_ORDINAL:
            raise ValueError(f"CUDA device index out of range: {device}")
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            return torch.device("cuda")
        match = _CUDA_ORDINAL_RE.match(device)
        if not match:
            raise ValueError(f"Unsupported device string: {device!r}")
        idx = int(match.group(1))
        if idx > _MAX_DEVICE_ORDINAL:
            raise ValueError(f"CUDA device index out of range: {idx}")
        return torch.device("cuda", idx)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"Non-CUDA device: {device}")
        if device.index is not None and (
            device.index < 0 or device.index > _MAX_DEVICE_ORDINAL
        ):
            raise ValueError(f"CUDA device index out of range: {device.index}")
        return device
    raise ValueError(f"Unsupported device type: {type(device).__name__}")


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` is an available SM120/SM121 CUDA device."""
    try:
        parsed = _parse_cuda_device_for_gating(device)
    except ValueError:
        return False
    if not torch.cuda.is_available():
        return False
    count = torch.cuda.device_count()
    if count <= 0:
        return False
    if parsed is not None and parsed.index is not None and parsed.index >= count:
        return False
    try:
        return bool(default_is_supported(parsed))
    except Exception:
        return False


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device | None) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(
                device,
                env_var="B12X_FUSED_HADAMARD_QUANT_NVFP4_PDL",
                default=False,
            )
        )
    return _require_strict_bool(use_pdl, "use_pdl")


def _select_warps(hidden_size: int) -> int:
    # Each thread handles 8 elements; 1 warp covers 256 elements (2x max block_size=128).
    if hidden_size <= 256:
        return 1
    if hidden_size <= 512:
        return 2
    if hidden_size <= 1024:
        return 4
    if hidden_size <= 2048:
        return 8
    return 16


def _compute_geometry(hidden_size: int, apply_rms_norm: bool) -> tuple[int, int, bool]:
    warps = _select_warps(hidden_size)
    elems_per_step = warps * 32 * 8
    num_steps = (hidden_size + elems_per_step - 1) // elems_per_step
    single_pass = (not apply_rms_norm) or (num_steps <= _MAX_SINGLE_PASS_STEPS)
    return warps, num_steps, single_pass


def _dtype_tag(dtype: torch.dtype) -> str:
    if dtype is torch.bfloat16:
        return "bf16"
    if dtype is torch.float16:
        return "fp16"
    raise TypeError(f"Unsupported dtype: {dtype!r}")


class FusedHadamardQuantNvfp4Kernel:
    """SM120 CuTe-DSL fused Walsh-Hadamard (+ optional RMSNorm) -> NVFP4 kernel."""

    def __init__(
        self,
        *,
        hidden_size: int,
        block_size: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        apply_rms_norm: bool = False,
        has_residual: bool = False,
        write_residual_out: bool = False,
        has_weight: bool = False,
        weight_is_fp32: bool = False,
        has_signs: bool = False,
        signs_is_fp32: bool = False,
        signs_per_block: bool = False,
        has_global_scale_ptr: bool = False,
        scale_layout: str = "swizzled",
        use_pdl: bool = False,
        fast_math: bool = False,
    ) -> None:
        self.block_size = _validate_block_size(block_size)
        self.hidden_size = _validate_hidden_size(
            hidden_size, block_size=self.block_size
        )
        self.dtype = _require_dtype(dtype)
        self.is_bf16 = self.dtype is torch.bfloat16
        self.apply_rms_norm = _require_strict_bool(apply_rms_norm, "apply_rms_norm")
        self.has_residual = _require_strict_bool(has_residual, "has_residual")
        self.write_residual_out = _require_strict_bool(
            write_residual_out, "write_residual_out"
        )
        if self.write_residual_out and not self.has_residual:
            raise ValueError("write_residual_out requires has_residual=True")
        self.has_weight = _require_strict_bool(has_weight, "has_weight")
        if self.has_weight and not self.apply_rms_norm:
            raise ValueError("has_weight requires apply_rms_norm=True")
        self.weight_is_fp32 = _require_strict_bool(weight_is_fp32, "weight_is_fp32")
        self.has_signs = _require_strict_bool(has_signs, "has_signs")
        self.signs_is_fp32 = _require_strict_bool(signs_is_fp32, "signs_is_fp32")
        self.signs_per_block = _require_strict_bool(signs_per_block, "signs_per_block")
        self.has_global_scale_ptr = _require_strict_bool(
            has_global_scale_ptr, "has_global_scale_ptr"
        )
        self.scale_layout = _validate_scale_layout(scale_layout)
        self.is_swizzled = self.scale_layout == "swizzled"
        self.use_pdl = _require_strict_bool(use_pdl, "use_pdl")
        self.fast_math = _require_strict_bool(fast_math, "fast_math")

        self.groups_k = self.hidden_size // NVFP4_BLOCK_SIZE
        self.packed_cols = self.hidden_size // 2
        self.k_tiles = (self.groups_k + NVFP4_K_TILE - 1) // NVFP4_K_TILE
        self.inv_sqrt_block = float(1.0 / math.sqrt(float(self.block_size)))
        self.warps, self.num_steps, self.single_pass = _compute_geometry(
            self.hidden_size, self.apply_rms_norm
        )
        self.threads = self.warps * 32
        self.elems_per_step = self.threads * 8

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
    ):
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
            st_global_u16(byte_addr + Int64(0), cutlass.Uint16(p0 & Uint32(0xFFFF)))
            st_global_u16(
                byte_addr + Int64(2),
                cutlass.Uint16((p0 >> Uint32(16)) & Uint32(0xFFFF)),
            )
            st_global_u16(byte_addr + Int64(4), cutlass.Uint16(p1 & Uint32(0xFFFF)))
            st_global_u16(
                byte_addr + Int64(6),
                cutlass.Uint16((p1 >> Uint32(16)) & Uint32(0xFFFF)),
            )
            st_global_u16(byte_addr + Int64(8), cutlass.Uint16(p2 & Uint32(0xFFFF)))
            st_global_u16(
                byte_addr + Int64(10),
                cutlass.Uint16((p2 >> Uint32(16)) & Uint32(0xFFFF)),
            )
            st_global_u16(byte_addr + Int64(12), cutlass.Uint16(p3 & Uint32(0xFFFF)))
            st_global_u16(
                byte_addr + Int64(14),
                cutlass.Uint16((p3 >> Uint32(16)) & Uint32(0xFFFF)),
            )

    @cute.jit
    def _store_u32_or_bytes(self, byte_addr: Int64, word: Uint32):
        if (byte_addr & Int64(3)) == Int64(0):
            st_global_u32(byte_addr, word)
        else:
            st_global_u8(byte_addr + Int64(0), Uint8(word & Uint32(0xFF)))
            st_global_u8(
                byte_addr + Int64(1), Uint8((word >> Uint32(8)) & Uint32(0xFF))
            )
            st_global_u8(
                byte_addr + Int64(2), Uint8((word >> Uint32(16)) & Uint32(0xFF))
            )
            st_global_u8(
                byte_addr + Int64(3), Uint8((word >> Uint32(24)) & Uint32(0xFF))
            )

    @cute.jit
    def _store_scale_u32(
        self, sf_base: Int64, row_i32: Int32, group0: Int32, packed_sf: Uint32
    ):
        if const_expr(self.is_swizzled):
            m_tile = row_i32 >> Int32(7)
            m_inner = row_i32 & Int32(127)
            sub = m_inner >> Int32(5)
            lane32 = m_inner & Int32(31)
            k_tile = group0 >> Int32(2)
            byte_off = (
                Int64(m_tile * Int32(self.k_tiles) + k_tile) * Int64(512)
                + Int64(lane32) * Int64(16)
                + Int64(sub) * Int64(4)
            )
            self._store_u32_or_bytes(sf_base + byte_off, packed_sf)
        else:
            byte_off = Int64(row_i32) * Int64(self.groups_k) + Int64(group0)
            self._store_u32_or_bytes(sf_base + byte_off, packed_sf)

    @cute.jit
    def _wht_butterfly_8(
        self,
        lane: Int32,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        v4: Float32,
        v5: Float32,
        v6: Float32,
        v7: Float32,
    ):
        """Exact normalized radix-2 Walsh-Hadamard Transform across ``block_size``."""
        # Stage 1: stride 1 within thread
        a0 = v0 + v1
        a1 = v0 - v1
        a2 = v2 + v3
        a3 = v2 - v3
        a4 = v4 + v5
        a5 = v4 - v5
        a6 = v6 + v7
        a7 = v6 - v7

        # Stage 2: stride 2 within thread
        b0 = a0 + a2
        b1 = a1 + a3
        b2 = a0 - a2
        b3 = a1 - a3
        b4 = a4 + a6
        b5 = a5 + a7
        b6 = a4 - a6
        b7 = a5 - a7

        # Stage 3: stride 4 within thread (exact size-8 WHT)
        y0 = b0 + b4
        y1 = b1 + b5
        y2 = b2 + b6
        y3 = b3 + b7
        y4 = b0 - b4
        y5 = b1 - b5
        y6 = b2 - b6
        y7 = b3 - b7

        # Stage 4: warp butterfly xor=1 -> exact size-16 WHT
        is_hi_1 = (lane & Int32(1)) != Int32(0)
        p0 = cute.arch.shuffle_sync_bfly(y0, offset=1)
        p1 = cute.arch.shuffle_sync_bfly(y1, offset=1)
        p2 = cute.arch.shuffle_sync_bfly(y2, offset=1)
        p3 = cute.arch.shuffle_sync_bfly(y3, offset=1)
        p4 = cute.arch.shuffle_sync_bfly(y4, offset=1)
        p5 = cute.arch.shuffle_sync_bfly(y5, offset=1)
        p6 = cute.arch.shuffle_sync_bfly(y6, offset=1)
        p7 = cute.arch.shuffle_sync_bfly(y7, offset=1)
        y0 = (p0 - y0) if is_hi_1 else (y0 + p0)
        y1 = (p1 - y1) if is_hi_1 else (y1 + p1)
        y2 = (p2 - y2) if is_hi_1 else (y2 + p2)
        y3 = (p3 - y3) if is_hi_1 else (y3 + p3)
        y4 = (p4 - y4) if is_hi_1 else (y4 + p4)
        y5 = (p5 - y5) if is_hi_1 else (y5 + p5)
        y6 = (p6 - y6) if is_hi_1 else (y6 + p6)
        y7 = (p7 - y7) if is_hi_1 else (y7 + p7)

        # Stage 5: warp butterfly xor=2 -> exact size-32 WHT
        if const_expr(self.block_size >= 32):
            is_hi_2 = (lane & Int32(2)) != Int32(0)
            p0 = cute.arch.shuffle_sync_bfly(y0, offset=2)
            p1 = cute.arch.shuffle_sync_bfly(y1, offset=2)
            p2 = cute.arch.shuffle_sync_bfly(y2, offset=2)
            p3 = cute.arch.shuffle_sync_bfly(y3, offset=2)
            p4 = cute.arch.shuffle_sync_bfly(y4, offset=2)
            p5 = cute.arch.shuffle_sync_bfly(y5, offset=2)
            p6 = cute.arch.shuffle_sync_bfly(y6, offset=2)
            p7 = cute.arch.shuffle_sync_bfly(y7, offset=2)
            y0 = (p0 - y0) if is_hi_2 else (y0 + p0)
            y1 = (p1 - y1) if is_hi_2 else (y1 + p1)
            y2 = (p2 - y2) if is_hi_2 else (y2 + p2)
            y3 = (p3 - y3) if is_hi_2 else (y3 + p3)
            y4 = (p4 - y4) if is_hi_2 else (y4 + p4)
            y5 = (p5 - y5) if is_hi_2 else (y5 + p5)
            y6 = (p6 - y6) if is_hi_2 else (y6 + p6)
            y7 = (p7 - y7) if is_hi_2 else (y7 + p7)

        # Stage 6: warp butterfly xor=4 -> exact size-64 WHT
        if const_expr(self.block_size >= 64):
            is_hi_4 = (lane & Int32(4)) != Int32(0)
            p0 = cute.arch.shuffle_sync_bfly(y0, offset=4)
            p1 = cute.arch.shuffle_sync_bfly(y1, offset=4)
            p2 = cute.arch.shuffle_sync_bfly(y2, offset=4)
            p3 = cute.arch.shuffle_sync_bfly(y3, offset=4)
            p4 = cute.arch.shuffle_sync_bfly(y4, offset=4)
            p5 = cute.arch.shuffle_sync_bfly(y5, offset=4)
            p6 = cute.arch.shuffle_sync_bfly(y6, offset=4)
            p7 = cute.arch.shuffle_sync_bfly(y7, offset=4)
            y0 = (p0 - y0) if is_hi_4 else (y0 + p0)
            y1 = (p1 - y1) if is_hi_4 else (y1 + p1)
            y2 = (p2 - y2) if is_hi_4 else (y2 + p2)
            y3 = (p3 - y3) if is_hi_4 else (y3 + p3)
            y4 = (p4 - y4) if is_hi_4 else (y4 + p4)
            y5 = (p5 - y5) if is_hi_4 else (y5 + p5)
            y6 = (p6 - y6) if is_hi_4 else (y6 + p6)
            y7 = (p7 - y7) if is_hi_4 else (y7 + p7)

        # Stage 7: warp butterfly xor=8 -> exact size-128 WHT
        if const_expr(self.block_size == 128):
            is_hi_8 = (lane & Int32(8)) != Int32(0)
            p0 = cute.arch.shuffle_sync_bfly(y0, offset=8)
            p1 = cute.arch.shuffle_sync_bfly(y1, offset=8)
            p2 = cute.arch.shuffle_sync_bfly(y2, offset=8)
            p3 = cute.arch.shuffle_sync_bfly(y3, offset=8)
            p4 = cute.arch.shuffle_sync_bfly(y4, offset=8)
            p5 = cute.arch.shuffle_sync_bfly(y5, offset=8)
            p6 = cute.arch.shuffle_sync_bfly(y6, offset=8)
            p7 = cute.arch.shuffle_sync_bfly(y7, offset=8)
            y0 = (p0 - y0) if is_hi_8 else (y0 + p0)
            y1 = (p1 - y1) if is_hi_8 else (y1 + p1)
            y2 = (p2 - y2) if is_hi_8 else (y2 + p2)
            y3 = (p3 - y3) if is_hi_8 else (y3 + p3)
            y4 = (p4 - y4) if is_hi_8 else (y4 + p4)
            y5 = (p5 - y5) if is_hi_8 else (y5 + p5)
            y6 = (p6 - y6) if is_hi_8 else (y6 + p6)
            y7 = (p7 - y7) if is_hi_8 else (y7 + p7)

        norm = Float32(self.inv_sqrt_block)
        return (
            y0 * norm,
            y1 * norm,
            y2 * norm,
            y3 * norm,
            y4 * norm,
            y5 * norm,
            y6 * norm,
            y7 * norm,
        )

    @cute.jit
    def _wht_quant_store_step(
        self,
        col: Int32,
        row_i32: Int32,
        row_elem_base: Int64,
        row_q_byte_base: Int64,
        lane: Int32,
        row_rstd: Float32,
        gs_val: Float32,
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
        signs_base: Int64,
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

            if const_expr(self.apply_rms_norm):
                y0 = h0 * row_rstd
                y1 = h1 * row_rstd
                y2 = h2 * row_rstd
                y3 = h3 * row_rstd
                y4 = h4 * row_rstd
                y5 = h5 * row_rstd
                y6 = h6 * row_rstd
                y7 = h7 * row_rstd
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
            else:
                y0 = h0
                y1 = h1
                y2 = h2
                y3 = h3
                y4 = h4
                y5 = h5
                y6 = h6
                y7 = h7

            if const_expr(self.has_signs):
                sign_off = (
                    Int64(col & Int32(self.block_size - 1))
                    if const_expr(self.signs_per_block)
                    else Int64(col)
                )
                s0, s1, s2, s3, s4, s5, s6, s7 = self._load_8_param(
                    signs_base, sign_off, self.signs_is_fp32
                )
                y0 = y0 * s0
                y1 = y1 * s1
                y2 = y2 * s2
                y3 = y3 * s3
                y4 = y4 * s4
                y5 = y5 * s5
                y6 = y6 * s6
                y7 = y7 * s7

        # Exact normalized Walsh-Hadamard Transform (all 32 lanes participate).
        y0, y1, y2, y3, y4, y5, y6, y7 = self._wht_butterfly_8(
            lane, y0, y1, y2, y3, y4, y5, y6, y7
        )

        # Block-16 amax across 2 consecutive lanes (all 32 lanes participate).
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

        # NVFP4 E4M3 block scale + native SM120 cvt.rn.satfinite.e2m1x2.f32 packing.
        scale_byte = Uint32(0)
        packed_u32 = Uint32(0)
        if gs_val != Float32(0.0):
            if const_expr(self.fast_math):
                fp4_max_rcp = rcp_approx_ftz(Float32(FLOAT4_E2M1_MAX))
                scale_float = fmin_f32(
                    gs_val * (amax * fp4_max_rcp), Float32(FLOAT8_E4M3_MAX)
                )
                scale_u32 = cvt_f32_to_e4m3(scale_float)
                scale_byte = scale_u32 & Uint32(0xFF)
                inv_qscale = fp8_e4m3_to_f32_and_rcp(scale_u32)
                if inv_qscale != Float32(0.0):
                    inv_eff = inv_qscale * gs_val
                    packed_u32 = cvt_e2m1x8_f32(
                        y0 * inv_eff,
                        y1 * inv_eff,
                        y2 * inv_eff,
                        y3 * inv_eff,
                        y4 * inv_eff,
                        y5 * inv_eff,
                        y6 * inv_eff,
                        y7 * inv_eff,
                    )
            else:
                scale_float = fmin_f32(
                    gs_val * div_rn_f32(amax, Float32(FLOAT4_E2M1_MAX)),
                    Float32(FLOAT8_E4M3_MAX),
                )
                scale_u32 = cvt_f32_to_e4m3(scale_float)
                scale_byte = scale_u32 & Uint32(0xFF)
                qscale = fp8_e4m3_to_f32(scale_u32)
                if qscale != Float32(0.0):
                    val_scale = div_rn_f32(qscale, gs_val)
                    packed_u32 = cvt_e2m1x8_f32(
                        div_rn_f32(y0, val_scale),
                        div_rn_f32(y1, val_scale),
                        div_rn_f32(y2, val_scale),
                        div_rn_f32(y3, val_scale),
                        div_rn_f32(y4, val_scale),
                        div_rn_f32(y5, val_scale),
                        div_rn_f32(y6, val_scale),
                        div_rn_f32(y7, val_scale),
                    )

        # Coalesced 128-bit packed FP4 store (4 lanes = 32 elements = 16 bytes)
        # with clean 4-byte / byte fallback on unaligned rows or 16-elem tails.
        p1 = cute.arch.shuffle_sync_down(packed_u32, offset=1)
        p2 = cute.arch.shuffle_sync_down(packed_u32, offset=2)
        p3 = cute.arch.shuffle_sync_down(packed_u32, offset=3)
        quad_col = col & Int32(-32)
        quad_q_addr = q_base + row_q_byte_base + Int64(quad_col >> Int32(1))
        can_v4 = (quad_col + Int32(32) <= Int32(self.hidden_size)) and (
            (quad_q_addr & Int64(15)) == Int64(0)
        )
        if in_bounds:
            if can_v4:
                if (lane & Int32(3)) == Int32(0):
                    st_global_v4_u32(quad_q_addr, packed_u32, p1, p2, p3)
            else:
                q_addr = q_base + row_q_byte_base + Int64(col >> Int32(1))
                self._store_u32_or_bytes(q_addr, packed_u32)

        # Pack 4 consecutive block-16 scales across 8 lanes (all 32 lanes participate).
        sf_eff = scale_byte if in_bounds else Uint32(0)
        sf_p2 = cute.arch.shuffle_sync_bfly(sf_eff, offset=2)
        sf_p4 = cute.arch.shuffle_sync_bfly(sf_eff, offset=4)
        sf_p6 = cute.arch.shuffle_sync_bfly(sf_p2, offset=4)

        if (lane & Int32(7)) == Int32(0):
            group0 = col >> Int32(4)
            if group0 < Int32(self.groups_k):
                if const_expr(self.is_swizzled):
                    packed_sf = (
                        (sf_eff & Uint32(0xFF))
                        | ((sf_p2 & Uint32(0xFF)) << Uint32(8))
                        | ((sf_p4 & Uint32(0xFF)) << Uint32(16))
                        | ((sf_p6 & Uint32(0xFF)) << Uint32(24))
                    )
                    self._store_scale_u32(sf_base, row_i32, group0, packed_sf)
                else:
                    if group0 + Int32(4) <= Int32(self.groups_k):
                        packed_sf = (
                            (sf_eff & Uint32(0xFF))
                            | ((sf_p2 & Uint32(0xFF)) << Uint32(8))
                            | ((sf_p4 & Uint32(0xFF)) << Uint32(16))
                            | ((sf_p6 & Uint32(0xFF)) << Uint32(24))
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
                                row_sf_base + Int64(1), Uint8(sf_p2 & Uint32(0xFF))
                            )
                        if group0 + Int32(2) < Int32(self.groups_k):
                            st_global_u8(
                                row_sf_base + Int64(2), Uint8(sf_p4 & Uint32(0xFF))
                            )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        res_out_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        signs_ptr: cute.Pointer,
        gs_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
        gs_scalar: Float32,
        eps: Float32,
        num_rows: Int32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        row_i32 = bid

        if row_i32 < num_rows:
            x_base = x_ptr.toint()
            res_base = res_ptr.toint()
            res_out_base = res_out_ptr.toint()
            w_base = w_ptr.toint()
            signs_base = signs_ptr.toint()
            gs_base = gs_ptr.toint()
            q_base = q_ptr.toint()
            sf_base = sf_ptr.toint()

            row_elem_base = Int64(row_i32) * Int64(self.hidden_size)
            row_q_byte_base = Int64(row_i32) * Int64(self.packed_cols)

            gs_val = (
                ld_global_f32(gs_base)
                if const_expr(self.has_global_scale_ptr)
                else gs_scalar
            )

            if const_expr(self.apply_rms_norm):
                smem = cutlass.memory.SmemAllocator()
                s_sum_sq = smem.allocate_tensor(
                    Float32, cute.make_layout((self.warps,)), 16
                )
                s_rstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), 16)
                h_cache = (
                    cute.make_rmem_tensor((self.num_steps * 8,), Float32)
                    if const_expr(self.single_pass)
                    else cute.make_rmem_tensor((1,), Float32)
                )

                # Pass 1: FP32 sum-of-squares reduction across the row
                t_sum_sq = Float32(0.0)
                if const_expr(self.single_pass):
                    for step in cutlass.range_constexpr(self.num_steps):
                        col = Int32(step * self.elems_per_step) + tid * Int32(8)
                        if col < Int32(self.hidden_size):
                            elem_off = row_elem_base + Int64(col)
                            h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(
                                x_base, elem_off
                            )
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
                            t_sum_sq = t_sum_sq + (
                                (h0 * h0 + h1 * h1)
                                + (h2 * h2 + h3 * h3)
                                + (h4 * h4 + h5 * h5)
                                + (h6 * h6 + h7 * h7)
                            )
                else:
                    for step in cutlass.range(self.num_steps, unroll=1):
                        p1_col = Int32(step) * Int32(self.elems_per_step) + tid * Int32(
                            8
                        )
                        if p1_col < Int32(self.hidden_size):
                            elem_off = row_elem_base + Int64(p1_col)
                            h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(
                                x_base, elem_off
                            )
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
                            t_sum_sq = t_sum_sq + (
                                (h0 * h0 + h1 * h1)
                                + (h2 * h2 + h3 * h3)
                                + (h4 * h4 + h5 * h5)
                                + (h6 * h6 + h7 * h7)
                            )

                # Warp + block sum-of-squares reduction
                w_sq = t_sum_sq
                for shift_idx in cutlass.range_constexpr(5):
                    off = 16 >> shift_idx
                    w_sq = w_sq + cute.arch.shuffle_sync_down(w_sq, offset=off)

                row_rstd = Float32(1.0)
                if const_expr(self.warps == 1):
                    if lane == Int32(0):
                        if const_expr(self.fast_math):
                            mean_sq = w_sq * Float32(1.0 / float(self.hidden_size))
                            row_rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
                        else:
                            mean_sq = div_rn_f32(w_sq, Float32(float(self.hidden_size)))
                            row_rstd = div_rn_f32(
                                Float32(1.0), _sqrt_rn_f32(mean_sq + eps)
                            )
                    row_rstd = cute.arch.shuffle_sync(row_rstd, Int32(0))
                else:
                    if lane == Int32(0):
                        s_sum_sq[warp] = w_sq
                    cute.arch.barrier()
                    if warp == Int32(0):
                        b_sq = (
                            s_sum_sq[lane] if lane < Int32(self.warps) else Float32(0.0)
                        )
                        for shift_idx in cutlass.range_constexpr(5):
                            off = 16 >> shift_idx
                            b_sq = b_sq + cute.arch.shuffle_sync_down(b_sq, offset=off)
                        if lane == Int32(0):
                            if const_expr(self.fast_math):
                                mean_sq = b_sq * Float32(1.0 / float(self.hidden_size))
                                s_rstd[0] = cute.math.rsqrt(
                                    mean_sq + eps, fastmath=True
                                )
                            else:
                                mean_sq = div_rn_f32(
                                    b_sq, Float32(float(self.hidden_size))
                                )
                                s_rstd[0] = div_rn_f32(
                                    Float32(1.0), _sqrt_rn_f32(mean_sq + eps)
                                )
                    cute.arch.barrier()
                    row_rstd = s_rstd[0]

                # Pass 2: RMSNorm + signs + WHT + NVFP4 quant + store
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
                        self._wht_quant_store_step(
                            col,
                            row_i32,
                            row_elem_base,
                            row_q_byte_base,
                            lane,
                            row_rstd,
                            gs_val,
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
                            signs_base,
                            q_base,
                            sf_base,
                        )
                else:
                    for step in cutlass.range(self.num_steps, unroll=1):
                        p2_col = Int32(step) * Int32(self.elems_per_step) + tid * Int32(
                            8
                        )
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
                            h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(
                                x_base, elem_off
                            )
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
                        self._wht_quant_store_step(
                            p2_col,
                            row_i32,
                            row_elem_base,
                            row_q_byte_base,
                            lane,
                            row_rstd,
                            gs_val,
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
                            signs_base,
                            q_base,
                            sf_base,
                        )
            else:
                # Zero-barrier true single-pass streaming WHT + NVFP4 (all N <= 65536)
                for step in cutlass.range(self.num_steps, unroll=1):
                    sp_col = Int32(step) * Int32(self.elems_per_step) + tid * Int32(8)
                    h0 = Float32(0.0)
                    h1 = Float32(0.0)
                    h2 = Float32(0.0)
                    h3 = Float32(0.0)
                    h4 = Float32(0.0)
                    h5 = Float32(0.0)
                    h6 = Float32(0.0)
                    h7 = Float32(0.0)
                    if sp_col < Int32(self.hidden_size):
                        elem_off = row_elem_base + Int64(sp_col)
                        h0, h1, h2, h3, h4, h5, h6, h7 = self._load_8_x(
                            x_base, elem_off
                        )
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
                    self._wht_quant_store_step(
                        sp_col,
                        row_i32,
                        row_elem_base,
                        row_q_byte_base,
                        lane,
                        Float32(1.0),
                        gs_val,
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
                        signs_base,
                        q_base,
                        sf_base,
                    )

            # Deterministic M-padding zeroing for swizzled 128x4 MMA scale layout.
            if const_expr(self.is_swizzled):
                if row_i32 == num_rows - Int32(1):
                    m_tiles = (num_rows + Int32(127)) >> Int32(7)
                    m_padded = m_tiles << Int32(7)
                    pad_rows = m_padded - num_rows
                    total_words = pad_rows * Int32(self.k_tiles)
                    idx = tid
                    while idx < total_words:
                        pr = num_rows + (idx // Int32(self.k_tiles))
                        kt = idx - (pr - num_rows) * Int32(self.k_tiles)
                        self._store_scale_u32(sf_base, pr, kt << Int32(2), Uint32(0))
                        idx = idx + Int32(self.threads)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        res_ptr: cute.Pointer,
        res_out_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        signs_ptr: cute.Pointer,
        gs_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
        gs_scalar: Float32,
        eps: Float32,
        num_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            res_ptr,
            res_out_ptr,
            w_ptr,
            signs_ptr,
            gs_ptr,
            q_ptr,
            sf_ptr,
            gs_scalar,
            eps,
            num_rows,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


@dataclass(frozen=True)
class CompiledFusedHadamardQuantNvfp4:
    """Compiled SM120 carrier returned by ``compile_fused_hadamard_quant_nvfp4``."""

    compiled: object
    compile_spec: KernelCompileSpec
    hidden_size: int
    block_size: int
    dtype: torch.dtype
    apply_rms_norm: bool
    has_residual: bool
    write_residual_out: bool
    has_weight: bool
    weight_is_fp32: bool
    has_signs: bool
    signs_is_fp32: bool
    signs_per_block: bool
    has_global_scale_ptr: bool
    scale_layout: str
    use_pdl: bool
    fast_math: bool

    def __call__(self, *args: object) -> None:
        run_compiled(self.compiled, args)


def _make_compile_spec(
    *,
    hidden_size: int,
    block_size: int,
    dtype: torch.dtype,
    apply_rms_norm: bool,
    has_residual: bool,
    write_residual_out: bool,
    has_weight: bool,
    weight_is_fp32: bool,
    has_signs: bool,
    signs_is_fp32: bool,
    signs_per_block: bool,
    has_global_scale_ptr: bool,
    scale_layout: str,
    use_pdl: bool,
    fast_math: bool,
) -> KernelCompileSpec:
    # Device-ordinal-free pure POD key for cross-rank disk-cache invariance.
    key = (
        int(hidden_size),
        int(block_size),
        _dtype_tag(dtype),
        bool(apply_rms_norm),
        bool(has_residual),
        bool(write_residual_out),
        bool(has_weight),
        bool(weight_is_fp32),
        bool(has_signs),
        bool(signs_is_fp32),
        bool(signs_per_block),
        bool(has_global_scale_ptr),
        str(scale_layout),
        bool(use_pdl),
        bool(fast_math),
    )
    return KernelCompileSpec.from_key(
        FUSED_HADAMARD_QUANT_NVFP4_COMPILE_ID,
        FUSED_HADAMARD_QUANT_NVFP4_COMPILE_VERSION,
        key,
    )


def _make_fake_compile_pointers(
    dtype: torch.dtype,
    *,
    weight_is_fp32: bool,
    signs_is_fp32: bool,
):
    x_ty = BFloat16 if dtype is torch.bfloat16 else Float16
    w_ty = Float32 if weight_is_fp32 else x_ty
    s_ty = Float32 if signs_is_fp32 else x_ty
    return (
        make_ptr(x_ty, 0, cutlass.AddressSpace.gmem, assumed_align=2),
        make_ptr(x_ty, 0, cutlass.AddressSpace.gmem, assumed_align=2),
        make_ptr(x_ty, 0, cutlass.AddressSpace.gmem, assumed_align=2),
        make_ptr(
            w_ty,
            0,
            cutlass.AddressSpace.gmem,
            assumed_align=4 if weight_is_fp32 else 2,
        ),
        make_ptr(
            s_ty,
            0,
            cutlass.AddressSpace.gmem,
            assumed_align=4 if signs_is_fp32 else 2,
        ),
        make_ptr(Float32, 0, cutlass.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=1),
        make_ptr(Uint8, 0, cutlass.AddressSpace.gmem, assumed_align=1),
    )


def _compile_device(
    *,
    hidden_size: int,
    block_size: int,
    dtype: torch.dtype,
    apply_rms_norm: bool,
    has_residual: bool,
    write_residual_out: bool,
    has_weight: bool,
    weight_is_fp32: bool,
    has_signs: bool,
    signs_is_fp32: bool,
    signs_per_block: bool,
    has_global_scale_ptr: bool,
    scale_layout: str,
    use_pdl: bool,
    fast_math: bool,
    device: torch.device | None,
) -> CompiledFusedHadamardQuantNvfp4:
    spec = _make_compile_spec(
        hidden_size=hidden_size,
        block_size=block_size,
        dtype=dtype,
        apply_rms_norm=apply_rms_norm,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        has_weight=has_weight,
        weight_is_fp32=weight_is_fp32,
        has_signs=has_signs,
        signs_is_fp32=signs_is_fp32,
        signs_per_block=signs_per_block,
        has_global_scale_ptr=has_global_scale_ptr,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    is_planning = planning()
    is_compile_only = compile_only_launches_enabled()

    if device is None:
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
        elif is_planning:
            dev_idx = 0
        else:
            raise RuntimeError(
                "FusedHadamardQuantNvfp4Kernel requires an available SM120/SM121 CUDA device"
            )
    else:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
        )
    norm_dev = torch.device("cuda", dev_idx)
    cache_key = (dev_idx, spec.hash_key)

    if not is_planning and not is_compile_only:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(cache_key)
            if cached is not None:
                return cached  # type: ignore[return-value]

    raise_if_kernel_resolution_frozen(FUSED_HADAMARD_QUANT_NVFP4_COMPILE_ID)

    if not is_planning and not is_supported(norm_dev):
        raise RuntimeError(
            f"FusedHadamardQuantNvfp4Kernel requires SM120/SM121 CUDA device, got {norm_dev}"
        )

    kernel_obj = FusedHadamardQuantNvfp4Kernel(
        hidden_size=hidden_size,
        block_size=block_size,
        dtype=dtype,
        apply_rms_norm=apply_rms_norm,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        has_weight=has_weight,
        weight_is_fp32=weight_is_fp32,
        has_signs=has_signs,
        signs_is_fp32=signs_is_fp32,
        signs_per_block=signs_per_block,
        has_global_scale_ptr=has_global_scale_ptr,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )

    with (
        torch.cuda.device(dev_idx)
        if torch.cuda.is_available()
        else contextlib.nullcontext()
    ):
        fake_ptrs = _make_fake_compile_pointers(
            dtype,
            weight_is_fp32=weight_is_fp32,
            signs_is_fp32=signs_is_fp32,
        )
        if torch.cuda.is_available():
            cu_stream = current_cuda_stream()
        else:
            from cutlass.cute.runtime import make_fake_stream

            cu_stream = make_fake_stream()
        compiled = b12x_compile(
            kernel_obj,
            *fake_ptrs,
            Float32(1.0),
            Float32(1.0e-6),
            Int32(1),
            cu_stream,
            compile_spec=spec,
        )

    carrier = CompiledFusedHadamardQuantNvfp4(
        compiled=compiled,
        compile_spec=spec,
        hidden_size=hidden_size,
        block_size=block_size,
        dtype=dtype,
        apply_rms_norm=apply_rms_norm,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        has_weight=has_weight,
        weight_is_fp32=weight_is_fp32,
        has_signs=has_signs,
        signs_is_fp32=signs_is_fp32,
        signs_per_block=signs_per_block,
        has_global_scale_ptr=has_global_scale_ptr,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    attach_programs(carrier, compiled)
    if is_planning or is_compile_only:
        retain_program_carriers(carrier)
    else:
        load_programs(carrier)
        with _PROGRAM_CACHE_LOCK:
            _PROGRAM_CACHE[cache_key] = carrier
    return carrier


def compile_fused_hadamard_quant_nvfp4(
    *,
    hidden_size: int,
    block_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    apply_rms_norm: bool = False,
    has_residual: bool = False,
    write_residual_out: bool = False,
    has_weight: bool = False,
    weight_is_fp32: bool = False,
    has_signs: bool = False,
    signs_is_fp32: bool = False,
    signs_per_block: bool = False,
    has_global_scale_ptr: bool = False,
    scale_layout: str = "swizzled",
    use_pdl: bool | None = None,
    fast_math: bool = False,
    device: torch.device | str | int | None = None,
) -> CompiledFusedHadamardQuantNvfp4:
    """Compile (or fetch cached) ``FusedHadamardQuantNvfp4Kernel`` carrier."""
    b = _validate_block_size(block_size)
    n = _validate_hidden_size(hidden_size, block_size=b)
    dt = _require_dtype(dtype)
    rms = _require_strict_bool(apply_rms_norm, "apply_rms_norm")
    res = _require_strict_bool(has_residual, "has_residual")
    res_out = _require_strict_bool(write_residual_out, "write_residual_out")
    if res_out and not res:
        raise ValueError("write_residual_out requires has_residual=True")
    w = _require_strict_bool(has_weight, "has_weight")
    if w and not rms:
        raise ValueError("has_weight requires apply_rms_norm=True")
    w32 = _require_strict_bool(weight_is_fp32, "weight_is_fp32") if w else False
    sg = _require_strict_bool(has_signs, "has_signs")
    sg32 = _require_strict_bool(signs_is_fp32, "signs_is_fp32") if sg else False
    sg_blk = _require_strict_bool(signs_per_block, "signs_per_block") if sg else False
    gs_ptr = _require_strict_bool(has_global_scale_ptr, "has_global_scale_ptr")
    layout = _validate_scale_layout(scale_layout)
    fm = _require_strict_bool(fast_math, "fast_math")
    parsed_dev = _parse_cuda_device_for_gating(device) if device is not None else None
    pdl = _resolve_use_pdl(use_pdl, parsed_dev)
    return _compile_device(
        hidden_size=n,
        block_size=b,
        dtype=dt,
        apply_rms_norm=rms,
        has_residual=res,
        write_residual_out=res_out,
        has_weight=w,
        weight_is_fp32=w32,
        has_signs=sg,
        signs_is_fp32=sg32,
        signs_per_block=sg_blk,
        has_global_scale_ptr=gs_ptr,
        scale_layout=layout,
        use_pdl=pdl,
        fast_math=fm,
        device=parsed_dev,
    )


def _check_contiguous_cuda(
    name: str,
    tensor: torch.Tensor,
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
            f"{name} dtype must be one of {allowed_dtypes}, got {tensor.dtype}"
        )
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.numel() > 0 and tensor.data_ptr() % tensor.element_size() != 0:
        raise ValueError(f"{name} base pointer must be element-aligned")


def _validate_swizzled_scale_tensor(
    out_sf: torch.Tensor, *, num_rows: int, hidden_size: int
) -> None:
    expected_2d = nvfp4_scale_shape(num_rows, hidden_size, scale_layout="swizzled")
    expected_nbytes = expected_2d[0] * expected_2d[1]
    if tuple(out_sf.shape) == expected_2d:
        if not out_sf.is_contiguous():
            raise ValueError("2-D swizzled out_sf must be contiguous")
        return
    if out_sf.ndim == 1 and int(out_sf.numel()) == expected_nbytes:
        if not out_sf.is_contiguous():
            raise ValueError("1-D swizzled out_sf must be contiguous")
        return
    groups = hidden_size // NVFP4_BLOCK_SIZE
    m_tiles = (num_rows + NVFP4_ROW_TILE - 1) // NVFP4_ROW_TILE if num_rows > 0 else 0
    k_tiles = (groups + NVFP4_K_TILE - 1) // NVFP4_K_TILE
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
    signs: torch.Tensor | None,
    global_scale: torch.Tensor | None,
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    if _tensors_overlap(out_q, out_sf):
        raise ValueError("Output out_q must not overlap out_sf")

    all_inputs = (
        ("x", x),
        ("residual", residual),
        ("weight", weight),
        ("signs", signs),
        ("global_scale", global_scale),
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
            ("signs", signs),
            ("global_scale", global_scale),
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


def fused_hadamard_quant_nvfp4(
    x: torch.Tensor,
    *,
    block_size: int = 64,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    apply_rms_norm: bool = False,
    weight: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    global_scale: torch.Tensor | float | None = None,
    eps: float = 1.0e-6,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.uint8,
    scale_layout: str = "swizzled",
    scale_dtype: torch.dtype = torch.float8_e4m3fn,
    use_pdl: bool | None = None,
    fast_math: bool = False,
    stream: cuda.CUstream | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run single-launch fused Walsh-Hadamard (+ optional RMSNorm) -> NVFP4 on SM120.

    Returns ``(out_q, out_sf)``. When ``residual_out`` is supplied, the pre-norm
    sum ``x + residual`` is written into ``residual_out`` in-place.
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
    b = _validate_block_size(block_size)
    num_rows = int(x.shape[0])
    if num_rows > _MAX_I32:
        raise ValueError(f"num_rows ({num_rows}) exceeds int32 limit {_MAX_I32}")
    hidden_size = _validate_hidden_size(int(x.shape[1]), block_size=b)
    rms = _require_strict_bool(apply_rms_norm, "apply_rms_norm")
    eps_f = _validate_eps(eps)
    layout = _validate_scale_layout(scale_layout)
    if out_dtype not in SUPPORTED_OUT_DTYPES:
        raise TypeError(
            f"out_dtype must be one of {SUPPORTED_OUT_DTYPES}, got {out_dtype!r}"
        )
    if scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise TypeError(
            f"scale_dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {scale_dtype!r}"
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

    packed_cols = nvfp4_packed_cols(hidden_size)
    if out_q is None:
        out_q = torch.empty((num_rows, packed_cols), dtype=out_dtype, device=device)
    else:
        _check_contiguous_cuda(
            "out_q",
            out_q,
            device=device,
            expected_shape=(num_rows, packed_cols),
            allowed_dtypes=SUPPORTED_OUT_DTYPES,
        )

    if out_sf is None:
        sf_shape = nvfp4_scale_shape(num_rows, hidden_size, scale_layout=layout)
        out_sf = torch.empty(sf_shape, dtype=scale_dtype, device=device)
    else:
        if not isinstance(out_sf, torch.Tensor):
            raise TypeError(
                f"out_sf must be a torch.Tensor, got {type(out_sf).__name__}"
            )
        if out_sf.device != device:
            raise ValueError(f"out_sf must be on {device}, got {out_sf.device}")
        if out_sf.dtype not in SUPPORTED_SCALE_DTYPES:
            raise TypeError(
                f"out_sf dtype must be one of {SUPPORTED_SCALE_DTYPES}, got {out_sf.dtype}"
            )
        if layout == "linear":
            expected_sf_shape = nvfp4_scale_shape(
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
    if has_weight and not rms:
        raise ValueError("weight requires apply_rms_norm=True")
    if weight is not None:
        _check_contiguous_cuda(
            "weight",
            weight,
            device=device,
            expected_shape=(hidden_size,),
            allowed_dtypes=param_dtypes,
        )

    has_signs = signs is not None
    signs_per_block = False
    if signs is not None:
        if not isinstance(signs, torch.Tensor):
            raise TypeError(f"signs must be a torch.Tensor, got {type(signs).__name__}")
        if signs.device != device:
            raise ValueError(f"signs must be on {device}, got {signs.device}")
        if signs.dtype not in param_dtypes:
            raise TypeError(
                f"signs dtype must be one of {param_dtypes}, got {signs.dtype}"
            )
        if not signs.is_contiguous():
            raise ValueError("signs must be contiguous")
        if tuple(signs.shape) == (hidden_size,):
            signs_per_block = False
        elif tuple(signs.shape) == (b,):
            signs_per_block = True
        else:
            raise ValueError(
                f"signs must have shape ({hidden_size},) or ({b},), got {tuple(signs.shape)}"
            )
        if signs.numel() > 0 and signs.data_ptr() % signs.element_size() != 0:
            raise ValueError("signs base pointer must be element-aligned")

    gs_tensor: torch.Tensor | None = None
    gs_scalar = 1.0
    if global_scale is None:
        gs_scalar = 1.0
    elif isinstance(global_scale, torch.Tensor):
        if global_scale.device != device:
            raise ValueError(
                f"global_scale must be on {device}, got {global_scale.device}"
            )
        if global_scale.dtype is not torch.float32:
            raise TypeError(
                f"global_scale tensor must have dtype torch.float32, got {global_scale.dtype}"
            )
        if global_scale.ndim > 1 or int(global_scale.numel()) != 1:
            raise ValueError(
                f"global_scale tensor must be 0-D or 1-D with 1 element, "
                f"got shape {tuple(global_scale.shape)}"
            )
        if not global_scale.is_contiguous():
            raise ValueError("global_scale tensor must be contiguous")
        if global_scale.data_ptr() % 4 != 0:
            raise ValueError("global_scale tensor must be 4-byte aligned")
        gs_tensor = global_scale
    else:
        gs_scalar = _validate_global_scale_float(global_scale)

    _check_aliasing(
        x=x,
        residual=residual,
        residual_out=residual_out,
        weight=weight,
        signs=signs,
        global_scale=gs_tensor,
        out_q=out_q,
        out_sf=out_sf,
    )

    if num_rows == 0:
        return out_q, out_sf

    weight_is_fp32 = bool(weight is not None and weight.dtype is torch.float32)
    signs_is_fp32 = bool(signs is not None and signs.dtype is torch.float32)
    has_gs_ptr = gs_tensor is not None

    carrier = _compile_device(
        hidden_size=hidden_size,
        block_size=b,
        dtype=dtype,
        apply_rms_norm=rms,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        has_weight=has_weight,
        weight_is_fp32=weight_is_fp32,
        has_signs=has_signs,
        signs_is_fp32=signs_is_fp32,
        signs_per_block=signs_per_block,
        has_global_scale_ptr=has_gs_ptr,
        scale_layout=layout,
        use_pdl=pdl,
        fast_math=fm,
        device=norm_device,
    )

    if planning() or compile_only_launches_enabled():
        return out_q, out_sf

    x_ty = BFloat16 if dtype is torch.bfloat16 else Float16
    w_ty = Float32 if weight_is_fp32 else x_ty
    s_ty = Float32 if signs_is_fp32 else x_ty
    x_addr = x.data_ptr()

    x_ptr = make_ptr(x_ty, x_addr, cutlass.AddressSpace.gmem, assumed_align=2)
    res_ptr = make_ptr(
        x_ty,
        residual.data_ptr() if residual is not None else x_addr,
        cutlass.AddressSpace.gmem,
        assumed_align=2,
    )
    res_out_ptr = make_ptr(
        x_ty,
        residual_out.data_ptr() if residual_out is not None else x_addr,
        cutlass.AddressSpace.gmem,
        assumed_align=2,
    )
    w_ptr = make_ptr(
        w_ty,
        weight.data_ptr() if weight is not None else 0,
        cutlass.AddressSpace.gmem,
        assumed_align=4 if weight_is_fp32 else 2,
    )
    signs_ptr = make_ptr(
        s_ty,
        signs.data_ptr() if signs is not None else 0,
        cutlass.AddressSpace.gmem,
        assumed_align=4 if signs_is_fp32 else 2,
    )
    gs_ptr = make_ptr(
        Float32,
        gs_tensor.data_ptr() if gs_tensor is not None else 0,
        cutlass.AddressSpace.gmem,
        assumed_align=4,
    )
    q_ptr = make_ptr(
        Uint8, out_q.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=1
    )
    sf_ptr = make_ptr(
        Uint8, out_sf.data_ptr(), cutlass.AddressSpace.gmem, assumed_align=1
    )

    with torch.cuda.device(device_ordinal):
        cu_stream = current_cuda_stream() if stream is None else stream
        carrier(
            x_ptr,
            res_ptr,
            res_out_ptr,
            w_ptr,
            signs_ptr,
            gs_ptr,
            q_ptr,
            sf_ptr,
            Float32(gs_scalar),
            Float32(eps_f),
            Int32(num_rows),
            cu_stream,
        )
    return out_q, out_sf


def clear_caches() -> None:
    """Clear the module-local compiled kernel cache."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


__all__ = [
    "CompiledFusedHadamardQuantNvfp4",
    "FUSED_HADAMARD_QUANT_NVFP4_COMPILE_ID",
    "FUSED_HADAMARD_QUANT_NVFP4_COMPILE_VERSION",
    "FusedHadamardQuantNvfp4Kernel",
    "MAX_HIDDEN_SIZE",
    "NVFP4_BLOCK_SIZE",
    "NVFP4_K_TILE",
    "NVFP4_ROW_TILE",
    "SUPPORTED_BLOCK_SIZES",
    "SUPPORTED_DTYPES",
    "SUPPORTED_OUT_DTYPES",
    "SUPPORTED_SCALE_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "clear_caches",
    "compile_fused_hadamard_quant_nvfp4",
    "fused_hadamard_quant_nvfp4",
    "is_supported",
    "nvfp4_packed_cols",
    "nvfp4_scale_nbytes",
    "nvfp4_scale_shape",
]
