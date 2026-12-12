# Copyright (c) 2026 by the b12x authors.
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

"""Single-launch SM120 CuTe-DSL 2x2 DiT latent patchify and unpatchify kernel.

Supports forward ``patchify`` (``[B, C, H, W] -> [B, (H/2)*(W/2), C*4]``) and
inverse ``unpatchify`` (``[B, (H/2)*(W/2), C*4] -> [B, C, H, W]``) with
standard Diffusers/FLUX ``chw_2x2`` (``[C, 2, 2]``) and ``hwc_2x2``
(``[2, 2, C]``) patch feature orders, BF16/FP16/FP32 inputs and outputs,
optional fused FP32 scalar or per-channel ``FP32[C]`` affine unscale/shift
(``y = x * scale + shift``), bitwise-exact raw-bit passthrough when both
``scale`` and ``shift`` are ``None`` and ``in_dtype == out_dtype``, dynamic
runtime ``(B, H, W)`` grid sizing, vectorized 128-bit/64-bit global memory
transactions through a bank-conflict-free shared-memory tile transpose with
exact unaligned scalar fallbacks, and SM120 Programmatic Dependent Launch
(PDL) wait/release ordering.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
import re
from threading import RLock
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T as _MLIR_T, dsl_user_op
import torch

from b12x._lib.compile_plan import (
    attach_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_cute,
    run_compiled,
)
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import f16x2_to_f32x2, pack_f32x2_to_f16x2
from b12x._lib.intrinsics.math import cvt_f32_to_bf16_bits
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u16,
    ld_global_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_SmemAllocator = getattr(
    getattr(cutlass, "memory", None),
    "SmemAllocator",
    cutlass.utils.SmemAllocator,
)

SUPPORTED_MODES: tuple[str, ...] = ("patchify", "unpatchify")
SUPPORTED_PATCH_LAYOUTS: tuple[str, ...] = ("chw_2x2", "hwc_2x2")
SUPPORTED_AFFINE_MODES: tuple[str, ...] = ("none", "scalar", "channel")
SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
)

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}
_DTYPE_TO_CUTLASS: dict[torch.dtype, Any] = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
}
_DTYPE_TO_BYTES: dict[torch.dtype, int] = {
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float32: 4,
}

_KERNEL_ID = "sequence.fused_latent_patchify_unpatchify"
_KERNEL_SPEC_VERSION = 1
_SPEC_KEY_LABELS: tuple[str, ...] = (
    "channels",
    "mode",
    "patch_layout",
    "in_dtype",
    "out_dtype",
    "affine_mode",
    "use_pdl",
    "fast_math",
)

# Signed int8 DeviceIndex cap in PyTorch prevents wraparound on "cuda:128"/"cuda:256".
_MAX_CUDA_DEVICE_ORDINAL = 128
_CUDA_DEVICE_STR_RE = re.compile(r"^cuda(?::(0|[1-9][0-9]{0,2}))?\Z")

_TILE_WP = 16
_TILE_C = 16
_BLOCK_THREADS = 128

_PROGRAM_CACHE: dict[tuple[object, ...], _CompiledPatchifyProgram] = {}
_PROGRAM_CACHE_LOCK = RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


# =============================================================================
# PTX Intrinsics for Scalar Bit-Exact Conversion and Affine Math
# =============================================================================


@dsl_user_op
def _affine_exact_f32(
    x: Float32, scale: Float32, shift: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute (x * scale) + shift with separate IEEE round-to-nearest ops."""
    return Float32(
        llvm.inline_asm(
            _MLIR_T.f32(),
            [
                Float32(x).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
                Float32(shift).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .f32 p; mul.rn.f32 p, $1, $2; add.rn.f32 $0, p, $3; }",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _affine_fma_f32(
    x: Float32, scale: Float32, shift: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute fma.rn.f32(x, scale, shift) in one instruction (fast_math=True)."""
    return Float32(
        llvm.inline_asm(
            _MLIR_T.f32(),
            [
                Float32(x).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
                Float32(shift).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _pack_u16_pair(lo: Uint32, hi: Uint32) -> Uint32:
    return (lo & Uint32(0xFFFF)) | ((hi & Uint32(0xFFFF)) << Uint32(16))


# =============================================================================
# Strict Validation Helpers
# =============================================================================


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_static_args(
    *,
    channels: Any,
    mode: Any,
    patch_layout: Any,
    in_dtype: Any,
    out_dtype: Any,
    affine_mode: Any,
    use_pdl: Any,
    fast_math: Any,
) -> tuple[int, str, str, torch.dtype, torch.dtype, str, bool, bool]:
    c = _require_strict_int(channels, "channels", min_value=1)
    if c > (1 << 31) - _TILE_C:
        raise ValueError("channel tile exceeds the signed int32 launch ABI")
    if type(mode) is not str or mode not in SUPPORTED_MODES:
        raise ValueError(f"mode must be one of {SUPPORTED_MODES}, got {mode!r}")
    if type(patch_layout) is not str or patch_layout not in SUPPORTED_PATCH_LAYOUTS:
        raise ValueError(
            f"patch_layout must be one of {SUPPORTED_PATCH_LAYOUTS}, got {patch_layout!r}"
        )
    if in_dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"in_dtype must be one of {SUPPORTED_DTYPES}, got {in_dtype!r}")
    resolved_out_dtype = in_dtype if out_dtype is None else out_dtype
    if resolved_out_dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"out_dtype must be one of {SUPPORTED_DTYPES}, got {resolved_out_dtype!r}"
        )
    if type(affine_mode) is not str or affine_mode not in SUPPORTED_AFFINE_MODES:
        raise ValueError(
            f"affine_mode must be one of {SUPPORTED_AFFINE_MODES}, got {affine_mode!r}"
        )
    pdl = _require_strict_bool(use_pdl, "use_pdl")
    fm = _require_strict_bool(fast_math, "fast_math")
    return c, mode, patch_layout, in_dtype, resolved_out_dtype, affine_mode, pdl, fm


def _parse_cuda_device_spec(device: Any) -> tuple[bool, int | None]:
    """Parse a CUDA device specifier without invoking torch.device wraparound.

    Returns ``(valid, ordinal_or_none)``. Rejects booleans, non-CUDA devices,
    leading-zero / trailing-newline / oversized strings, and ordinals outside
    ``[0, _MAX_CUDA_DEVICE_ORDINAL)``.
    """
    if device is None:
        return True, None
    if isinstance(device, bool):
        return False, None
    if type(device) is int:
        if 0 <= device < _MAX_CUDA_DEVICE_ORDINAL:
            return True, device
        return False, None
    if isinstance(device, str):
        match = _CUDA_DEVICE_STR_RE.match(device)
        if match is None:
            return False, None
        ordinal_text = match.group(1)
        if ordinal_text is None:
            return True, None
        ordinal = int(ordinal_text)
        if 0 <= ordinal < _MAX_CUDA_DEVICE_ORDINAL:
            return True, ordinal
        return False, None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False, None
        idx = device.index
        if idx is None:
            return True, None
        if type(idx) is int and 0 <= idx < _MAX_CUDA_DEVICE_ORDINAL:
            return True, idx
        return False, None
    return False, None


def is_supported(device: int | str | torch.device | None = None) -> bool:
    """Return True when SM12x Blackwell and CuTe-DSL support this kernel on ``device``.

    Delegates valid CUDA devices to ``b12x._lib.gating.default_is_supported``
    while cleanly rejecting booleans, malformed device strings, wrapped or
    out-of-range ordinals, and non-CUDA devices by returning ``False`` without
    raising.
    """
    valid, ordinal = _parse_cuda_device_spec(device)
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
            target: torch.device | None = torch.device("cuda", ordinal)
        elif device is None:
            target = None
        else:
            target = torch.device("cuda")
        return bool(default_is_supported(target))
    except Exception:
        return False


def _resolve_cuda_device_index(device: int | str | torch.device | None) -> int:
    valid, ordinal = _parse_cuda_device_spec(device)
    if not valid:
        raise ValueError(f"invalid CUDA device specifier: {device!r}")
    if ordinal is not None:
        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            if ordinal >= count:
                raise ValueError(
                    f"CUDA device ordinal {ordinal} out of range for {count} visible device(s)"
                )
        return ordinal
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    """Return inclusive-exclusive ``[start, end)`` device byte span of a tensor."""
    if tensor.numel() == 0:
        return 0, 0
    base = int(tensor.data_ptr())
    elem = int(tensor.element_size())
    if tensor.is_contiguous():
        return base, base + int(tensor.numel()) * elem
    min_off = 0
    max_off = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if size > 1:
            delta = (int(size) - 1) * int(stride)
            if delta >= 0:
                max_off += delta
            else:
                min_off += delta
    return base + min_off * elem, base + (max_off + 1) * elem


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _tensor_byte_span(a)
    b_start, b_end = _tensor_byte_span(b)
    return a_start < b_end and b_start < a_end


def _parse_affine_args(
    scale: float | int | torch.Tensor | None,
    shift: float | int | torch.Tensor | None,
    *,
    channels: int,
    device: torch.device,
) -> tuple[
    str,
    torch.Tensor | None,
    torch.Tensor | None,
    float,
    float,
]:
    """Validate and classify ``scale`` and ``shift`` into an affine mode."""
    scale_tensor: torch.Tensor | None = None
    shift_tensor: torch.Tensor | None = None
    scale_val = 1.0
    shift_val = 0.0
    has_scalar = False

    for name, value in (("scale", scale), ("shift", shift)):
        if value is None:
            continue
        if isinstance(value, bool):
            raise TypeError(f"{name} must not be a bool")
        if isinstance(value, torch.Tensor):
            if value.dtype != torch.float32:
                raise ValueError(
                    f"per-channel {name} tensor must have dtype torch.float32, got {value.dtype}"
                )
            if value.ndim != 1 or int(value.shape[0]) != channels:
                raise ValueError(
                    f"per-channel {name} tensor must have shape ({channels},), got {tuple(value.shape)}"
                )
            if not value.is_contiguous():
                raise ValueError(f"per-channel {name} tensor must be contiguous")
            if value.device != device:
                raise ValueError(
                    f"per-channel {name} tensor device {value.device} must match input device {device}"
                )
            if name == "scale":
                scale_tensor = value
            else:
                shift_tensor = value
        elif isinstance(value, (int, float)):
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"scalar {name} must be finite, got {value!r}")
            has_scalar = True
            if name == "scale":
                scale_val = fval
            else:
                shift_val = fval
        else:
            raise TypeError(
                f"{name} must be None, finite float/int, or contiguous FP32[{channels}] tensor, "
                f"got {type(value).__name__}"
            )

    if scale_tensor is not None or shift_tensor is not None:
        return "channel", scale_tensor, shift_tensor, scale_val, shift_val
    if has_scalar:
        return "scalar", None, None, scale_val, shift_val
    return "none", None, None, 1.0, 0.0


# =============================================================================
# SM120 CuTe-DSL Kernel
# =============================================================================


class FusedLatentPatchifyUnpatchifyKernel:
    """Single-launch SM120 vectorized 2x2 DiT latent patchify/unpatchify kernel.

    Processes ``(TILE_WP=16, TILE_C=16)`` spatial-channel tiles (1024 elements)
    per 128-thread CTA through a bank-conflict-free shared-memory transpose
    staging buffer. Dynamic ``(B, H, W)`` dimensions flow purely at runtime
    through 1D ``grid_x``, yielding a single compiled binary across arbitrary
    batch sizes and even spatial resolutions for a fixed
    ``(channels, mode, patch_layout, in_dtype, out_dtype, affine_mode, use_pdl, fast_math)``.
    """

    def __init__(
        self,
        *,
        channels: int,
        mode: str = "patchify",
        patch_layout: str = "chw_2x2",
        in_dtype: torch.dtype = torch.bfloat16,
        out_dtype: torch.dtype | None = None,
        affine_mode: str = "none",
        use_pdl: bool = True,
        fast_math: bool = False,
    ) -> None:
        (
            c,
            mode_s,
            layout_s,
            in_dt,
            out_dt,
            aff_s,
            pdl,
            fm,
        ) = _validate_static_args(
            channels=channels,
            mode=mode,
            patch_layout=patch_layout,
            in_dtype=in_dtype,
            out_dtype=out_dtype,
            affine_mode=affine_mode,
            use_pdl=use_pdl,
            fast_math=fast_math,
        )
        self.channels = c
        self.mode = mode_s
        self.patch_layout = layout_s
        self.in_dtype = in_dt
        self.out_dtype = out_dt
        self.in_dtype_name = _DTYPE_TO_NAME[in_dt]
        self.out_dtype_name = _DTYPE_TO_NAME[out_dt]
        self.in_elem_bytes = _DTYPE_TO_BYTES[in_dt]
        self.out_elem_bytes = _DTYPE_TO_BYTES[out_dt]
        self.affine_mode = aff_s
        self.use_pdl = pdl
        self.fast_math = fm
        self.passthrough = (aff_s == "none") and (in_dt == out_dt)

        self.tile_wp = _TILE_WP
        self.tile_c = _TILE_C
        self.threads = _BLOCK_THREADS
        self.num_c_tiles = (self.channels + self.tile_c - 1) // self.tile_c

        # In patchify, affine + dtype conversion runs on img load -> SMEM stores out_dtype.
        # In unpatchify, raw in_dtype loads into SMEM -> affine + conversion runs on img store.
        self.smem_elem_bytes = (
            self.out_elem_bytes if self.mode == "patchify" else self.in_elem_bytes
        )
        # Coprime bank stride: 66*2B = 33*4B for 16-bit SMEM; 65*4B for 32-bit SMEM.
        self.smem_stride_pw = 66 if self.smem_elem_bytes == 2 else 65
        self.smem_elems = self.tile_wp * self.smem_stride_pw

    @cute.jit
    def _transform_elem(
        self,
        raw_bits: Uint32,
        scale_c: Float32,
        shift_c: Float32,
    ) -> Uint32:
        if cutlass.const_expr(self.passthrough):
            return raw_bits
        if cutlass.const_expr(self.in_dtype_name == "bfloat16"):
            val = u32_as_f32(raw_bits << Uint32(16))
        elif cutlass.const_expr(self.in_dtype_name == "float16"):
            val, _ = f16x2_to_f32x2(raw_bits)
        else:
            val = u32_as_f32(raw_bits)

        if cutlass.const_expr(self.affine_mode != "none"):
            if cutlass.const_expr(self.fast_math):
                val = _affine_fma_f32(val, scale_c, shift_c)
            else:
                val = _affine_exact_f32(val, scale_c, shift_c)

        if cutlass.const_expr(self.out_dtype_name == "bfloat16"):
            return cvt_f32_to_bf16_bits(val)
        elif cutlass.const_expr(self.out_dtype_name == "float16"):
            return pack_f32x2_to_f16x2(val, Float32(0.0)) & Uint32(0xFFFF)
        else:
            return f32_to_raw_bits(val)

    @cute.jit
    def _smem_store_elem(self, smem: cute.Tensor, idx: Int32, val: Uint32) -> None:
        if cutlass.const_expr(self.smem_elem_bytes == 2):
            smem[idx] = Uint16(val & Uint32(0xFFFF))
        else:
            smem[idx] = val

    @cute.jit
    def _smem_load_elem(self, smem: cute.Tensor, idx: Int32) -> Uint32:
        return Uint32(smem[idx])

    @cute.jit
    def _smem_index(self, pw_l: Int32, c_l: Int32, r: Int32, s: Int32) -> Int32:
        if cutlass.const_expr(self.patch_layout == "chw_2x2"):
            return pw_l * Int32(self.smem_stride_pw) + c_l * Int32(4) + r * Int32(2) + s
        else:
            return (
                pw_l * Int32(self.smem_stride_pw)
                + (r * Int32(2) + s) * Int32(self.tile_c)
                + c_l
            )

    @cute.jit
    def _load_img_pair_u32(self, addr: Int64) -> tuple[Uint32, Uint32]:
        """Load 2 contiguous elements along W using the widest safe aligned load."""
        e0 = Uint32(0)
        e1 = Uint32(0)
        if cutlass.const_expr(self.in_elem_bytes == 4):
            if (addr & Int64(7)) == Int64(0):
                e0, e1 = ld_global_v2_u32(addr)
            else:
                e0 = ld_global_u32(addr)
                e1 = ld_global_u32(addr + Int64(4))
        else:
            if (addr & Int64(3)) == Int64(0):
                word = ld_global_u32(addr)
                e0 = word & Uint32(0xFFFF)
                e1 = word >> Uint32(16)
            else:
                e0 = Uint32(ld_global_u16(addr))
                e1 = Uint32(ld_global_u16(addr + Int64(2)))
        return e0, e1

    @cute.jit
    def _store_img_pair_u32(self, addr: Int64, e0: Uint32, e1: Uint32) -> None:
        """Store 2 contiguous elements along W using the widest safe aligned store."""
        if cutlass.const_expr(self.out_elem_bytes == 4):
            if (addr & Int64(7)) == Int64(0):
                st_global_v2_u32(addr, e0, e1)
            else:
                st_global_u32(addr, e0)
                st_global_u32(addr + Int64(4), e1)
        else:
            if (addr & Int64(3)) == Int64(0):
                st_global_u32(addr, _pack_u16_pair(e0, e1))
            else:
                st_global_u16(addr, e0)
                st_global_u16(addr + Int64(2), e1)

    @cute.jit
    def _load_channel_affine(
        self,
        c: Int32,
        scale_base: Int64,
        shift_base: Int64,
        scale_val: Float32,
        shift_val: Float32,
        use_scale_ptr: Int32,
        use_shift_ptr: Int32,
    ) -> tuple[Float32, Float32]:
        s_c = scale_val
        b_c = shift_val
        if cutlass.const_expr(self.affine_mode == "channel"):
            if use_scale_ptr != Int32(0):
                s_c = ld_global_f32(scale_base + Int64(c) * Int64(4))
            if use_shift_ptr != Int32(0):
                b_c = ld_global_f32(shift_base + Int64(c) * Int64(4))
        return s_c, b_c

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        shift_ptr: cute.Pointer,
        scale_val: Float32,
        shift_val: Float32,
        use_scale_ptr: Int32,
        use_shift_ptr: Int32,
        batch_size: Int32,
        height_patches: Int32,
        width_patches: Int32,
        stream: cuda.CUstream,
    ) -> None:
        num_wp_tiles = (width_patches + Int32(self.tile_wp - 1)) // Int32(self.tile_wp)
        grid_x = batch_size * height_patches * num_wp_tiles * Int32(self.num_c_tiles)
        self.kernel(
            x_ptr,
            out_ptr,
            scale_ptr,
            shift_ptr,
            scale_val,
            shift_val,
            use_scale_ptr,
            use_shift_ptr,
            height_patches,
            width_patches,
            num_wp_tiles,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        shift_ptr: cute.Pointer,
        scale_val: Float32,
        shift_val: Float32,
        use_scale_ptr: Int32,
        use_shift_ptr: Int32,
        height_patches: Int32,
        width_patches: Int32,
        num_wp_tiles: Int32,
    ) -> None:
        bid_u, _, _ = cute.arch.block_idx()
        tid_u, _, _ = cute.arch.thread_idx()
        bid = Int32(bid_u)
        tid = Int32(tid_u)

        # Decode 1D dynamic grid_x -> (b, ph, wp_tile, c_tile).
        c_tile = bid % Int32(self.num_c_tiles)
        tmp0 = bid // Int32(self.num_c_tiles)
        wp_tile = tmp0 % num_wp_tiles
        tmp1 = tmp0 // num_wp_tiles
        ph = tmp1 % height_patches
        b = tmp1 // height_patches

        c_base = c_tile * Int32(self.tile_c)
        pw_base = wp_tile * Int32(self.tile_wp)
        full_wp_tile = (pw_base + Int32(self.tile_wp)) <= width_patches

        b_i64 = Int64(b)
        ph_i64 = Int64(ph)
        hp_i64 = Int64(height_patches)
        wp_i64 = Int64(width_patches)
        h_i64 = hp_i64 * Int64(2)
        w_i64 = wp_i64 * Int64(2)
        np_i64 = hp_i64 * wp_i64
        c_total_i64 = Int64(self.channels)

        x_base = Int64(x_ptr.toint())
        out_base = Int64(out_ptr.toint())
        scale_base = Int64(scale_ptr.toint())
        shift_base = Int64(shift_ptr.toint())

        allocator = _SmemAllocator()
        if cutlass.const_expr(self.smem_elem_bytes == 2):
            smem = allocator.allocate_tensor(
                element_type=Uint16,
                layout=cute.make_layout((self.smem_elems,)),
                byte_alignment=16,
            )
        else:
            smem = allocator.allocate_tensor(
                element_type=Uint32,
                layout=cute.make_layout((self.smem_elems,)),
                byte_alignment=16,
            )

        # PDL wait strictly precedes every dynamic global load and store.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(self.mode == "patchify"):
            # -----------------------------------------------------------------
            # Stage 1 (patchify): IMG [B, C, H, W] -> SMEM (with fused affine)
            # -----------------------------------------------------------------
            w_group = tid & Int32(3)
            r = (tid >> Int32(2)) & Int32(1)
            c_l = tid >> Int32(3)
            c = c_base + c_l

            if c < Int32(self.channels):
                s_c, b_c = self._load_channel_affine(
                    c,
                    scale_base,
                    shift_base,
                    scale_val,
                    shift_val,
                    use_scale_ptr,
                    use_shift_ptr,
                )
                row_idx_i64 = (
                    (b_i64 * c_total_i64 + Int64(c)) * h_i64
                    + ph_i64 * Int64(2)
                    + Int64(r)
                )
                img_row_addr = x_base + row_idx_i64 * w_i64 * Int64(self.in_elem_bytes)
                pw_start = pw_base + w_group * Int32(4)
                chunk_addr = img_row_addr + Int64(pw_start) * Int64(
                    2 * self.in_elem_bytes
                )

                if full_wp_tile and (chunk_addr & Int64(15)) == Int64(0):
                    if cutlass.const_expr(self.in_elem_bytes == 2):
                        v0, v1, v2, v3 = ld_global_v4_u32(chunk_addr)
                        pw_l0 = w_group * Int32(4)
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0, c_l, r, Int32(0)),
                            self._transform_elem(v0 & Uint32(0xFFFF), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0, c_l, r, Int32(1)),
                            self._transform_elem(v0 >> Uint32(16), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(1), c_l, r, Int32(0)),
                            self._transform_elem(v1 & Uint32(0xFFFF), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(1), c_l, r, Int32(1)),
                            self._transform_elem(v1 >> Uint32(16), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(2), c_l, r, Int32(0)),
                            self._transform_elem(v2 & Uint32(0xFFFF), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(2), c_l, r, Int32(1)),
                            self._transform_elem(v2 >> Uint32(16), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(3), c_l, r, Int32(0)),
                            self._transform_elem(v3 & Uint32(0xFFFF), s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(3), c_l, r, Int32(1)),
                            self._transform_elem(v3 >> Uint32(16), s_c, b_c),
                        )
                    else:
                        a0, a1, a2, a3 = ld_global_v4_u32(chunk_addr)
                        b0, b1, b2, b3 = ld_global_v4_u32(chunk_addr + Int64(16))
                        pw_l0 = w_group * Int32(4)
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0, c_l, r, Int32(0)),
                            self._transform_elem(a0, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0, c_l, r, Int32(1)),
                            self._transform_elem(a1, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(1), c_l, r, Int32(0)),
                            self._transform_elem(a2, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(1), c_l, r, Int32(1)),
                            self._transform_elem(a3, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(2), c_l, r, Int32(0)),
                            self._transform_elem(b0, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(2), c_l, r, Int32(1)),
                            self._transform_elem(b1, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(3), c_l, r, Int32(0)),
                            self._transform_elem(b2, s_c, b_c),
                        )
                        self._smem_store_elem(
                            smem,
                            self._smem_index(pw_l0 + Int32(3), c_l, r, Int32(1)),
                            self._transform_elem(b3, s_c, b_c),
                        )
                else:
                    for p in cutlass.range_constexpr(4):
                        pw_l = w_group * Int32(4) + Int32(p)
                        pw = pw_base + pw_l
                        if pw < width_patches:
                            pair_addr = img_row_addr + Int64(pw) * Int64(
                                2 * self.in_elem_bytes
                            )
                            e0, e1 = self._load_img_pair_u32(pair_addr)
                            self._smem_store_elem(
                                smem,
                                self._smem_index(pw_l, c_l, r, Int32(0)),
                                self._transform_elem(e0, s_c, b_c),
                            )
                            self._smem_store_elem(
                                smem,
                                self._smem_index(pw_l, c_l, r, Int32(1)),
                                self._transform_elem(e1, s_c, b_c),
                            )

            cute.arch.sync_threads()

            # -----------------------------------------------------------------
            # Stage 2 (patchify): SMEM -> TOK [B, H_p * W_p, C * 4]
            # -----------------------------------------------------------------
            if cutlass.const_expr(self.patch_layout == "chw_2x2"):
                c_pair = tid & Int32(7)
                pw_l = tid >> Int32(3)
                pw = pw_base + pw_l
                c0 = c_base + c_pair * Int32(2)
                c1 = c0 + Int32(1)
                if pw < width_patches:
                    tok_patch_addr = out_base + (
                        b_i64 * np_i64 + ph_i64 * wp_i64 + Int64(pw)
                    ) * c_total_i64 * Int64(4 * self.out_elem_bytes)
                    dst_addr = tok_patch_addr + Int64(c0) * Int64(
                        4 * self.out_elem_bytes
                    )
                    smem_base = pw_l * Int32(self.smem_stride_pw) + c_pair * Int32(8)
                    if c1 < Int32(self.channels) and (dst_addr & Int64(15)) == Int64(0):
                        e0 = self._smem_load_elem(smem, smem_base + Int32(0))
                        e1 = self._smem_load_elem(smem, smem_base + Int32(1))
                        e2 = self._smem_load_elem(smem, smem_base + Int32(2))
                        e3 = self._smem_load_elem(smem, smem_base + Int32(3))
                        e4 = self._smem_load_elem(smem, smem_base + Int32(4))
                        e5 = self._smem_load_elem(smem, smem_base + Int32(5))
                        e6 = self._smem_load_elem(smem, smem_base + Int32(6))
                        e7 = self._smem_load_elem(smem, smem_base + Int32(7))
                        if cutlass.const_expr(self.out_elem_bytes == 2):
                            st_global_v4_u32(
                                dst_addr,
                                _pack_u16_pair(e0, e1),
                                _pack_u16_pair(e2, e3),
                                _pack_u16_pair(e4, e5),
                                _pack_u16_pair(e6, e7),
                            )
                        else:
                            st_global_v4_u32(dst_addr, e0, e1, e2, e3)
                            st_global_v4_u32(dst_addr + Int64(16), e4, e5, e6, e7)
                    else:
                        for dc in cutlass.range_constexpr(2):
                            c_cur = c0 + Int32(dc)
                            if c_cur < Int32(self.channels):
                                c_dst = tok_patch_addr + Int64(c_cur) * Int64(
                                    4 * self.out_elem_bytes
                                )
                                sb = smem_base + Int32(dc * 4)
                                v0 = self._smem_load_elem(smem, sb + Int32(0))
                                v1 = self._smem_load_elem(smem, sb + Int32(1))
                                v2 = self._smem_load_elem(smem, sb + Int32(2))
                                v3 = self._smem_load_elem(smem, sb + Int32(3))
                                if cutlass.const_expr(self.out_elem_bytes == 4):
                                    if (c_dst & Int64(15)) == Int64(0):
                                        st_global_v4_u32(c_dst, v0, v1, v2, v3)
                                    else:
                                        st_global_u32(c_dst, v0)
                                        st_global_u32(c_dst + Int64(4), v1)
                                        st_global_u32(c_dst + Int64(8), v2)
                                        st_global_u32(c_dst + Int64(12), v3)
                                else:
                                    if (c_dst & Int64(7)) == Int64(0):
                                        st_global_v2_u32(
                                            c_dst,
                                            _pack_u16_pair(v0, v1),
                                            _pack_u16_pair(v2, v3),
                                        )
                                    else:
                                        st_global_u16(c_dst, v0)
                                        st_global_u16(c_dst + Int64(2), v1)
                                        st_global_u16(c_dst + Int64(4), v2)
                                        st_global_u16(c_dst + Int64(6), v3)
            else:
                # hwc_2x2 layout: [B, N_p, 2, 2, C] -> flat feature idx (rs * C + c).
                c_half = tid & Int32(1)
                rs = (tid >> Int32(1)) & Int32(3)
                pw_l = tid >> Int32(3)
                pw = pw_base + pw_l
                c0 = c_base + c_half * Int32(8)
                if pw < width_patches:
                    tok_patch_elems = (
                        (b_i64 * np_i64 + ph_i64 * wp_i64 + Int64(pw))
                        * c_total_i64
                        * Int64(4)
                    )
                    dst_addr = out_base + (
                        tok_patch_elems + Int64(rs) * c_total_i64 + Int64(c0)
                    ) * Int64(self.out_elem_bytes)
                    smem_base = (
                        pw_l * Int32(self.smem_stride_pw)
                        + rs * Int32(self.tile_c)
                        + c_half * Int32(8)
                    )
                    if (c0 + Int32(8)) <= Int32(self.channels) and (
                        dst_addr & Int64(15)
                    ) == Int64(0):
                        e0 = self._smem_load_elem(smem, smem_base + Int32(0))
                        e1 = self._smem_load_elem(smem, smem_base + Int32(1))
                        e2 = self._smem_load_elem(smem, smem_base + Int32(2))
                        e3 = self._smem_load_elem(smem, smem_base + Int32(3))
                        e4 = self._smem_load_elem(smem, smem_base + Int32(4))
                        e5 = self._smem_load_elem(smem, smem_base + Int32(5))
                        e6 = self._smem_load_elem(smem, smem_base + Int32(6))
                        e7 = self._smem_load_elem(smem, smem_base + Int32(7))
                        if cutlass.const_expr(self.out_elem_bytes == 2):
                            st_global_v4_u32(
                                dst_addr,
                                _pack_u16_pair(e0, e1),
                                _pack_u16_pair(e2, e3),
                                _pack_u16_pair(e4, e5),
                                _pack_u16_pair(e6, e7),
                            )
                        else:
                            st_global_v4_u32(dst_addr, e0, e1, e2, e3)
                            st_global_v4_u32(dst_addr + Int64(16), e4, e5, e6, e7)
                    else:
                        for g in cutlass.range_constexpr(2):
                            c_g = c0 + Int32(g * 4)
                            g_addr = dst_addr + Int64(g * 4 * self.out_elem_bytes)
                            g_sb = smem_base + Int32(g * 4)
                            if cutlass.const_expr(self.out_elem_bytes == 2):
                                if (c_g + Int32(4)) <= Int32(self.channels) and (
                                    g_addr & Int64(7)
                                ) == Int64(0):
                                    v0 = self._smem_load_elem(smem, g_sb + Int32(0))
                                    v1 = self._smem_load_elem(smem, g_sb + Int32(1))
                                    v2 = self._smem_load_elem(smem, g_sb + Int32(2))
                                    v3 = self._smem_load_elem(smem, g_sb + Int32(3))
                                    st_global_v2_u32(
                                        g_addr,
                                        _pack_u16_pair(v0, v1),
                                        _pack_u16_pair(v2, v3),
                                    )
                                else:
                                    for k in cutlass.range_constexpr(4):
                                        c_cur = c_g + Int32(k)
                                        if c_cur < Int32(self.channels):
                                            val = self._smem_load_elem(
                                                smem, g_sb + Int32(k)
                                            )
                                            st_global_u16(g_addr + Int64(k * 2), val)
                            else:
                                if (c_g + Int32(4)) <= Int32(self.channels) and (
                                    g_addr & Int64(15)
                                ) == Int64(0):
                                    v0 = self._smem_load_elem(smem, g_sb + Int32(0))
                                    v1 = self._smem_load_elem(smem, g_sb + Int32(1))
                                    v2 = self._smem_load_elem(smem, g_sb + Int32(2))
                                    v3 = self._smem_load_elem(smem, g_sb + Int32(3))
                                    st_global_v4_u32(g_addr, v0, v1, v2, v3)
                                else:
                                    for k in cutlass.range_constexpr(4):
                                        c_cur = c_g + Int32(k)
                                        if c_cur < Int32(self.channels):
                                            val = self._smem_load_elem(
                                                smem, g_sb + Int32(k)
                                            )
                                            st_global_u32(g_addr + Int64(k * 4), val)
        else:
            # -----------------------------------------------------------------
            # Stage 1 (unpatchify): TOK [B, H_p * W_p, C * 4] -> SMEM (raw in_dtype)
            # -----------------------------------------------------------------
            if cutlass.const_expr(self.patch_layout == "chw_2x2"):
                c_pair = tid & Int32(7)
                pw_l = tid >> Int32(3)
                pw = pw_base + pw_l
                c0 = c_base + c_pair * Int32(2)
                c1 = c0 + Int32(1)
                if pw < width_patches:
                    tok_patch_addr = x_base + (
                        b_i64 * np_i64 + ph_i64 * wp_i64 + Int64(pw)
                    ) * c_total_i64 * Int64(4 * self.in_elem_bytes)
                    src_addr = tok_patch_addr + Int64(c0) * Int64(
                        4 * self.in_elem_bytes
                    )
                    smem_base = pw_l * Int32(self.smem_stride_pw) + c_pair * Int32(8)
                    if c1 < Int32(self.channels) and (src_addr & Int64(15)) == Int64(0):
                        if cutlass.const_expr(self.in_elem_bytes == 2):
                            v0, v1, v2, v3 = ld_global_v4_u32(src_addr)
                            self._smem_store_elem(
                                smem, smem_base + Int32(0), v0 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(1), v0 >> Uint32(16)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(2), v1 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(3), v1 >> Uint32(16)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(4), v2 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(5), v2 >> Uint32(16)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(6), v3 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(7), v3 >> Uint32(16)
                            )
                        else:
                            a0, a1, a2, a3 = ld_global_v4_u32(src_addr)
                            b0, b1, b2, b3 = ld_global_v4_u32(src_addr + Int64(16))
                            self._smem_store_elem(smem, smem_base + Int32(0), a0)
                            self._smem_store_elem(smem, smem_base + Int32(1), a1)
                            self._smem_store_elem(smem, smem_base + Int32(2), a2)
                            self._smem_store_elem(smem, smem_base + Int32(3), a3)
                            self._smem_store_elem(smem, smem_base + Int32(4), b0)
                            self._smem_store_elem(smem, smem_base + Int32(5), b1)
                            self._smem_store_elem(smem, smem_base + Int32(6), b2)
                            self._smem_store_elem(smem, smem_base + Int32(7), b3)
                    else:
                        for dc in cutlass.range_constexpr(2):
                            c_cur = c0 + Int32(dc)
                            if c_cur < Int32(self.channels):
                                c_src = tok_patch_addr + Int64(c_cur) * Int64(
                                    4 * self.in_elem_bytes
                                )
                                sb = smem_base + Int32(dc * 4)
                                if cutlass.const_expr(self.in_elem_bytes == 4):
                                    if (c_src & Int64(15)) == Int64(0):
                                        v0, v1, v2, v3 = ld_global_v4_u32(c_src)
                                        self._smem_store_elem(smem, sb + Int32(0), v0)
                                        self._smem_store_elem(smem, sb + Int32(1), v1)
                                        self._smem_store_elem(smem, sb + Int32(2), v2)
                                        self._smem_store_elem(smem, sb + Int32(3), v3)
                                    else:
                                        self._smem_store_elem(
                                            smem, sb + Int32(0), ld_global_u32(c_src)
                                        )
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(1),
                                            ld_global_u32(c_src + Int64(4)),
                                        )
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(2),
                                            ld_global_u32(c_src + Int64(8)),
                                        )
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(3),
                                            ld_global_u32(c_src + Int64(12)),
                                        )
                                else:
                                    if (c_src & Int64(7)) == Int64(0):
                                        w0, w1 = ld_global_v2_u32(c_src)
                                        self._smem_store_elem(
                                            smem, sb + Int32(0), w0 & Uint32(0xFFFF)
                                        )
                                        self._smem_store_elem(
                                            smem, sb + Int32(1), w0 >> Uint32(16)
                                        )
                                        self._smem_store_elem(
                                            smem, sb + Int32(2), w1 & Uint32(0xFFFF)
                                        )
                                        self._smem_store_elem(
                                            smem, sb + Int32(3), w1 >> Uint32(16)
                                        )
                                    else:
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(0),
                                            Uint32(ld_global_u16(c_src)),
                                        )
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(1),
                                            Uint32(ld_global_u16(c_src + Int64(2))),
                                        )
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(2),
                                            Uint32(ld_global_u16(c_src + Int64(4))),
                                        )
                                        self._smem_store_elem(
                                            smem,
                                            sb + Int32(3),
                                            Uint32(ld_global_u16(c_src + Int64(6))),
                                        )
            else:
                # hwc_2x2 layout: [B, N_p, 2, 2, C].
                c_half = tid & Int32(1)
                rs = (tid >> Int32(1)) & Int32(3)
                pw_l = tid >> Int32(3)
                pw = pw_base + pw_l
                c0 = c_base + c_half * Int32(8)
                if pw < width_patches:
                    tok_patch_elems = (
                        (b_i64 * np_i64 + ph_i64 * wp_i64 + Int64(pw))
                        * c_total_i64
                        * Int64(4)
                    )
                    src_addr = x_base + (
                        tok_patch_elems + Int64(rs) * c_total_i64 + Int64(c0)
                    ) * Int64(self.in_elem_bytes)
                    smem_base = (
                        pw_l * Int32(self.smem_stride_pw)
                        + rs * Int32(self.tile_c)
                        + c_half * Int32(8)
                    )
                    if (c0 + Int32(8)) <= Int32(self.channels) and (
                        src_addr & Int64(15)
                    ) == Int64(0):
                        if cutlass.const_expr(self.in_elem_bytes == 2):
                            v0, v1, v2, v3 = ld_global_v4_u32(src_addr)
                            self._smem_store_elem(
                                smem, smem_base + Int32(0), v0 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(1), v0 >> Uint32(16)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(2), v1 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(3), v1 >> Uint32(16)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(4), v2 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(5), v2 >> Uint32(16)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(6), v3 & Uint32(0xFFFF)
                            )
                            self._smem_store_elem(
                                smem, smem_base + Int32(7), v3 >> Uint32(16)
                            )
                        else:
                            a0, a1, a2, a3 = ld_global_v4_u32(src_addr)
                            b0, b1, b2, b3 = ld_global_v4_u32(src_addr + Int64(16))
                            self._smem_store_elem(smem, smem_base + Int32(0), a0)
                            self._smem_store_elem(smem, smem_base + Int32(1), a1)
                            self._smem_store_elem(smem, smem_base + Int32(2), a2)
                            self._smem_store_elem(smem, smem_base + Int32(3), a3)
                            self._smem_store_elem(smem, smem_base + Int32(4), b0)
                            self._smem_store_elem(smem, smem_base + Int32(5), b1)
                            self._smem_store_elem(smem, smem_base + Int32(6), b2)
                            self._smem_store_elem(smem, smem_base + Int32(7), b3)
                    else:
                        for g in cutlass.range_constexpr(2):
                            c_g = c0 + Int32(g * 4)
                            g_addr = src_addr + Int64(g * 4 * self.in_elem_bytes)
                            g_sb = smem_base + Int32(g * 4)
                            if cutlass.const_expr(self.in_elem_bytes == 2):
                                if (c_g + Int32(4)) <= Int32(self.channels) and (
                                    g_addr & Int64(7)
                                ) == Int64(0):
                                    w0, w1 = ld_global_v2_u32(g_addr)
                                    self._smem_store_elem(
                                        smem, g_sb + Int32(0), w0 & Uint32(0xFFFF)
                                    )
                                    self._smem_store_elem(
                                        smem, g_sb + Int32(1), w0 >> Uint32(16)
                                    )
                                    self._smem_store_elem(
                                        smem, g_sb + Int32(2), w1 & Uint32(0xFFFF)
                                    )
                                    self._smem_store_elem(
                                        smem, g_sb + Int32(3), w1 >> Uint32(16)
                                    )
                                else:
                                    for k in cutlass.range_constexpr(4):
                                        c_cur = c_g + Int32(k)
                                        if c_cur < Int32(self.channels):
                                            self._smem_store_elem(
                                                smem,
                                                g_sb + Int32(k),
                                                Uint32(
                                                    ld_global_u16(g_addr + Int64(k * 2))
                                                ),
                                            )
                            else:
                                if (c_g + Int32(4)) <= Int32(self.channels) and (
                                    g_addr & Int64(15)
                                ) == Int64(0):
                                    v0, v1, v2, v3 = ld_global_v4_u32(g_addr)
                                    self._smem_store_elem(smem, g_sb + Int32(0), v0)
                                    self._smem_store_elem(smem, g_sb + Int32(1), v1)
                                    self._smem_store_elem(smem, g_sb + Int32(2), v2)
                                    self._smem_store_elem(smem, g_sb + Int32(3), v3)
                                else:
                                    for k in cutlass.range_constexpr(4):
                                        c_cur = c_g + Int32(k)
                                        if c_cur < Int32(self.channels):
                                            self._smem_store_elem(
                                                smem,
                                                g_sb + Int32(k),
                                                ld_global_u32(g_addr + Int64(k * 4)),
                                            )

            cute.arch.sync_threads()

            # -----------------------------------------------------------------
            # Stage 2 (unpatchify): SMEM -> IMG [B, C, H, W] (with fused affine)
            # -----------------------------------------------------------------
            w_group = tid & Int32(3)
            r = (tid >> Int32(2)) & Int32(1)
            c_l = tid >> Int32(3)
            c = c_base + c_l

            if c < Int32(self.channels):
                s_c, b_c = self._load_channel_affine(
                    c,
                    scale_base,
                    shift_base,
                    scale_val,
                    shift_val,
                    use_scale_ptr,
                    use_shift_ptr,
                )
                row_idx_i64 = (
                    (b_i64 * c_total_i64 + Int64(c)) * h_i64
                    + ph_i64 * Int64(2)
                    + Int64(r)
                )
                img_row_addr = out_base + row_idx_i64 * w_i64 * Int64(
                    self.out_elem_bytes
                )
                pw_start = pw_base + w_group * Int32(4)
                chunk_addr = img_row_addr + Int64(pw_start) * Int64(
                    2 * self.out_elem_bytes
                )

                if full_wp_tile and (chunk_addr & Int64(15)) == Int64(0):
                    pw_l0 = w_group * Int32(4)
                    y0 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0, c_l, r, Int32(0))
                        ),
                        s_c,
                        b_c,
                    )
                    y1 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0, c_l, r, Int32(1))
                        ),
                        s_c,
                        b_c,
                    )
                    y2 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0 + Int32(1), c_l, r, Int32(0))
                        ),
                        s_c,
                        b_c,
                    )
                    y3 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0 + Int32(1), c_l, r, Int32(1))
                        ),
                        s_c,
                        b_c,
                    )
                    y4 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0 + Int32(2), c_l, r, Int32(0))
                        ),
                        s_c,
                        b_c,
                    )
                    y5 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0 + Int32(2), c_l, r, Int32(1))
                        ),
                        s_c,
                        b_c,
                    )
                    y6 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0 + Int32(3), c_l, r, Int32(0))
                        ),
                        s_c,
                        b_c,
                    )
                    y7 = self._transform_elem(
                        self._smem_load_elem(
                            smem, self._smem_index(pw_l0 + Int32(3), c_l, r, Int32(1))
                        ),
                        s_c,
                        b_c,
                    )
                    if cutlass.const_expr(self.out_elem_bytes == 2):
                        st_global_v4_u32(
                            chunk_addr,
                            _pack_u16_pair(y0, y1),
                            _pack_u16_pair(y2, y3),
                            _pack_u16_pair(y4, y5),
                            _pack_u16_pair(y6, y7),
                        )
                    else:
                        st_global_v4_u32(chunk_addr, y0, y1, y2, y3)
                        st_global_v4_u32(chunk_addr + Int64(16), y4, y5, y6, y7)
                else:
                    for p in cutlass.range_constexpr(4):
                        pw_l = w_group * Int32(4) + Int32(p)
                        pw = pw_base + pw_l
                        if pw < width_patches:
                            pair_addr = img_row_addr + Int64(pw) * Int64(
                                2 * self.out_elem_bytes
                            )
                            e0 = self._transform_elem(
                                self._smem_load_elem(
                                    smem, self._smem_index(pw_l, c_l, r, Int32(0))
                                ),
                                s_c,
                                b_c,
                            )
                            e1 = self._transform_elem(
                                self._smem_load_elem(
                                    smem, self._smem_index(pw_l, c_l, r, Int32(1))
                                ),
                                s_c,
                                b_c,
                            )
                            self._store_img_pair_u32(pair_addr, e0, e1)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Compilation Cache & Program Lifecycle
# =============================================================================


@dataclass(frozen=True)
class _CompiledPatchifyProgram:
    compiled: Any
    in_elem_type: Any
    out_elem_type: Any
    in_elem_bytes: int
    out_elem_bytes: int
    channels: int
    mode: str
    patch_layout: str
    affine_mode: str
    use_pdl: bool
    fast_math: bool
    compile_spec: KernelCompileSpec


def _build_compile_spec(
    *,
    channels: int,
    mode: str,
    patch_layout: str,
    in_dtype_name: str,
    out_dtype_name: str,
    affine_mode: str,
    use_pdl: bool,
    fast_math: bool,
) -> tuple[tuple[object, ...], KernelCompileSpec]:
    spec_key: tuple[object, ...] = (
        channels,
        mode,
        patch_layout,
        in_dtype_name,
        out_dtype_name,
        affine_mode,
        use_pdl,
        fast_math,
    )
    spec = KernelCompileSpec.from_key(
        _KERNEL_ID,
        _KERNEL_SPEC_VERSION,
        spec_key,
        labels=_SPEC_KEY_LABELS,
    )
    return spec_key, spec


def _compile_device(
    *,
    channels: int,
    mode: str,
    patch_layout: str,
    in_dtype: torch.dtype,
    out_dtype: torch.dtype,
    affine_mode: str,
    use_pdl: bool,
    fast_math: bool,
    device_index: int,
) -> _CompiledPatchifyProgram:
    in_dtype_name = _DTYPE_TO_NAME[in_dtype]
    out_dtype_name = _DTYPE_TO_NAME[out_dtype]
    spec_key, compile_spec = _build_compile_spec(
        channels=channels,
        mode=mode,
        patch_layout=patch_layout,
        in_dtype_name=in_dtype_name,
        out_dtype_name=out_dtype_name,
        affine_mode=affine_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    cache_key = (device_index, spec_key)
    is_planning = planning()

    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(cache_key)
        if cached is not None:
            for program in program_keys(cached):
                record_program(program, cached.compiled)
            retain_program_carriers(cached)
            return cached

    # Defer kernel object construction to cache misses (and planning requests).
    kernel = FusedLatentPatchifyUnpatchifyKernel(
        channels=channels,
        mode=mode,
        patch_layout=patch_layout,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
        affine_mode=affine_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    in_elem_type = _DTYPE_TO_CUTLASS[in_dtype]
    out_elem_type = _DTYPE_TO_CUTLASS[out_dtype]
    in_elem_bytes = _DTYPE_TO_BYTES[in_dtype]
    out_elem_bytes = _DTYPE_TO_BYTES[out_dtype]

    x_fake = make_ptr(
        in_elem_type, 16, cute.AddressSpace.gmem, assumed_align=in_elem_bytes
    )
    out_fake = make_ptr(
        out_elem_type, 16, cute.AddressSpace.gmem, assumed_align=out_elem_bytes
    )
    scale_fake = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    shift_fake = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)

    cuda_avail = torch.cuda.is_available()
    device_ctx = torch.cuda.device(device_index) if cuda_avail else nullcontext()
    with device_ctx:
        stream = (
            current_cuda_stream() if cuda_avail else cute.runtime.make_fake_stream()
        )
        compiled = compile_cute(
            kernel,
            x_fake,
            out_fake,
            scale_fake,
            shift_fake,
            Float32(1.0),
            Float32(0.0),
            Int32(0),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            stream,
            compile_spec=compile_spec,
        )

    entry = attach_programs(
        _CompiledPatchifyProgram(
            compiled=compiled,
            in_elem_type=in_elem_type,
            out_elem_type=out_elem_type,
            in_elem_bytes=in_elem_bytes,
            out_elem_bytes=out_elem_bytes,
            channels=channels,
            mode=mode,
            patch_layout=patch_layout,
            affine_mode=affine_mode,
            use_pdl=use_pdl,
            fast_math=fast_math,
            compile_spec=compile_spec,
        ),
        compiled,
    )
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            existing = _PROGRAM_CACHE.get(cache_key)
            if existing is None:
                _PROGRAM_CACHE[cache_key] = entry
            else:
                entry = existing
    for program in program_keys(entry):
        record_program(program, entry.compiled)
    retain_program_carriers(entry)
    return entry


def compile_fused_latent_patchify_unpatchify(
    *,
    channels: int,
    mode: str = "patchify",
    patch_layout: str = "chw_2x2",
    in_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype | None = None,
    affine_mode: str = "none",
    use_pdl: bool = True,
    fast_math: bool = False,
    device: int | str | torch.device | None = None,
) -> _CompiledPatchifyProgram:
    """Validate arguments and compile (or fetch cached) SM120 patchify/unpatchify kernel."""
    c, mode_s, layout_s, in_dt, out_dt, aff_s, pdl, fm = _validate_static_args(
        channels=channels,
        mode=mode,
        patch_layout=patch_layout,
        in_dtype=in_dtype,
        out_dtype=out_dtype,
        affine_mode=affine_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    device_index = _resolve_cuda_device_index(device)
    return _compile_device(
        channels=c,
        mode=mode_s,
        patch_layout=layout_s,
        in_dtype=in_dt,
        out_dtype=out_dt,
        affine_mode=aff_s,
        use_pdl=pdl,
        fast_math=fm,
        device_index=device_index,
    )


def clear_caches() -> None:
    """Clear the registered in-memory program cache for this kernel module."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def compiled_cache_size() -> int:
    """Return the current number of cached compiled entries."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


# =============================================================================
# High-Level Runtime Launchers
# =============================================================================


def _launch_compiled(
    program: _CompiledPatchifyProgram,
    *,
    x: torch.Tensor,
    out: torch.Tensor,
    scale_tensor: torch.Tensor | None,
    shift_tensor: torch.Tensor | None,
    scale_val: float,
    shift_val: float,
    batch_size: int,
    height_patches: int,
    width_patches: int,
) -> None:
    tiles = ((width_patches + _TILE_WP - 1) // _TILE_WP) * (
        (program.channels + _TILE_C - 1) // _TILE_C
    )
    if (
        width_patches > (1 << 31) - _TILE_WP
        or batch_size * height_patches * tiles >= 1 << 31
    ):
        raise ValueError("latent patch grid exceeds the signed int32 launch ABI")
    x_ptr = make_ptr(
        program.in_elem_type,
        x.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=program.in_elem_bytes,
    )
    out_ptr = make_ptr(
        program.out_elem_type,
        out.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=program.out_elem_bytes,
    )
    # Unused scale/shift pointers use a 16-byte aligned sentinel address so
    # unaligned 2-byte BF16/FP16 input tensors never trigger Float32 alignment asserts.
    scale_ptr = make_ptr(
        Float32,
        scale_tensor.data_ptr() if scale_tensor is not None else 16,
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    shift_ptr = make_ptr(
        Float32,
        shift_tensor.data_ptr() if shift_tensor is not None else 16,
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    with torch.cuda.device(x.device):
        run_compiled(
            program.compiled,
            (
                x_ptr,
                out_ptr,
                scale_ptr,
                shift_ptr,
                Float32(scale_val),
                Float32(shift_val),
                Int32(1 if scale_tensor is not None else 0),
                Int32(1 if shift_tensor is not None else 0),
                Int32(batch_size),
                Int32(height_patches),
                Int32(width_patches),
                current_cuda_stream(),
            ),
        )


def fused_latent_patchify(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    scale: float | int | torch.Tensor | None = None,
    shift: float | int | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
    use_pdl: bool = True,
    fast_math: bool = False,
) -> torch.Tensor:
    """Fused 2x2 latent patchify: ``[B, C, H, W] -> [B, (H/2)*(W/2), C*4]``."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_cuda:
        raise ValueError(f"x must be a CUDA tensor, got device {x.device}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"x.dtype must be one of {SUPPORTED_DTYPES}, got {x.dtype}")
    if x.ndim != 4:
        raise ValueError(
            f"patchify expects 4D [B, C, H, W] input, got shape {tuple(x.shape)}"
        )
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    batch_size, channels, height, width = (int(d) for d in x.shape)
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            f"height and width must be even for 2x2 patchify, got ({height}, {width})"
        )

    height_patches = height // 2
    width_patches = width // 2
    expected_out_shape = (batch_size, height_patches * width_patches, channels * 4)

    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(out).__name__}")
        if not out.is_cuda or out.device != x.device:
            raise ValueError(
                f"out device {out.device} must match CUDA input device {x.device}"
            )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        if tuple(out.shape) != expected_out_shape:
            raise ValueError(
                f"out shape {tuple(out.shape)} does not match expected {expected_out_shape}"
            )
        if out.dtype not in SUPPORTED_DTYPES:
            raise TypeError(
                f"out.dtype must be one of {SUPPORTED_DTYPES}, got {out.dtype}"
            )
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(
                f"out.dtype {out.dtype} does not match explicit out_dtype {out_dtype}"
            )
        resolved_out_dtype = out.dtype
    else:
        resolved_out_dtype = x.dtype if out_dtype is None else out_dtype

    affine_mode, scale_t, shift_t, scale_val, shift_val = _parse_affine_args(
        scale, shift, channels=channels, device=x.device
    )

    _, _, layout_s, in_dt, out_dt, aff_s, pdl, fm = _validate_static_args(
        channels=channels,
        mode="patchify",
        patch_layout=patch_layout,
        in_dtype=x.dtype,
        out_dtype=resolved_out_dtype,
        affine_mode=affine_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )

    if out is not None:
        if _tensors_overlap(out, x):
            raise ValueError("out must not alias or overlap x in patchify")
        if scale_t is not None and _tensors_overlap(out, scale_t):
            raise ValueError("out must not alias or overlap scale in patchify")
        if shift_t is not None and _tensors_overlap(out, shift_t):
            raise ValueError("out must not alias or overlap shift in patchify")
    else:
        out = torch.empty(expected_out_shape, dtype=out_dt, device=x.device)

    if batch_size == 0 or height_patches == 0 or width_patches == 0:
        return out

    device_index = (
        int(x.device.index)
        if x.device.index is not None
        else int(torch.cuda.current_device())
    )
    program = _compile_device(
        channels=channels,
        mode="patchify",
        patch_layout=layout_s,
        in_dtype=in_dt,
        out_dtype=out_dt,
        affine_mode=aff_s,
        use_pdl=pdl,
        fast_math=fm,
        device_index=device_index,
    )
    _launch_compiled(
        program,
        x=x,
        out=out,
        scale_tensor=scale_t,
        shift_tensor=shift_t,
        scale_val=scale_val,
        shift_val=shift_val,
        batch_size=batch_size,
        height_patches=height_patches,
        width_patches=width_patches,
    )
    return out


def fused_latent_unpatchify(
    x: torch.Tensor,
    *,
    height: int,
    width: int,
    out: torch.Tensor | None = None,
    scale: float | int | torch.Tensor | None = None,
    shift: float | int | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
    use_pdl: bool = True,
    fast_math: bool = False,
) -> torch.Tensor:
    """Fused 2x2 latent unpatchify: ``[B, (H/2)*(W/2), C*4] -> [B, C, H, W]``."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not x.is_cuda:
        raise ValueError(f"x must be a CUDA tensor, got device {x.device}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"x.dtype must be one of {SUPPORTED_DTYPES}, got {x.dtype}")
    if x.ndim != 3:
        raise ValueError(
            f"unpatchify expects 3D [B, N_p, C*4] input, got shape {tuple(x.shape)}"
        )
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    h = _require_strict_int(height, "height", min_value=0)
    w = _require_strict_int(width, "width", min_value=0)
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(
            f"height and width must be even for 2x2 unpatchify, got ({h}, {w})"
        )

    batch_size, num_patches, patch_dim = (int(d) for d in x.shape)
    if patch_dim < 4 or patch_dim % 4 != 0:
        raise ValueError(
            f"unpatchify last dimension must be a positive multiple of 4, got {patch_dim}"
        )
    channels = patch_dim // 4
    height_patches = h // 2
    width_patches = w // 2
    if num_patches != height_patches * width_patches:
        raise ValueError(
            f"input patch count {num_patches} does not match "
            f"(height // 2) * (width // 2) = {height_patches * width_patches}"
        )

    expected_out_shape = (batch_size, channels, h, w)

    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"out must be a torch.Tensor, got {type(out).__name__}")
        if not out.is_cuda or out.device != x.device:
            raise ValueError(
                f"out device {out.device} must match CUDA input device {x.device}"
            )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        if tuple(out.shape) != expected_out_shape:
            raise ValueError(
                f"out shape {tuple(out.shape)} does not match expected {expected_out_shape}"
            )
        if out.dtype not in SUPPORTED_DTYPES:
            raise TypeError(
                f"out.dtype must be one of {SUPPORTED_DTYPES}, got {out.dtype}"
            )
        if out_dtype is not None and out.dtype != out_dtype:
            raise ValueError(
                f"out.dtype {out.dtype} does not match explicit out_dtype {out_dtype}"
            )
        resolved_out_dtype = out.dtype
    else:
        resolved_out_dtype = x.dtype if out_dtype is None else out_dtype

    affine_mode, scale_t, shift_t, scale_val, shift_val = _parse_affine_args(
        scale, shift, channels=channels, device=x.device
    )

    _, _, layout_s, in_dt, out_dt, aff_s, pdl, fm = _validate_static_args(
        channels=channels,
        mode="unpatchify",
        patch_layout=patch_layout,
        in_dtype=x.dtype,
        out_dtype=resolved_out_dtype,
        affine_mode=affine_mode,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )

    if out is not None:
        if _tensors_overlap(out, x):
            raise ValueError("out must not alias or overlap x in unpatchify")
        if scale_t is not None and _tensors_overlap(out, scale_t):
            raise ValueError("out must not alias or overlap scale in unpatchify")
        if shift_t is not None and _tensors_overlap(out, shift_t):
            raise ValueError("out must not alias or overlap shift in unpatchify")
    else:
        out = torch.empty(expected_out_shape, dtype=out_dt, device=x.device)

    if batch_size == 0 or height_patches == 0 or width_patches == 0:
        return out

    device_index = (
        int(x.device.index)
        if x.device.index is not None
        else int(torch.cuda.current_device())
    )
    program = _compile_device(
        channels=channels,
        mode="unpatchify",
        patch_layout=layout_s,
        in_dtype=in_dt,
        out_dtype=out_dt,
        affine_mode=aff_s,
        use_pdl=pdl,
        fast_math=fm,
        device_index=device_index,
    )
    _launch_compiled(
        program,
        x=x,
        out=out,
        scale_tensor=scale_t,
        shift_tensor=shift_t,
        scale_val=scale_val,
        shift_val=shift_val,
        batch_size=batch_size,
        height_patches=height_patches,
        width_patches=width_patches,
    )
    return out


# =============================================================================
# Reference PyTorch Implementations (CPU & CUDA)
# =============================================================================


def fused_latent_patchify_reference(
    x: torch.Tensor,
    *,
    scale: float | int | torch.Tensor | None = None,
    shift: float | int | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference PyTorch implementation of 2x2 latent patchify with optional affine."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"x.dtype must be one of {SUPPORTED_DTYPES}, got {x.dtype}")
    if x.ndim != 4:
        raise ValueError(
            f"patchify expects 4D [B, C, H, W] input, got shape {tuple(x.shape)}"
        )
    if type(patch_layout) is not str or patch_layout not in SUPPORTED_PATCH_LAYOUTS:
        raise ValueError(
            f"patch_layout must be one of {SUPPORTED_PATCH_LAYOUTS}, got {patch_layout!r}"
        )

    batch_size, channels, height, width = (int(d) for d in x.shape)
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            f"height and width must be even for 2x2 patchify, got ({height}, {width})"
        )

    resolved_out_dtype = x.dtype if out_dtype is None else out_dtype
    if resolved_out_dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"out_dtype must be one of {SUPPORTED_DTYPES}, got {resolved_out_dtype!r}"
        )

    affine_mode, scale_t, shift_t, scale_val, shift_val = _parse_affine_args(
        scale, shift, channels=channels, device=x.device
    )

    y = x.contiguous()
    if affine_mode != "none":
        y = y.to(torch.float32)
        s = scale_t.view(1, channels, 1, 1) if scale_t is not None else scale_val
        b = shift_t.view(1, channels, 1, 1) if shift_t is not None else shift_val
        y = y * s + b
        y = y.to(resolved_out_dtype)
    elif resolved_out_dtype != x.dtype:
        y = y.to(torch.float32).to(resolved_out_dtype)

    hp = height // 2
    wp = width // 2
    if patch_layout == "chw_2x2":
        return (
            y.view(batch_size, channels, hp, 2, wp, 2)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch_size, hp * wp, channels * 4)
            .contiguous()
        )
    return (
        y.view(batch_size, channels, hp, 2, wp, 2)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(batch_size, hp * wp, channels * 4)
        .contiguous()
    )


def fused_latent_unpatchify_reference(
    x: torch.Tensor,
    *,
    height: int,
    width: int,
    scale: float | int | torch.Tensor | None = None,
    shift: float | int | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Reference PyTorch implementation of 2x2 latent unpatchify with optional affine."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"x.dtype must be one of {SUPPORTED_DTYPES}, got {x.dtype}")
    if x.ndim != 3:
        raise ValueError(
            f"unpatchify expects 3D [B, N_p, C*4] input, got shape {tuple(x.shape)}"
        )
    if type(patch_layout) is not str or patch_layout not in SUPPORTED_PATCH_LAYOUTS:
        raise ValueError(
            f"patch_layout must be one of {SUPPORTED_PATCH_LAYOUTS}, got {patch_layout!r}"
        )

    h = _require_strict_int(height, "height", min_value=0)
    w = _require_strict_int(width, "width", min_value=0)
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(
            f"height and width must be even for 2x2 unpatchify, got ({h}, {w})"
        )

    batch_size, num_patches, patch_dim = (int(d) for d in x.shape)
    if patch_dim < 4 or patch_dim % 4 != 0:
        raise ValueError(
            f"unpatchify last dimension must be a positive multiple of 4, got {patch_dim}"
        )
    channels = patch_dim // 4
    hp = h // 2
    wp = w // 2
    if num_patches != hp * wp:
        raise ValueError(
            f"input patch count {num_patches} does not match (height // 2) * (width // 2) = {hp * wp}"
        )

    resolved_out_dtype = x.dtype if out_dtype is None else out_dtype
    if resolved_out_dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"out_dtype must be one of {SUPPORTED_DTYPES}, got {resolved_out_dtype!r}"
        )

    affine_mode, scale_t, shift_t, scale_val, shift_val = _parse_affine_args(
        scale, shift, channels=channels, device=x.device
    )

    x_c = x.contiguous()
    if patch_layout == "chw_2x2":
        y = (
            x_c.view(batch_size, hp, wp, channels, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch_size, channels, h, w)
        )
    else:
        y = (
            x_c.view(batch_size, hp, wp, 2, 2, channels)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(batch_size, channels, h, w)
        )

    if affine_mode != "none":
        y = y.to(torch.float32)
        s = scale_t.view(1, channels, 1, 1) if scale_t is not None else scale_val
        b = shift_t.view(1, channels, 1, 1) if shift_t is not None else shift_val
        y = y * s + b
        y = y.to(resolved_out_dtype)
    elif resolved_out_dtype != x.dtype:
        y = y.to(torch.float32).to(resolved_out_dtype)

    return y.contiguous()


__all__ = [
    "FusedLatentPatchifyUnpatchifyKernel",
    "SUPPORTED_AFFINE_MODES",
    "SUPPORTED_DTYPES",
    "SUPPORTED_MODES",
    "SUPPORTED_PATCH_LAYOUTS",
    "clear_caches",
    "compile_fused_latent_patchify_unpatchify",
    "compiled_cache_size",
    "fused_latent_patchify",
    "fused_latent_patchify_reference",
    "fused_latent_unpatchify",
    "fused_latent_unpatchify_reference",
    "is_supported",
]
