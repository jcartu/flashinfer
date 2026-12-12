# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused GroupNorm + optional SiLU + optional residual add.

Targets NCHW ``[B, C, H, W]`` BF16/FP16/FP32 tensors (including Flux and Z-Image
VAE decoder stages such as 128/256/512 channels at 128x128 through 1024x1024
with ``num_groups=32``):

- Dynamic runtime ``grid_x = B * num_groups`` with optional SM120 DSMEM cluster
  reduction across ``cluster_size in (1, 2, 4)`` CTAs per ``(batch, group)``.
  Batch size ``B``, channel count ``C``, group count ``G``, and spatial size
  ``H * W`` are all runtime scalars so a single compiled program serves every
  aligned spatial and batch shape.
- Numerically stable anchor-shifted FP32 Chan parallel Welford reduction across
  ``(C // G) * H * W`` (centering on a group-shared first-element anchor before
  accumulation and normalization to prevent FP32 mean-rounding amplification
  under large DC offsets) with 64-bit element/byte offset arithmetic for large
  spatial tensors.
- Optional pre-norm residual add (``h = x + residual`` in FP32) with optional
  ``residual_out`` writeback, optional per-channel affine ``weight[C]`` /
  ``bias[C]``, optional SiLU epilogue (``apply_silu=True``), ``fast_math=False``
  by default, and built-in SM120 Programmatic Dependent Launch (PDL) wait at
  entry and dependent launch after epilogue stores and ``sync_threads()``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32, const_expr
import torch
import torch.nn.functional as F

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
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.math import div_rn_f32, fmax_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_f32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.dsmem import sm120_dsmem_cluster_feasible
from b12x._lib.utils.pointers import make_ptr

FUSED_GROUP_NORM_SILU_COMPILE_ID = "norm.fused_group_norm_silu"
FUSED_GROUP_NORM_SILU_COMPILE_VERSION = 1
DEFAULT_NUM_GROUPS = 32
DEFAULT_EPS = 1e-6
SUPPORTED_CLUSTER_SIZES = (1, 2, 4)
SUPPORTED_DTYPE_NAMES = ("bfloat16", "float16", "float32")
SUPPORTED_TORCH_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_TORCH_TO_NAME: dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}
_NAME_TO_CUTLASS: dict[str, Any] = {
    "bfloat16": BFloat16,
    "float16": Float16,
    "float32": Float32,
}
_NAME_TO_ELEM_BYTES: dict[str, int] = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
}
_CUDA_STR_RE = re.compile(r"cuda(?::(0|[1-9][0-9]{0,2}))?")
# PyTorch 2.14 wraps CUDA ordinals >= 128 through int8 in torch.device().
_MAX_CUDA_ORDINAL_EXCLUSIVE = 128


def _require_strict_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(value) is not int:
        raise ValueError(
            f"{name} must be an int (bool is not accepted), got {type(value).__name__}: {value!r}"
        )
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_strict_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(
            f"{name} must be a bool, got {type(value).__name__}: {value!r}"
        )
    return value


def _normalize_dtype_name(dtype: str | torch.dtype, name: str = "dtype") -> str:
    if isinstance(dtype, torch.dtype):
        mapped = _TORCH_TO_NAME.get(dtype)
        if mapped is None:
            raise ValueError(
                f"{name} must be one of {SUPPORTED_TORCH_DTYPES}, got {dtype!r}"
            )
        return mapped
    if type(dtype) is str and dtype in SUPPORTED_DTYPE_NAMES:
        return dtype
    raise ValueError(f"{name} must be one of {SUPPORTED_DTYPE_NAMES}, got {dtype!r}")


def _parse_cuda_ordinal(
    device: torch.device | str | int | None,
) -> tuple[bool, int | None]:
    """Parse ``device`` without letting PyTorch wrap out-of-range ordinals.

    Returns ``(is_valid, ordinal_or_none)``. ``ordinal_or_none`` is ``None``
    only when ``device`` is ``None`` or ``"cuda"`` (meaning current device).
    """
    if isinstance(device, bool):
        return False, None
    if device is None:
        return True, None
    if type(device) is int:
        if device < 0 or device >= _MAX_CUDA_ORDINAL_EXCLUSIVE:
            return False, None
        return True, device
    if type(device) is str:
        match = _CUDA_STR_RE.fullmatch(device)
        if match is None:
            return False, None
        idx_text = match.group(1)
        if idx_text is None:
            return True, None
        ordinal = int(idx_text)
        if ordinal < 0 or ordinal >= _MAX_CUDA_ORDINAL_EXCLUSIVE:
            return False, None
        return True, ordinal
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False, None
        if device.index is None:
            return True, None
        ordinal = int(device.index)
        if ordinal < 0 or ordinal >= _MAX_CUDA_ORDINAL_EXCLUSIVE:
            return False, None
        return True, ordinal
    return False, None


def _resolve_cuda_device(
    device: torch.device | str | int | None,
) -> torch.device:
    """Validate and resolve a CUDA device specifier strictly."""
    ok, ordinal = _parse_cuda_ordinal(device)
    if not ok:
        raise ValueError(
            f"CUDA device must be a valid CUDA torch.device, 'cuda[:idx]', non-bool int, or None, got {device!r}"
        )
    if ordinal is None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA device is unavailable")
        ordinal = int(torch.cuda.current_device())
    if torch.cuda.is_available():
        count = int(torch.cuda.device_count())
        if ordinal >= count:
            raise ValueError(
                f"CUDA device ordinal {ordinal} is out of range for {count} visible device(s)"
            )
    return torch.device("cuda", ordinal)


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` supports SM120/SM121 b12x CuTe-DSL execution.

    Cleanly rejects ``bool``, non-CUDA devices, malformed strings, and
    out-of-range ordinals (returning ``False`` instead of raising).
    """
    try:
        ok, ordinal = _parse_cuda_ordinal(device)
        if not ok or not torch.cuda.is_available():
            return False
        count = int(torch.cuda.device_count())
        if count <= 0:
            return False
        if ordinal is None:
            target: torch.device | None = None
        else:
            if ordinal >= count:
                return False
            target = torch.device("cuda", ordinal)
        return bool(default_is_supported(target))
    except (RuntimeError, ValueError, TypeError, AssertionError):
        return False


def validate_group_norm_config(
    *,
    dtype: str | torch.dtype = "bfloat16",
    param_dtype: str | torch.dtype | None = None,
    has_weight: bool = True,
    has_bias: bool = True,
    has_residual: bool = False,
    has_residual_out: bool = False,
    apply_silu: bool = True,
    vec_width: int = 8,
    cluster_size: int = 1,
    use_pdl: bool = False,
    fast_math: bool = False,
) -> tuple[str, str, int, int]:
    """Validate static compile-time configuration for ``FusedGroupNormSiluKernel``."""
    dtype_name = _normalize_dtype_name(dtype, "dtype")
    _require_strict_bool(has_weight, "has_weight")
    _require_strict_bool(has_bias, "has_bias")
    _require_strict_bool(has_residual, "has_residual")
    _require_strict_bool(has_residual_out, "has_residual_out")
    _require_strict_bool(apply_silu, "apply_silu")
    _require_strict_bool(use_pdl, "use_pdl")
    _require_strict_bool(fast_math, "fast_math")

    if has_residual_out and not has_residual:
        raise ValueError("has_residual_out=True requires has_residual=True")

    eff_param_name = (
        dtype_name
        if param_dtype is None or (not has_weight and not has_bias)
        else _normalize_dtype_name(param_dtype, "param_dtype")
    )

    vw = _require_strict_int(vec_width, "vec_width", min_value=1)
    max_vw = 16 // _NAME_TO_ELEM_BYTES[dtype_name]
    if vw not in (1, max_vw):
        raise ValueError(f"vec_width for {dtype_name} must be 1 or {max_vw}, got {vw}")

    cs = _require_strict_int(cluster_size, "cluster_size", min_value=1)
    if cs not in SUPPORTED_CLUSTER_SIZES:
        raise ValueError(
            f"cluster_size must be one of {SUPPORTED_CLUSTER_SIZES}, got {cs}"
        )
    return dtype_name, eff_param_name, vw, cs


def select_vec_width(
    dtype: str | torch.dtype,
    spatial_size: int,
    pointers: tuple[int, ...] = (),
) -> int:
    """Choose 128-bit vectorized width when spatial size and pointers are 16-byte aligned."""
    dtype_name = _normalize_dtype_name(dtype, "dtype")
    spatial = _require_strict_int(spatial_size, "spatial_size", min_value=1)
    max_vw = 16 // _NAME_TO_ELEM_BYTES[dtype_name]
    if spatial % max_vw != 0:
        return 1
    if any(ptr % 16 != 0 for ptr in pointers):
        return 1
    return max_vw


def fused_group_norm_silu_operands(
    *,
    dtype: str | torch.dtype = "bfloat16",
    param_dtype: str | torch.dtype | None = None,
    has_weight: bool = True,
    has_bias: bool = True,
    has_residual: bool = False,
    has_residual_out: bool = False,
    vec_width: int = 8,
) -> tuple[tuple[str, Any, int], ...]:
    """Canonical 6-pointer operand table ``(name, cutlass_dtype, assumed_align)``."""
    dtype_name, eff_param_name, vw, _ = validate_group_norm_config(
        dtype=dtype,
        param_dtype=param_dtype,
        has_weight=has_weight,
        has_bias=has_bias,
        has_residual=has_residual,
        has_residual_out=has_residual_out,
        vec_width=vec_width,
    )
    act_ty = _NAME_TO_CUTLASS[dtype_name]
    param_ty = _NAME_TO_CUTLASS[eff_param_name]
    act_align = 16 if vw > 1 else _NAME_TO_ELEM_BYTES[dtype_name]
    param_align = _NAME_TO_ELEM_BYTES[eff_param_name]
    return (
        ("x", act_ty, act_align),
        ("residual", act_ty, act_align),
        ("weight", param_ty, param_align),
        ("bias", param_ty, param_align),
        ("out", act_ty, act_align),
        ("residual_out", act_ty, act_align),
    )


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _welford_combine(
    ca: Float32,
    ma: Float32,
    m2a: Float32,
    cb: Float32,
    mb: Float32,
    m2b: Float32,
):
    """Exact Chan parallel Welford merge for disjoint sets A and B."""
    total = ca + cb
    both = (ca > Float32(0.0)) & (cb > Float32(0.0))
    only_b = (ca <= Float32(0.0)) & (cb > Float32(0.0))
    safe_total = Float32(cutlass.select_(both, total, Float32(1.0)))
    delta = mb - ma
    ratio = div_rn_f32(cb, safe_total)
    comb_mean = ma + delta * ratio
    comb_m2 = m2a + m2b + delta * delta * (ca * ratio)
    out_m = Float32(cutlass.select_(both, comb_mean, cutlass.select_(only_b, mb, ma)))
    out_m2 = Float32(cutlass.select_(both, comb_m2, cutlass.select_(only_b, m2b, m2a)))
    return total, out_m, out_m2


@cute.jit
def _unpack_bf16x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    return (
        u32_as_f32(w0 << Uint32(16)),
        u32_as_f32(w0 & Uint32(0xFFFF0000)),
        u32_as_f32(w1 << Uint32(16)),
        u32_as_f32(w1 & Uint32(0xFFFF0000)),
        u32_as_f32(w2 << Uint32(16)),
        u32_as_f32(w2 & Uint32(0xFFFF0000)),
        u32_as_f32(w3 << Uint32(16)),
        u32_as_f32(w3 & Uint32(0xFFFF0000)),
    )


@cute.jit
def _unpack_fp16x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    f0, f1 = f16x2_to_f32x2(w0)
    f2, f3 = f16x2_to_f32x2(w1)
    f4, f5 = f16x2_to_f32x2(w2)
    f6, f7 = f16x2_to_f32x2(w3)
    return (f0, f1, f2, f3, f4, f5, f6, f7)


class FusedGroupNormSiluKernel:
    """Single-launch SM120 CuTe-DSL fused GroupNorm + optional SiLU + optional residual add."""

    def __init__(
        self,
        *,
        dtype: str | torch.dtype = "bfloat16",
        param_dtype: str | torch.dtype | None = None,
        has_weight: bool = True,
        has_bias: bool = True,
        has_residual: bool = False,
        has_residual_out: bool = False,
        apply_silu: bool = True,
        vec_width: int = 8,
        cluster_size: int = 1,
        use_pdl: bool = False,
        fast_math: bool = False,
    ):
        dtype_name, eff_param_name, vw, cs = validate_group_norm_config(
            dtype=dtype,
            param_dtype=param_dtype,
            has_weight=has_weight,
            has_bias=has_bias,
            has_residual=has_residual,
            has_residual_out=has_residual_out,
            apply_silu=apply_silu,
            vec_width=vec_width,
            cluster_size=cluster_size,
            use_pdl=use_pdl,
            fast_math=fast_math,
        )
        self.dtype = dtype_name
        self.param_dtype = eff_param_name
        self.elem_bytes = _NAME_TO_ELEM_BYTES[dtype_name]
        self.has_weight = has_weight
        self.has_bias = has_bias
        self.has_residual = has_residual
        self.has_residual_out = has_residual_out
        self.apply_silu = apply_silu
        self.vec_width = vw
        self.cluster_size = cs
        self.use_pdl = use_pdl
        self.fast_math = fast_math
        self.threads = 512 if cs == 1 else 256
        self.num_warps = self.threads // 32
        self.warp_reduce_steps = 4 if self.num_warps == 16 else 3

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        residual_out_ptr: cute.Pointer,
        channels: Int32,
        num_groups: Int32,
        spatial_size: Int64,
        eps: Float32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            _flat(x_ptr),
            _flat(residual_ptr),
            _flat(weight_ptr),
            _flat(bias_ptr),
            _flat(out_ptr),
            _flat(residual_out_ptr),
            channels,
            num_groups,
            spatial_size,
            eps,
        )
        if const_expr(self.cluster_size > 1):
            launch_call.launch(
                grid=(grid_x, self.cluster_size, 1),
                block=(self.threads, 1, 1),
                cluster=(1, self.cluster_size, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=(grid_x, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _activate(self, y: Float32) -> Float32:
        if const_expr(self.apply_silu):
            if const_expr(self.fast_math):
                return y * rcp_approx_ftz(
                    Float32(1.0) + cute.math.exp(-y, fastmath=True)
                )
            return div_rn_f32(y, Float32(1.0) + cute.math.exp(-y, fastmath=False))
        return y

    @cute.jit
    def _transform_elem(
        self,
        v: Float32,
        anchor: Float32,
        mean_shift: Float32,
        scale_c: Float32,
        shift_c: Float32,
    ) -> Float32:
        y = ((v - anchor) - mean_shift) * scale_c
        if const_expr(self.has_bias):
            y = y + shift_c
        return self._activate(y)

    @cute.jit
    def _load_vec8_f32(self, addr: Int64):
        w0, w1, w2, w3 = ld_global_v4_u32(addr)
        if const_expr(self.dtype == "bfloat16"):
            return _unpack_bf16x8(w0, w1, w2, w3)
        return _unpack_fp16x8(w0, w1, w2, w3)

    @cute.jit
    def _store_vec8_f32(
        self,
        addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        v4: Float32,
        v5: Float32,
        v6: Float32,
        v7: Float32,
    ):
        if const_expr(self.dtype == "bfloat16"):
            st_global_v4_u32(
                addr,
                pack_f32x2_to_bf16x2(v0, v1),
                pack_f32x2_to_bf16x2(v2, v3),
                pack_f32x2_to_bf16x2(v4, v5),
                pack_f32x2_to_bf16x2(v6, v7),
            )
        else:
            st_global_v4_u32(
                addr,
                pack_f32x2_to_f16x2(v0, v1),
                pack_f32x2_to_f16x2(v2, v3),
                pack_f32x2_to_f16x2(v4, v5),
                pack_f32x2_to_f16x2(v6, v7),
            )

    @cute.jit
    def _store_scalar(self, tensor: cute.Tensor, off: Int64, val: Float32):
        if const_expr(self.dtype == "bfloat16"):
            tensor[off] = BFloat16(val)
        elif const_expr(self.dtype == "float16"):
            tensor[off] = Float16(val)
        else:
            tensor[off] = Float32(val)

    @cute.kernel
    def kernel(
        self,
        x_t: cute.Tensor,
        res_t: cute.Tensor,
        w_t: cute.Tensor,
        b_t: cute.Tensor,
        out_t: cute.Tensor,
        res_out_t: cute.Tensor,
        channels: Int32,
        num_groups: Int32,
        spatial_size: Int64,
        eps: Float32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        group_linear, cta_rank, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        s_warp_c = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), byte_alignment=16
        )
        s_warp_m = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), byte_alignment=16
        )
        s_warp_m2 = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps,)), byte_alignment=16
        )
        s_cta_stats = smem.allocate_tensor(
            Float32, cute.make_layout((4,)), byte_alignment=16
        )
        s_final = smem.allocate_tensor(
            Float32, cute.make_layout((2,)), byte_alignment=16
        )

        group_linear_i32 = Int32(group_linear)
        cta_rank_i32 = Int32(cta_rank)
        batch_idx = group_linear_i32 // num_groups
        group_idx = group_linear_i32 - batch_idx * num_groups
        cpg = channels // num_groups
        group_c0 = group_idx * cpg

        batch_c_offset = Int64(batch_idx) * Int64(channels)
        x_base = get_ptr_as_int64(x_t, Int64(0))
        res_base = get_ptr_as_int64(res_t, Int64(0))
        out_base = get_ptr_as_int64(out_t, Int64(0))
        res_out_base = get_ptr_as_int64(res_out_t, Int64(0))
        elem_bytes_i64 = Int64(self.elem_bytes)

        # Group-shared anchor loaded before Pass 1 (safe under in-place aliasing
        # because Pass 2 stores happen strictly after the CTA/cluster barrier).
        group_elem0 = (batch_c_offset + Int64(group_c0)) * spatial_size
        anchor = Float32(x_t[group_elem0])
        if const_expr(self.has_residual):
            anchor = anchor + Float32(res_t[group_elem0])

        # ------------------------------------------------------------------
        # Pass 1: Per-thread anchor-shifted FP32 Welford across (cpg * H * W)
        # ------------------------------------------------------------------
        t_cnt = Float32(0.0)
        t_mean = Float32(0.0)
        t_m2 = Float32(0.0)

        start_idx = Int64(cta_rank_i32 * Int32(self.threads) + tid)
        stride_idx = Int64(self.cluster_size * self.threads)

        c_local = Int32(0)
        while c_local < cpg:
            c_global = group_c0 + c_local
            chan_elem_base = (batch_c_offset + Int64(c_global)) * spatial_size

            if const_expr(self.vec_width == 8):
                chan_byte_base = chan_elem_base * elem_bytes_i64
                num_vecs = spatial_size // Int64(8)
                vec_idx = start_idx
                while vec_idx < num_vecs:
                    boff = chan_byte_base + vec_idx * Int64(16)
                    v0, v1, v2, v3, v4, v5, v6, v7 = self._load_vec8_f32(x_base + boff)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3, r4, r5, r6, r7 = self._load_vec8_f32(
                            res_base + boff
                        )
                        v0 = v0 + r0
                        v1 = v1 + r1
                        v2 = v2 + r2
                        v3 = v3 + r3
                        v4 = v4 + r4
                        v5 = v5 + r5
                        v6 = v6 + r6
                        v7 = v7 + r7
                    u0 = v0 - anchor
                    u1 = v1 - anchor
                    u2 = v2 - anchor
                    u3 = v3 - anchor
                    u4 = v4 - anchor
                    u5 = v5 - anchor
                    u6 = v6 - anchor
                    u7 = v7 - anchor
                    v_mean = (
                        ((u0 + u1) + (u2 + u3)) + ((u4 + u5) + (u6 + u7))
                    ) * Float32(0.125)
                    d0 = u0 - v_mean
                    d1 = u1 - v_mean
                    d2 = u2 - v_mean
                    d3 = u3 - v_mean
                    d4 = u4 - v_mean
                    d5 = u5 - v_mean
                    d6 = u6 - v_mean
                    d7 = u7 - v_mean
                    v_m2 = ((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) + (
                        (d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7)
                    )
                    t_cnt, t_mean, t_m2 = _welford_combine(
                        t_cnt, t_mean, t_m2, Float32(8.0), v_mean, v_m2
                    )
                    vec_idx = vec_idx + stride_idx
            elif const_expr(self.vec_width == 4):
                chan_byte_base = chan_elem_base * elem_bytes_i64
                num_vecs = spatial_size // Int64(4)
                vec_idx = start_idx
                while vec_idx < num_vecs:
                    boff = chan_byte_base + vec_idx * Int64(16)
                    v0, v1, v2, v3 = ld_global_v4_f32(x_base + boff)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3 = ld_global_v4_f32(res_base + boff)
                        v0 = v0 + r0
                        v1 = v1 + r1
                        v2 = v2 + r2
                        v3 = v3 + r3
                    u0 = v0 - anchor
                    u1 = v1 - anchor
                    u2 = v2 - anchor
                    u3 = v3 - anchor
                    v_mean = ((u0 + u1) + (u2 + u3)) * Float32(0.25)
                    d0 = u0 - v_mean
                    d1 = u1 - v_mean
                    d2 = u2 - v_mean
                    d3 = u3 - v_mean
                    v_m2 = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)
                    t_cnt, t_mean, t_m2 = _welford_combine(
                        t_cnt, t_mean, t_m2, Float32(4.0), v_mean, v_m2
                    )
                    vec_idx = vec_idx + stride_idx
            else:
                elem_idx = start_idx
                while elem_idx < spatial_size:
                    off64 = chan_elem_base + elem_idx
                    v = Float32(x_t[off64])
                    if const_expr(self.has_residual):
                        v = v + Float32(res_t[off64])
                    u = v - anchor
                    t_cnt = t_cnt + Float32(1.0)
                    delta = u - t_mean
                    t_mean = t_mean + div_rn_f32(delta, t_cnt)
                    t_m2 = t_m2 + delta * (u - t_mean)
                    elem_idx = elem_idx + stride_idx

            c_local = c_local + Int32(1)

        # ------------------------------------------------------------------
        # Warp -> CTA -> optional SM120 DSMEM Cluster Welford reduction
        # ------------------------------------------------------------------
        w_cnt = t_cnt
        w_mean = t_mean
        w_m2 = t_m2
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            pc = Float32(cute.arch.shuffle_sync_bfly(w_cnt, offset=off))
            pm = Float32(cute.arch.shuffle_sync_bfly(w_mean, offset=off))
            pm2 = Float32(cute.arch.shuffle_sync_bfly(w_m2, offset=off))
            w_cnt, w_mean, w_m2 = _welford_combine(w_cnt, w_mean, w_m2, pc, pm, pm2)

        if lane == Int32(0):
            s_warp_c[warp] = w_cnt
            s_warp_m[warp] = w_mean
            s_warp_m2[warp] = w_m2
        cute.arch.sync_threads()

        if warp == Int32(0):
            b_cnt = Float32(0.0)
            b_mean = Float32(0.0)
            b_m2 = Float32(0.0)
            if lane < Int32(self.num_warps):
                b_cnt = s_warp_c[lane]
                b_mean = s_warp_m[lane]
                b_m2 = s_warp_m2[lane]
            for sh in cutlass.range_constexpr(self.warp_reduce_steps):
                off = 1 << sh
                pc = Float32(cute.arch.shuffle_sync_bfly(b_cnt, offset=off))
                pm = Float32(cute.arch.shuffle_sync_bfly(b_mean, offset=off))
                pm2 = Float32(cute.arch.shuffle_sync_bfly(b_m2, offset=off))
                b_cnt, b_mean, b_m2 = _welford_combine(b_cnt, b_mean, b_m2, pc, pm, pm2)
            if lane == Int32(0):
                s_cta_stats[0] = b_cnt
                s_cta_stats[1] = b_mean
                s_cta_stats[2] = b_m2
                s_cta_stats[3] = Float32(0.0)

        if const_expr(self.cluster_size > 1):
            cta_stats_addr = shared_ptr_to_u32(s_cta_stats.iterator)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if tid == Int32(0):
                g_cnt = Float32(0.0)
                g_mean = Float32(0.0)
                g_m2 = Float32(0.0)
                for cr in cutlass.range_constexpr(self.cluster_size):
                    pc, pm, pm2, _ = ld_dsm_v4_f32(cta_stats_addr, Int32(cr))
                    g_cnt, g_mean, g_m2 = _welford_combine(
                        g_cnt, g_mean, g_m2, pc, pm, pm2
                    )
                var = fmax_f32(
                    div_rn_f32(g_m2, fmax_f32(g_cnt, Float32(1.0))), Float32(0.0)
                )
                if const_expr(self.fast_math):
                    inv_std = cute.math.rsqrt(var + eps, fastmath=True)
                else:
                    inv_std = div_rn_f32(
                        Float32(1.0), cute.math.sqrt(var + eps, fastmath=False)
                    )
                s_final[0] = g_mean
                s_final[1] = inv_std
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            cute.arch.sync_threads()
        else:
            if tid == Int32(0):
                g_cnt = s_cta_stats[0]
                g_mean = s_cta_stats[1]
                g_m2 = s_cta_stats[2]
                var = fmax_f32(
                    div_rn_f32(g_m2, fmax_f32(g_cnt, Float32(1.0))), Float32(0.0)
                )
                if const_expr(self.fast_math):
                    inv_std = cute.math.rsqrt(var + eps, fastmath=True)
                else:
                    inv_std = div_rn_f32(
                        Float32(1.0), cute.math.sqrt(var + eps, fastmath=False)
                    )
                s_final[0] = g_mean
                s_final[1] = inv_std
            cute.arch.sync_threads()

        mean_shift = s_final[0]
        inv_std = s_final[1]

        # ------------------------------------------------------------------
        # Pass 2: Normalize + affine + optional SiLU + optional residual_out
        # ------------------------------------------------------------------
        c_local2 = Int32(0)
        while c_local2 < cpg:
            c_global = group_c0 + c_local2
            scale_c = inv_std
            if const_expr(self.has_weight):
                scale_c = inv_std * Float32(w_t[Int64(c_global)])
            shift_c = Float32(0.0)
            if const_expr(self.has_bias):
                shift_c = Float32(b_t[Int64(c_global)])

            chan_elem_base = (batch_c_offset + Int64(c_global)) * spatial_size

            if const_expr(self.vec_width == 8):
                chan_byte_base = chan_elem_base * elem_bytes_i64
                num_vecs = spatial_size // Int64(8)
                vec_idx = start_idx
                while vec_idx < num_vecs:
                    boff = chan_byte_base + vec_idx * Int64(16)
                    v0, v1, v2, v3, v4, v5, v6, v7 = self._load_vec8_f32(x_base + boff)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3, r4, r5, r6, r7 = self._load_vec8_f32(
                            res_base + boff
                        )
                        v0 = v0 + r0
                        v1 = v1 + r1
                        v2 = v2 + r2
                        v3 = v3 + r3
                        v4 = v4 + r4
                        v5 = v5 + r5
                        v6 = v6 + r6
                        v7 = v7 + r7
                        if const_expr(self.has_residual_out):
                            self._store_vec8_f32(
                                res_out_base + boff,
                                v0,
                                v1,
                                v2,
                                v3,
                                v4,
                                v5,
                                v6,
                                v7,
                            )
                    self._store_vec8_f32(
                        out_base + boff,
                        self._transform_elem(v0, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v1, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v2, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v3, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v4, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v5, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v6, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v7, anchor, mean_shift, scale_c, shift_c),
                    )
                    vec_idx = vec_idx + stride_idx
            elif const_expr(self.vec_width == 4):
                chan_byte_base = chan_elem_base * elem_bytes_i64
                num_vecs = spatial_size // Int64(4)
                vec_idx = start_idx
                while vec_idx < num_vecs:
                    boff = chan_byte_base + vec_idx * Int64(16)
                    v0, v1, v2, v3 = ld_global_v4_f32(x_base + boff)
                    if const_expr(self.has_residual):
                        r0, r1, r2, r3 = ld_global_v4_f32(res_base + boff)
                        v0 = v0 + r0
                        v1 = v1 + r1
                        v2 = v2 + r2
                        v3 = v3 + r3
                        if const_expr(self.has_residual_out):
                            st_global_v4_f32(res_out_base + boff, v0, v1, v2, v3)
                    st_global_v4_f32(
                        out_base + boff,
                        self._transform_elem(v0, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v1, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v2, anchor, mean_shift, scale_c, shift_c),
                        self._transform_elem(v3, anchor, mean_shift, scale_c, shift_c),
                    )
                    vec_idx = vec_idx + stride_idx
            else:
                elem_idx = start_idx
                while elem_idx < spatial_size:
                    off64 = chan_elem_base + elem_idx
                    v = Float32(x_t[off64])
                    if const_expr(self.has_residual):
                        v = v + Float32(res_t[off64])
                        if const_expr(self.has_residual_out):
                            self._store_scalar(res_out_t, off64, v)
                    self._store_scalar(
                        out_t,
                        off64,
                        self._transform_elem(v, anchor, mean_shift, scale_c, shift_c),
                    )
                    elem_idx = elem_idx + stride_idx

            c_local2 = c_local2 + Int32(1)

        cute.arch.sync_threads()
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedGroupNormSiluKey:
    device_ordinal: int
    dtype: str
    param_dtype: str
    has_weight: bool
    has_bias: bool
    has_residual: bool
    has_residual_out: bool
    apply_silu: bool
    vec_width: int
    cluster_size: int
    use_pdl: bool
    fast_math: bool


class CompiledFusedGroupNormSilu:
    """Compiled ``FusedGroupNormSiluKernel`` carrier participating in b12x program retention."""

    def __init__(
        self,
        *,
        key: FusedGroupNormSiluKey,
        compiled: Any,
        spec: KernelCompileSpec,
    ):
        self.key = key
        self.compiled = compiled
        self.spec = spec
        self._operands = fused_group_norm_silu_operands(
            dtype=key.dtype,
            param_dtype=key.param_dtype,
            has_weight=key.has_weight,
            has_bias=key.has_bias,
            has_residual=key.has_residual,
            has_residual_out=key.has_residual_out,
            vec_width=key.vec_width,
        )
        attach_programs(self, compiled)

    def _launch_validated(
        self,
        *,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        out: torch.Tensor,
        residual_out: torch.Tensor | None,
        num_groups: int,
        eps: float,
        stream: cuda.CUstream | None = None,
    ) -> None:
        batch_size, channels, height, width = (
            int(x.shape[0]),
            int(x.shape[1]),
            int(x.shape[2]),
            int(x.shape[3]),
        )
        if batch_size == 0:
            return
        grid_x = batch_size * num_groups
        spatial_size = height * width
        dummy_param = (
            weight if weight is not None else (bias if bias is not None else x)
        )
        tensors = (
            x,
            residual if residual is not None else x,
            weight if weight is not None else dummy_param,
            bias if bias is not None else dummy_param,
            out,
            residual_out if residual_out is not None else out,
        )
        ptrs = tuple(
            make_ptr(
                cutlass_dtype,
                tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=align,
            )
            for (_, cutlass_dtype, align), tensor in zip(
                self._operands, tensors, strict=True
            )
        )
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            self.compiled,
            (
                *ptrs,
                Int32(channels),
                Int32(num_groups),
                Int64(spatial_size),
                Float32(eps),
                Int32(grid_x),
                cu_stream,
            ),
        )

    def launch(
        self,
        *,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        out: torch.Tensor,
        residual_out: torch.Tensor | None,
        num_groups: int,
        eps: float,
        stream: cuda.CUstream | None = None,
    ) -> None:
        if out is None or not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch.Tensor")
        dtype_name, param_dtype_name = _validate_runtime_tensors(
            x,
            num_groups=num_groups,
            weight=weight,
            bias=bias,
            residual=residual,
            out=out,
            residual_out=residual_out,
            eps=eps,
            apply_silu=self.key.apply_silu,
            cluster_size=self.key.cluster_size,
            use_pdl=self.key.use_pdl,
            fast_math=self.key.fast_math,
            require_cuda=True,
        )
        actual_ordinal = -1 if x.device.index is None else int(x.device.index)
        if actual_ordinal != self.key.device_ordinal:
            raise ValueError(
                f"x device {x.device} does not match compiled device cuda:{self.key.device_ordinal}"
            )
        if dtype_name != self.key.dtype:
            raise ValueError(
                f"x dtype {dtype_name!r} does not match compiled dtype {self.key.dtype!r}"
            )
        if (weight is not None) != self.key.has_weight:
            raise ValueError(
                f"weight presence ({weight is not None}) does not match compiled has_weight={self.key.has_weight}"
            )
        if (bias is not None) != self.key.has_bias:
            raise ValueError(
                f"bias presence ({bias is not None}) does not match compiled has_bias={self.key.has_bias}"
            )
        if (residual is not None) != self.key.has_residual:
            raise ValueError(
                f"residual presence ({residual is not None}) does not match compiled has_residual={self.key.has_residual}"
            )
        if (residual_out is not None) != self.key.has_residual_out:
            raise ValueError(
                f"residual_out presence ({residual_out is not None}) does not match compiled has_residual_out={self.key.has_residual_out}"
            )
        if (
            self.key.has_weight or self.key.has_bias
        ) and param_dtype_name != self.key.param_dtype:
            raise ValueError(
                f"parameter dtype {param_dtype_name!r} does not match compiled param_dtype={self.key.param_dtype!r}"
            )
        _check_aliasing(
            x=x,
            residual=residual,
            weight=weight,
            bias=bias,
            out=out,
            residual_out=residual_out,
        )
        if int(x.shape[0]) == 0:
            return
        spatial_size = int(x.shape[2]) * int(x.shape[3])
        if spatial_size % self.key.vec_width != 0:
            raise ValueError(
                f"spatial_size={spatial_size} must be divisible by compiled vec_width={self.key.vec_width}"
            )
        if self.key.vec_width > 1:
            for tname, tensor in (
                ("x", x),
                ("out", out),
                ("residual", residual),
                ("residual_out", residual_out),
            ):
                if tensor is not None and (int(tensor.data_ptr()) & 15) != 0:
                    raise ValueError(
                        f"{tname} pointer must be 16-byte aligned for compiled vec_width={self.key.vec_width}"
                    )
        with torch.cuda.device(x.device):
            self._launch_validated(
                x=x,
                residual=residual,
                weight=weight,
                bias=bias,
                out=out,
                residual_out=residual_out,
                num_groups=num_groups,
                eps=float(eps),
                stream=stream,
            )


_PROGRAM_CACHE: dict[FusedGroupNormSiluKey, CompiledFusedGroupNormSilu] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled fused GroupNorm + SiLU programs."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def program_cache_size() -> int:
    """Return the current number of cached compiled GroupNorm + SiLU programs."""
    with _PROGRAM_CACHE_LOCK:
        return len(_PROGRAM_CACHE)


def _record_and_retain(carrier: CompiledFusedGroupNormSilu) -> None:
    retain_program_carriers(carrier)
    for program in program_keys(carrier):
        record_program(program, carrier.compiled)


def compile_fused_group_norm_silu(
    *,
    dtype: str | torch.dtype = "bfloat16",
    param_dtype: str | torch.dtype | None = None,
    has_weight: bool = True,
    has_bias: bool = True,
    has_residual: bool = False,
    has_residual_out: bool = False,
    apply_silu: bool = True,
    vec_width: int = 8,
    cluster_size: int = 1,
    use_pdl: bool = False,
    fast_math: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> CompiledFusedGroupNormSilu:
    """Compile and cache ``FusedGroupNormSiluKernel`` for static dtype/mode flags."""
    dtype_name, eff_param_name, vw, cs = validate_group_norm_config(
        dtype=dtype,
        param_dtype=param_dtype,
        has_weight=has_weight,
        has_bias=has_bias,
        has_residual=has_residual,
        has_residual_out=has_residual_out,
        apply_silu=apply_silu,
        vec_width=vec_width,
        cluster_size=cluster_size,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    dev = _resolve_cuda_device(device)
    is_planning = planning()
    if cs > 1 and torch.cuda.is_available() and not is_planning:
        if not sm120_dsmem_cluster_feasible(dev, num_splits=cs, stream=stream):
            raise ValueError(
                f"cluster_size={cs} DSMEM cluster launch is not feasible on {dev} / active stream context"
            )
    key = FusedGroupNormSiluKey(
        device_ordinal=int(dev.index),
        dtype=dtype_name,
        param_dtype=eff_param_name,
        has_weight=has_weight,
        has_bias=has_bias,
        has_residual=has_residual,
        has_residual_out=has_residual_out,
        apply_silu=apply_silu,
        vec_width=vw,
        cluster_size=cs,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            _record_and_retain(cached)
            return cached

    kernel = FusedGroupNormSiluKernel(
        dtype=dtype_name,
        param_dtype=eff_param_name,
        has_weight=has_weight,
        has_bias=has_bias,
        has_residual=has_residual,
        has_residual_out=has_residual_out,
        apply_silu=apply_silu,
        vec_width=vw,
        cluster_size=cs,
        use_pdl=use_pdl,
        fast_math=fast_math,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)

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
                "fused_group_norm_silu encountered a compile cache miss during CUDA Graph "
                "capture; pre-compile via compile_fused_group_norm_silu(...) before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        fake_ptrs = tuple(
            make_ptr(
                cutlass_dtype,
                16,
                cute.AddressSpace.gmem,
                assumed_align=align,
            )
            for _, cutlass_dtype, align in fused_group_norm_silu_operands(
                dtype=dtype_name,
                param_dtype=eff_param_name,
                has_weight=has_weight,
                has_bias=has_bias,
                has_residual=has_residual,
                has_residual_out=has_residual_out,
                vec_width=vw,
            )
        )
        spec = KernelCompileSpec.from_key(
            FUSED_GROUP_NORM_SILU_COMPILE_ID,
            FUSED_GROUP_NORM_SILU_COMPILE_VERSION,
            (
                dtype_name,
                eff_param_name,
                has_weight,
                has_bias,
                has_residual,
                has_residual_out,
                apply_silu,
                vw,
                cs,
                use_pdl,
                fast_math,
            ),
        )
        compiled = b12x_compile(
            kernel,
            *fake_ptrs,
            Int32(32),
            Int32(32),
            Int64(64),
            Float32(DEFAULT_EPS),
            Int32(32),
            cu_stream,
            compile_spec=spec,
        )
        if not is_planning and not compile_only_launches_enabled():
            load_programs(compiled)

    carrier = CompiledFusedGroupNormSilu(key=key, compiled=compiled, spec=spec)
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            carrier = _PROGRAM_CACHE.setdefault(key, carrier)
    _record_and_retain(carrier)
    return carrier


def _byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = int(tensor.data_ptr())
    return (start, start + int(tensor.nbytes))


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _check_aliasing(
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    residual_out: torch.Tensor | None,
) -> None:
    """Allow exact in-place aliasing of ``x``/``residual``, reject partial or parameter overlap."""
    out_span = _byte_span(out)
    x_span = _byte_span(x)
    if _spans_overlap(out_span, x_span) and out_span != x_span:
        raise ValueError(
            "out may alias x exactly in-place, but must not partially overlap x"
        )
    if residual is not None:
        res_span = _byte_span(residual)
        if _spans_overlap(out_span, res_span) and out_span != res_span:
            raise ValueError(
                "out may alias residual exactly in-place, but must not partially overlap residual"
            )
    for param_name, param in (("weight", weight), ("bias", bias)):
        if param is not None and _spans_overlap(out_span, _byte_span(param)):
            raise ValueError(f"out must not overlap {param_name}")

    if residual_out is not None:
        res_out_span = _byte_span(residual_out)
        if _spans_overlap(out_span, res_out_span):
            raise ValueError("out and residual_out must not overlap")
        if _spans_overlap(res_out_span, x_span) and res_out_span != x_span:
            raise ValueError(
                "residual_out may alias x exactly in-place, but must not partially overlap x"
            )
        if residual is not None:
            res_span = _byte_span(residual)
            if _spans_overlap(res_out_span, res_span) and res_out_span != res_span:
                raise ValueError(
                    "residual_out may alias residual exactly in-place, but must not partially overlap residual"
                )
        for param_name, param in (("weight", weight), ("bias", bias)):
            if param is not None and _spans_overlap(res_out_span, _byte_span(param)):
                raise ValueError(f"residual_out must not overlap {param_name}")


def _validate_runtime_tensors(
    x: torch.Tensor,
    *,
    num_groups: int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    out: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    eps: float,
    apply_silu: bool,
    cluster_size: int,
    use_pdl: bool,
    fast_math: bool,
    require_cuda: bool,
) -> tuple[str, str]:
    _require_strict_int(num_groups, "num_groups", min_value=1, max_value=2**31 - 1)
    _require_strict_int(cluster_size, "cluster_size", min_value=1)
    if cluster_size not in SUPPORTED_CLUSTER_SIZES:
        raise ValueError(
            f"cluster_size must be one of {SUPPORTED_CLUSTER_SIZES}, got {cluster_size}"
        )
    _require_strict_bool(apply_silu, "apply_silu")
    _require_strict_bool(use_pdl, "use_pdl")
    _require_strict_bool(fast_math, "fast_math")

    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"eps must be a finite non-negative float, got {eps!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps!r}")

    if x.ndim != 4:
        raise ValueError(f"x must be 4D NCHW [B, C, H, W], got shape {tuple(x.shape)}")
    dtype_name = _normalize_dtype_name(x.dtype, "x.dtype")
    if require_cuda and x.device.type != "cuda":
        raise ValueError(f"x must be on a CUDA device, got {x.device!r}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous NCHW")

    batch_size, channels, height, width = (
        int(x.shape[0]),
        int(x.shape[1]),
        int(x.shape[2]),
        int(x.shape[3]),
    )
    if channels <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"C, H, W must be positive, got shape {tuple(x.shape)}")
    if channels % num_groups != 0:
        raise ValueError(
            f"channels ({channels}) must be divisible by num_groups ({num_groups})"
        )
    if batch_size * num_groups >= 2**31 or channels >= 2**31:
        raise ValueError(
            f"batch_size * num_groups ({batch_size * num_groups}) and channels ({channels}) must fit in Int32"
        )
    if residual is None and residual_out is not None:
        raise ValueError("residual_out requires residual to be provided")

    param_dtype_name = dtype_name
    for pname, param in (("weight", weight), ("bias", bias)):
        if param is None:
            continue
        if param.device != x.device:
            raise ValueError(f"{pname} must be on {x.device}, got {param.device}")
        if param.shape != (channels,):
            raise ValueError(
                f"{pname} must have shape ({channels},), got {tuple(param.shape)}"
            )
        if not param.is_contiguous():
            raise ValueError(f"{pname} must be contiguous")
        param_dtype_name = _normalize_dtype_name(param.dtype, f"{pname}.dtype")

    if weight is not None and bias is not None and weight.dtype != bias.dtype:
        raise ValueError(
            f"weight.dtype ({weight.dtype}) and bias.dtype ({bias.dtype}) must match"
        )

    for tname, tensor in (
        ("residual", residual),
        ("out", out),
        ("residual_out", residual_out),
    ):
        if tensor is None:
            continue
        if tensor.device != x.device:
            raise ValueError(f"{tname} must be on {x.device}, got {tensor.device}")
        if tensor.dtype != x.dtype:
            raise ValueError(
                f"{tname} dtype {tensor.dtype} must match x.dtype {x.dtype}"
            )
        if tensor.shape != x.shape:
            raise ValueError(
                f"{tname} shape {tuple(tensor.shape)} must match x.shape {tuple(x.shape)}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{tname} must be contiguous NCHW")

    return dtype_name, param_dtype_name


def fused_group_norm_silu(
    x: torch.Tensor,
    *,
    num_groups: int = DEFAULT_NUM_GROUPS,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    eps: float = DEFAULT_EPS,
    apply_silu: bool = True,
    cluster_size: int = 1,
    use_pdl: bool = False,
    fast_math: bool = False,
    stream: cuda.CUstream | None = None,
) -> torch.Tensor:
    """Run single-launch SM120 fused GroupNorm + optional SiLU + optional residual add.

    Computes in FP32:
      ``h = x + residual`` (when ``residual`` is provided; optionally written to
      ``residual_out``),
      ``y = GroupNorm(h, num_groups, weight, bias, eps)``,
      ``out = SiLU(y)`` if ``apply_silu`` else ``y``.

    Capture-safe for CUDA Graphs once pre-compiled via
    ``compile_fused_group_norm_silu(...)`` and called with a caller-owned ``out``.
    """
    dtype_name, param_dtype_name = _validate_runtime_tensors(
        x,
        num_groups=num_groups,
        weight=weight,
        bias=bias,
        residual=residual,
        out=out,
        residual_out=residual_out,
        eps=eps,
        apply_silu=apply_silu,
        cluster_size=cluster_size,
        use_pdl=use_pdl,
        fast_math=fast_math,
        require_cuda=True,
    )

    out_tensor = torch.empty_like(x) if out is None else out
    _check_aliasing(
        x=x,
        residual=residual,
        weight=weight,
        bias=bias,
        out=out_tensor,
        residual_out=residual_out,
    )

    if int(x.shape[0]) == 0:
        return out_tensor

    spatial_size = int(x.shape[2]) * int(x.shape[3])
    active_ptrs = [int(x.data_ptr()), int(out_tensor.data_ptr())]
    if residual is not None:
        active_ptrs.append(int(residual.data_ptr()))
    if residual_out is not None:
        active_ptrs.append(int(residual_out.data_ptr()))
    vec_width = select_vec_width(dtype_name, spatial_size, tuple(active_ptrs))

    carrier = compile_fused_group_norm_silu(
        dtype=dtype_name,
        param_dtype=param_dtype_name,
        has_weight=weight is not None,
        has_bias=bias is not None,
        has_residual=residual is not None,
        has_residual_out=residual_out is not None,
        apply_silu=apply_silu,
        vec_width=vec_width,
        cluster_size=cluster_size,
        use_pdl=use_pdl,
        fast_math=fast_math,
        device=x.device,
        stream=stream,
    )
    with torch.cuda.device(x.device):
        carrier._launch_validated(
            x=x,
            residual=residual,
            weight=weight,
            bias=bias,
            out=out_tensor,
            residual_out=residual_out,
            num_groups=num_groups,
            eps=float(eps),
            stream=stream,
        )
    return out_tensor


def fused_group_norm_silu_reference(
    x: torch.Tensor,
    *,
    num_groups: int = DEFAULT_NUM_GROUPS,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    eps: float = DEFAULT_EPS,
    apply_silu: bool = True,
    return_residual: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """High-precision reference for ``fused_group_norm_silu`` (CPU or CUDA).

    Performs pre-norm residual addition in FP32 to match the kernel, then evaluates
    GroupNorm and optional SiLU in FP64 so the reference itself does not suffer
    FP32 ``x * (w * rstd) + (b - mean * w * rstd)`` cancellation on constant or
    large-DC-offset inputs.
    """
    _validate_runtime_tensors(
        x,
        num_groups=num_groups,
        weight=weight,
        bias=bias,
        residual=residual,
        out=None,
        residual_out=None,
        eps=eps,
        apply_silu=apply_silu,
        cluster_size=1,
        use_pdl=False,
        fast_math=False,
        require_cuda=False,
    )
    if return_residual and residual is None:
        raise ValueError("return_residual=True requires residual to be provided")

    h_f32 = x.float() if residual is None else (x.float() + residual.float())
    if int(x.shape[0]) == 0:
        empty_out = torch.empty_like(x)
        if return_residual:
            return empty_out, torch.empty_like(x)
        return empty_out

    w_f64 = None if weight is None else weight.double()
    b_f64 = None if bias is None else bias.double()
    y_f64 = F.group_norm(h_f32.double(), num_groups, w_f64, b_f64, eps=float(eps))
    if apply_silu:
        y_f64 = F.silu(y_f64)
    out = y_f64.to(x.dtype)
    if return_residual:
        return out, h_f32.to(x.dtype)
    return out


__all__ = [
    "CompiledFusedGroupNormSilu",
    "DEFAULT_EPS",
    "DEFAULT_NUM_GROUPS",
    "FUSED_GROUP_NORM_SILU_COMPILE_ID",
    "FUSED_GROUP_NORM_SILU_COMPILE_VERSION",
    "FusedGroupNormSiluKernel",
    "FusedGroupNormSiluKey",
    "SUPPORTED_CLUSTER_SIZES",
    "SUPPORTED_DTYPE_NAMES",
    "SUPPORTED_TORCH_DTYPES",
    "clear_caches",
    "compile_fused_group_norm_silu",
    "fused_group_norm_silu",
    "fused_group_norm_silu_operands",
    "fused_group_norm_silu_reference",
    "is_supported",
    "program_cache_size",
    "select_vec_width",
    "validate_group_norm_config",
]
