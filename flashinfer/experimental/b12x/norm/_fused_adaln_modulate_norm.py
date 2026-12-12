# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 CuTe-DSL fused AdaLayerNormZero / sandwiched modulated norm.

Designed for Diffusion Transformer (DiT) blocks including FLUX (D=3072),
Z-Image / Lumina2 (D=3840), and Qwen-Image (D=4096), as well as general hidden
dimensions up to 16384.

Fuses up to four sequential DiT memory passes into a single CTA-per-row SM120
kernel with single-pass HBM reads of ``x``, FP32 reduction/accumulation, BF16
output, zero dynamic allocations, zero host synchronizations, dynamic runtime
``grid_x`` (no recompilation across token counts ``M`` or sequence lengths ``S``),
and optional SM120 Programmatic Dependent Launch (PDL):

  1. Normalization in FP32:
       - ``norm_type="layernorm"``: exact two-pass centered variance in
         registers (no catastrophic cancellation for large means) with optional
         affine ``weight`` (default non-affine as in FLUX / Qwen-Image /
         Z-Image FinalLayer).
       - ``norm_type="rmsnorm"``: FP32 mean-square reduction with optional
         affine ``weight`` (affine RMSNorm as in Z-ImageTransformerBlock).
  2. Per-batch ``[B, D]`` modulation broadcast across ``[B, S, D]`` (or
     flattened ``[M, D]`` with batch stride), supporting zero-copy column slices
     from ``adaLN_modulation(...).chunk(6, dim=-1)``:
       - ``out_mod = norm(x) * (1 + scale) + shift``
       - ``scale`` and ``shift`` are independently optional (e.g., ``shift=None``
         for scale-only Qwen-Image / Z-Image pre-norm, or both ``None`` for
         Z-Image sandwiched post-norm).
  3. Optional fused residual-gate epilogue:
       - ``gate_activation="none"``: ``residual + gate * out_mod``
       - ``gate_activation="tanh"``: ``residual + tanh(gate) * out_mod``
         (as in Z-ImageTransformerBlock sandwiched post-attention/FFN norm).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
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
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.math import align_up, cvt_f32_to_bf16_bits, div_rn_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_bf16,
    ld_global_f32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import (
    register_program_cache,
    retain_program_carriers,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

FUSED_ADALN_MODULATE_NORM_COMPILE_ID = "norm.fused_adaln_modulate_norm"
FUSED_ADALN_MODULATE_NORM_COMPILE_VERSION = 1
SUPPORTED_NORM_TYPES = ("layernorm", "rmsnorm")
SUPPORTED_GATE_ACTIVATIONS = ("none", "tanh")
MAX_HIDDEN_SIZE = 16384
_MAX_THREADS = 512
_PACK_ELEMENTS = 8
_MAX_CUDA_ORDINAL = 127  # Torch 2.14.1 wraps cuda:128+ in signed int8 parsing.
_INVALID_DEVICE = object()


def _fadd(a: Float32, b: Float32) -> Float32:
    return a + b


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _unpack_bf16x8(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
    """Exact bit-shift BF16x8 -> FP32x8 unpack (IEEE BF16 is top 16 bits of FP32)."""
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
def _load_vec8_f32(base_addr: Int64, pack_idx: Int32, is_fp32: cutlass.Constexpr[bool]):
    """Load 8 consecutive BF16 or FP32 values via coherent 128-bit global loads."""
    if const_expr(is_fp32):
        off = Int64(pack_idx) * Int64(32)
        f0, f1, f2, f3 = ld_global_v4_f32(base_addr + off)
        f4, f5, f6, f7 = ld_global_v4_f32(base_addr + off + Int64(16))
        return (f0, f1, f2, f3, f4, f5, f6, f7)
    w0, w1, w2, w3 = ld_global_v4_u32(base_addr + Int64(pack_idx) * Int64(16))
    return _unpack_bf16x8(w0, w1, w2, w3)


@cute.jit
def _load_scalar_f32(base_addr: Int64, col: Int32, is_fp32: cutlass.Constexpr[bool]):
    """Load one BF16 or FP32 element via coherent global load."""
    if const_expr(is_fp32):
        return ld_global_f32(base_addr + Int64(col) * Int64(4))
    return Float32(ld_global_bf16(base_addr + Int64(col) * Int64(2)))


def _require_strict_int(
    value: object,
    *,
    name: str,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if type(value) is not int:
        raise ValueError(
            f"{name} must be a strict int (non-bool), got {type(value).__name__}: {value!r}"
        )
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_strict_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(
            f"{name} must be a bool, got {type(value).__name__}: {value!r}"
        )
    return value


def _require_eps(eps: object) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(
            f"eps must be a finite non-negative float, got {type(eps).__name__}: {eps!r}"
        )
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"eps must be finite and non-negative, got {eps!r}")
    if eps_f > 3.4028234663852886e38:
        raise ValueError(f"eps exceeds FP32 finite range, got {eps!r}")
    return eps_f


def validate_adaln_geometry(
    *,
    hidden_size: int,
    norm_type: str = "layernorm",
    gate_activation: str = "none",
    vectorized: bool = True,
) -> None:
    """Validate static AdaLN-modulate-norm geometry and specialization options."""
    _require_strict_int(
        hidden_size, name="hidden_size", min_value=1, max_value=MAX_HIDDEN_SIZE
    )
    if type(norm_type) is not str or norm_type not in SUPPORTED_NORM_TYPES:
        raise ValueError(
            f"norm_type must be one of {SUPPORTED_NORM_TYPES}, got {norm_type!r}"
        )
    if (
        type(gate_activation) is not str
        or gate_activation not in SUPPORTED_GATE_ACTIVATIONS
    ):
        raise ValueError(
            f"gate_activation must be one of {SUPPORTED_GATE_ACTIVATIONS}, "
            f"got {gate_activation!r}"
        )
    _require_strict_bool(vectorized, name="vectorized")
    if vectorized and (hidden_size % _PACK_ELEMENTS != 0):
        raise ValueError(
            f"vectorized mode requires hidden_size divisible by {_PACK_ELEMENTS}, "
            f"got {hidden_size}"
        )


def _parse_cuda_device_for_support(
    device: torch.device | str | int | None,
) -> torch.device | None | object:
    """Strictly parse a CUDA device argument before any torch.device() conversion.

    Rejects booleans, negative/huge ordinals (avoiding Torch's signed int8 wrap
    on strings like ``"cuda:256"``), malformed device strings, and non-CUDA
    devices by returning ``_INVALID_DEVICE``.
    """
    if device is None:
        return None
    if isinstance(device, bool):
        return _INVALID_DEVICE
    if type(device) is int:
        if not (0 <= device <= _MAX_CUDA_ORDINAL):
            return _INVALID_DEVICE
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            return torch.device("cuda")
        if device.startswith("cuda:"):
            suffix = device[5:]
            if (
                not suffix
                or len(suffix) > 3
                or not suffix.isascii()
                or not suffix.isdigit()
            ):
                return _INVALID_DEVICE
            ordinal = int(suffix)
            if not (0 <= ordinal <= _MAX_CUDA_ORDINAL):
                return _INVALID_DEVICE
            return torch.device("cuda", ordinal)
        return _INVALID_DEVICE
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return _INVALID_DEVICE
        if device.index is not None:
            if type(device.index) is not int or not (
                0 <= device.index <= _MAX_CUDA_ORDINAL
            ):
                return _INVALID_DEVICE
        return device
    return _INVALID_DEVICE


def _normalize_cuda_device(
    device: torch.device | str | int | None,
) -> torch.device:
    """Validate and resolve a CUDA device with an explicit non-negative ordinal."""
    parsed = _parse_cuda_device_for_support(device)
    if parsed is _INVALID_DEVICE:
        raise ValueError(
            f"CUDA device must be None, valid int ordinal in [0, {_MAX_CUDA_ORDINAL}], "
            f"'cuda[:idx]', or CUDA torch.device, got {device!r}"
        )
    if parsed is None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA device required for compilation")
        return torch.device("cuda", int(torch.cuda.current_device()))
    assert isinstance(parsed, torch.device)
    if parsed.index is None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA device ordinal cannot be resolved without CUDA")
        return torch.device("cuda", int(torch.cuda.current_device()))
    if torch.cuda.is_available():
        count = int(torch.cuda.device_count())
        if not (0 <= parsed.index < count):
            raise ValueError(
                f"CUDA device ordinal {parsed.index} out of range for {count} visible device(s)"
            )
    return parsed


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when the target device supports SM120/SM121 b12x kernels.

    Delegates to ``b12x._lib.gating.default_is_supported()`` while cleanly
    rejecting booleans, malformed ``"cuda:..."`` strings, and out-of-range
    ordinals (returning ``False`` instead of raising or wrapping).
    """
    try:
        parsed = _parse_cuda_device_for_support(device)
        if parsed is _INVALID_DEVICE:
            return False
        if (
            parsed is not None
            and parsed.index is not None
            and parsed.index >= torch.cuda.device_count()
        ):
            return False
        return bool(default_is_supported(device=parsed))
    except (RuntimeError, ValueError, TypeError):
        return False


class FusedAdaLnModulateNormKernel:
    """Single-launch SM120 CuTe-DSL fused AdaLN / RMSNorm modulation + residual gate."""

    def __init__(
        self,
        *,
        hidden_size: int,
        norm_type: str = "layernorm",
        has_weight: bool = False,
        weight_fp32: bool = False,
        has_scale: bool = True,
        scale_fp32: bool = False,
        has_shift: bool = True,
        shift_fp32: bool = False,
        has_residual_gate: bool = False,
        gate_fp32: bool = False,
        gate_activation: str = "none",
        vectorized: bool = True,
        fast_math: bool = False,
        use_pdl: bool = False,
    ) -> None:
        validate_adaln_geometry(
            hidden_size=hidden_size,
            norm_type=norm_type,
            gate_activation=gate_activation,
            vectorized=vectorized,
        )
        _require_strict_bool(has_weight, name="has_weight")
        _require_strict_bool(weight_fp32, name="weight_fp32")
        _require_strict_bool(has_scale, name="has_scale")
        _require_strict_bool(scale_fp32, name="scale_fp32")
        _require_strict_bool(has_shift, name="has_shift")
        _require_strict_bool(shift_fp32, name="shift_fp32")
        _require_strict_bool(has_residual_gate, name="has_residual_gate")
        _require_strict_bool(gate_fp32, name="gate_fp32")
        _require_strict_bool(fast_math, name="fast_math")
        _require_strict_bool(use_pdl, name="use_pdl")

        self.hidden_size = hidden_size
        self.norm_type = norm_type
        self.has_weight = has_weight
        self.weight_fp32 = weight_fp32 if has_weight else False
        self.has_scale = has_scale
        self.scale_fp32 = scale_fp32 if has_scale else False
        self.has_shift = has_shift
        self.shift_fp32 = shift_fp32 if has_shift else False
        self.has_residual_gate = has_residual_gate
        self.gate_fp32 = gate_fp32 if has_residual_gate else False
        self.gate_activation = gate_activation if has_residual_gate else "none"
        self.vectorized = vectorized
        self.fast_math = fast_math
        self.use_pdl = use_pdl

        if self.vectorized:
            self.packs = self.hidden_size // _PACK_ELEMENTS
            self.threads = min(_MAX_THREADS, max(32, align_up(self.packs, 32)))
            self.pack_items = (self.packs + self.threads - 1) // self.threads
            self.scalar_items = 0
        else:
            self.packs = 0
            self.threads = min(_MAX_THREADS, max(32, align_up(self.hidden_size, 32)))
            self.pack_items = 0
            self.scalar_items = (self.hidden_size + self.threads - 1) // self.threads
        self.warps = self.threads // 32

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        scale: cute.Pointer,
        shift: cute.Pointer,
        residual: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        x_batch_stride_bytes: Int64,
        x_row_stride_bytes: Int64,
        residual_batch_stride_bytes: Int64,
        residual_row_stride_bytes: Int64,
        out_batch_stride_bytes: Int64,
        out_row_stride_bytes: Int64,
        scale_batch_stride_bytes: Int64,
        shift_batch_stride_bytes: Int64,
        gate_batch_stride_bytes: Int64,
        eps: Float32,
        num_tokens: Int32,
        tokens_per_batch: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x,
            weight,
            scale,
            shift,
            residual,
            gate,
            out,
            x_batch_stride_bytes,
            x_row_stride_bytes,
            residual_batch_stride_bytes,
            residual_row_stride_bytes,
            out_batch_stride_bytes,
            out_row_stride_bytes,
            scale_batch_stride_bytes,
            shift_batch_stride_bytes,
            gate_batch_stride_bytes,
            eps,
            tokens_per_batch,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _block_sum(
        self,
        local_val: Float32,
        smem_buf: cute.Tensor,
        lane: Int32,
        warp: Int32,
    ) -> Float32:
        wsum = warp_reduce(local_val, _fadd, width=32)
        if const_expr(self.warps == 1):
            return wsum
        if lane == Int32(0):
            smem_buf[warp] = wsum
        cute.arch.sync_threads()
        v = Float32(0.0)
        if lane < Int32(self.warps):
            v = smem_buf[lane]
        return warp_reduce(v, _fadd, width=32)

    @cute.jit
    def _apply_epilogue_scalar(
        self,
        val: Float32,
        inv_std: Float32,
        w_val: Float32,
        sc_val: Float32,
        sh_val: Float32,
        res_val: Float32,
        gt_val: Float32,
    ) -> Float32:
        y = val * inv_std
        if const_expr(self.has_weight):
            y = y * w_val
        if const_expr(self.has_scale):
            y = y * (Float32(1.0) + sc_val)
        if const_expr(self.has_shift):
            y = y + sh_val
        if const_expr(self.has_residual_gate):
            g = gt_val
            if const_expr(self.gate_activation == "tanh"):
                g = cute.math.tanh(g, fastmath=self.fast_math)
            y = res_val + g * y
        return y

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        scale: cute.Pointer,
        shift: cute.Pointer,
        residual: cute.Pointer,
        gate: cute.Pointer,
        out: cute.Pointer,
        x_batch_stride_bytes: Int64,
        x_row_stride_bytes: Int64,
        residual_batch_stride_bytes: Int64,
        residual_row_stride_bytes: Int64,
        out_batch_stride_bytes: Int64,
        out_row_stride_bytes: Int64,
        scale_batch_stride_bytes: Int64,
        shift_batch_stride_bytes: Int64,
        gate_batch_stride_bytes: Int64,
        eps: Float32,
        tokens_per_batch: Int32,
    ) -> None:
        row = Int32(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = cutlass.memory.SmemAllocator()
        s_red0 = smem.allocate_tensor(
            Float32, cute.make_layout((self.warps,)), byte_alignment=16
        )
        s_red1 = smem.allocate_tensor(
            Float32, cute.make_layout((self.warps,)), byte_alignment=16
        )

        # Under SM120 PDL, wait for prior producer grid stores before any dynamic global access.
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        batch = row // tokens_per_batch
        tok_in_batch = row - batch * tokens_per_batch
        batch64 = Int64(batch)
        tok64 = Int64(tok_in_batch)

        x_addr = (
            get_ptr_as_int64(_flat(x), Int64(0))
            + batch64 * x_batch_stride_bytes
            + tok64 * x_row_stride_bytes
        )
        out_addr = (
            get_ptr_as_int64(_flat(out), Int64(0))
            + batch64 * out_batch_stride_bytes
            + tok64 * out_row_stride_bytes
        )
        weight_addr = get_ptr_as_int64(_flat(weight), Int64(0))
        scale_addr = (
            get_ptr_as_int64(_flat(scale), Int64(0))
            + batch64 * scale_batch_stride_bytes
        )
        shift_addr = (
            get_ptr_as_int64(_flat(shift), Int64(0))
            + batch64 * shift_batch_stride_bytes
        )
        res_addr = (
            get_ptr_as_int64(_flat(residual), Int64(0))
            + batch64 * residual_batch_stride_bytes
            + tok64 * residual_row_stride_bytes
        )
        gate_addr = (
            get_ptr_as_int64(_flat(gate), Int64(0)) + batch64 * gate_batch_stride_bytes
        )

        inv_dim = Float32(self.hidden_size)

        if const_expr(self.vectorized):
            x_reg = cute.make_rmem_tensor((self.pack_items, _PACK_ELEMENTS), Float32)
            local_stat = Float32(0.0)
            for item in cutlass.range_constexpr(self.pack_items):
                pack = tid + Int32(item * self.threads)
                if pack < Int32(self.packs):
                    w0, w1, w2, w3 = ld_global_v4_u32(x_addr + Int64(pack) * Int64(16))
                    vals = _unpack_bf16x8(w0, w1, w2, w3)
                    for k in cutlass.range_constexpr(_PACK_ELEMENTS):
                        v = vals[k]
                        x_reg[item, k] = v
                        if const_expr(self.norm_type == "layernorm"):
                            local_stat = local_stat + v
                        else:
                            local_stat = local_stat + v * v

            if const_expr(self.norm_type == "layernorm"):
                total_sum = self._block_sum(local_stat, s_red0, lane, warp)
                mean = div_rn_f32(total_sum, inv_dim)
                local_var = Float32(0.0)
                for item in cutlass.range_constexpr(self.pack_items):
                    pack = tid + Int32(item * self.threads)
                    if pack < Int32(self.packs):
                        for k in cutlass.range_constexpr(_PACK_ELEMENTS):
                            diff = x_reg[item, k] - mean
                            x_reg[item, k] = diff
                            local_var = local_var + diff * diff
                total_var = self._block_sum(local_var, s_red1, lane, warp)
                inv_std = cute.math.rsqrt(
                    div_rn_f32(total_var, inv_dim) + eps,
                    fastmath=self.fast_math,
                )
            else:
                total_sq = self._block_sum(local_stat, s_red0, lane, warp)
                inv_std = cute.math.rsqrt(
                    div_rn_f32(total_sq, inv_dim) + eps,
                    fastmath=self.fast_math,
                )

            for item in cutlass.range_constexpr(self.pack_items):
                pack = tid + Int32(item * self.threads)
                if pack < Int32(self.packs):
                    w_vec = (Float32(1.0),) * _PACK_ELEMENTS
                    if const_expr(self.has_weight):
                        w_vec = _load_vec8_f32(weight_addr, pack, self.weight_fp32)
                    sc_vec = (Float32(0.0),) * _PACK_ELEMENTS
                    if const_expr(self.has_scale):
                        sc_vec = _load_vec8_f32(scale_addr, pack, self.scale_fp32)
                    sh_vec = (Float32(0.0),) * _PACK_ELEMENTS
                    if const_expr(self.has_shift):
                        sh_vec = _load_vec8_f32(shift_addr, pack, self.shift_fp32)
                    res_vec = (Float32(0.0),) * _PACK_ELEMENTS
                    gt_vec = (Float32(0.0),) * _PACK_ELEMENTS
                    if const_expr(self.has_residual_gate):
                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                            res_addr + Int64(pack) * Int64(16)
                        )
                        res_vec = _unpack_bf16x8(rw0, rw1, rw2, rw3)
                        gt_vec = _load_vec8_f32(gate_addr, pack, self.gate_fp32)

                    out_f32 = cute.make_rmem_tensor((_PACK_ELEMENTS,), Float32)
                    for k in cutlass.range_constexpr(_PACK_ELEMENTS):
                        out_f32[k] = self._apply_epilogue_scalar(
                            x_reg[item, k],
                            inv_std,
                            w_vec[k],
                            sc_vec[k],
                            sh_vec[k],
                            res_vec[k],
                            gt_vec[k],
                        )
                    st_global_v4_u32(
                        out_addr + Int64(pack) * Int64(16),
                        pack_f32x2_to_bf16x2(out_f32[0], out_f32[1]),
                        pack_f32x2_to_bf16x2(out_f32[2], out_f32[3]),
                        pack_f32x2_to_bf16x2(out_f32[4], out_f32[5]),
                        pack_f32x2_to_bf16x2(out_f32[6], out_f32[7]),
                    )
        else:
            x_reg = cute.make_rmem_tensor((self.scalar_items,), Float32)
            local_stat = Float32(0.0)
            for item in cutlass.range_constexpr(self.scalar_items):
                col = tid + Int32(item * self.threads)
                if col < Int32(self.hidden_size):
                    v = Float32(ld_global_bf16(x_addr + Int64(col) * Int64(2)))
                    x_reg[item] = v
                    if const_expr(self.norm_type == "layernorm"):
                        local_stat = local_stat + v
                    else:
                        local_stat = local_stat + v * v

            if const_expr(self.norm_type == "layernorm"):
                total_sum = self._block_sum(local_stat, s_red0, lane, warp)
                mean = div_rn_f32(total_sum, inv_dim)
                local_var = Float32(0.0)
                for item in cutlass.range_constexpr(self.scalar_items):
                    col = tid + Int32(item * self.threads)
                    if col < Int32(self.hidden_size):
                        diff = x_reg[item] - mean
                        x_reg[item] = diff
                        local_var = local_var + diff * diff
                total_var = self._block_sum(local_var, s_red1, lane, warp)
                inv_std = cute.math.rsqrt(
                    div_rn_f32(total_var, inv_dim) + eps,
                    fastmath=self.fast_math,
                )
            else:
                total_sq = self._block_sum(local_stat, s_red0, lane, warp)
                inv_std = cute.math.rsqrt(
                    div_rn_f32(total_sq, inv_dim) + eps,
                    fastmath=self.fast_math,
                )

            for item in cutlass.range_constexpr(self.scalar_items):
                col = tid + Int32(item * self.threads)
                if col < Int32(self.hidden_size):
                    w_val = Float32(1.0)
                    if const_expr(self.has_weight):
                        w_val = _load_scalar_f32(weight_addr, col, self.weight_fp32)
                    sc_val = Float32(0.0)
                    if const_expr(self.has_scale):
                        sc_val = _load_scalar_f32(scale_addr, col, self.scale_fp32)
                    sh_val = Float32(0.0)
                    if const_expr(self.has_shift):
                        sh_val = _load_scalar_f32(shift_addr, col, self.shift_fp32)
                    res_val = Float32(0.0)
                    gt_val = Float32(0.0)
                    if const_expr(self.has_residual_gate):
                        res_val = Float32(
                            ld_global_bf16(res_addr + Int64(col) * Int64(2))
                        )
                        gt_val = _load_scalar_f32(gate_addr, col, self.gate_fp32)
                    out_val = self._apply_epilogue_scalar(
                        x_reg[item],
                        inv_std,
                        w_val,
                        sc_val,
                        sh_val,
                        res_val,
                        gt_val,
                    )
                    st_global_u16(
                        out_addr + Int64(col) * Int64(2),
                        cvt_f32_to_bf16_bits(out_val),
                    )

        # Ensure all CTA global stores complete before releasing dependent PDL grids.
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, kw_only=True)
class FusedAdaLnModulateNormKey:
    device_ordinal: int
    hidden_size: int
    norm_type: str
    has_weight: bool
    weight_fp32: bool
    has_scale: bool
    scale_fp32: bool
    has_shift: bool
    shift_fp32: bool
    has_residual_gate: bool
    gate_fp32: bool
    gate_activation: str
    vectorized: bool
    fast_math: bool
    use_pdl: bool


class CompiledAdaLnModulateNorm:
    """Compiled carrier retaining explicit b12x program keys, ABI pointer specs, and dependencies."""

    __slots__ = (
        "program",
        "key",
        "pointer_specs",
        "__b12x_programs__",
        "__b12x_dependencies__",
    )

    def __init__(
        self,
        program: object,
        key: FusedAdaLnModulateNormKey,
        pointer_specs: tuple[tuple[str, object, int], ...] | None = None,
    ) -> None:
        self.program = program
        self.key = key
        self.pointer_specs = (
            fused_adaln_modulate_norm_pointer_specs(
                has_weight=key.has_weight,
                weight_fp32=key.weight_fp32,
                has_scale=key.has_scale,
                scale_fp32=key.scale_fp32,
                has_shift=key.has_shift,
                shift_fp32=key.shift_fp32,
                has_residual_gate=key.has_residual_gate,
                gate_fp32=key.gate_fp32,
                vectorized=key.vectorized,
            )
            if pointer_specs is None
            else pointer_specs
        )
        attach_programs(self, program)


_PROGRAM_CACHE: dict[FusedAdaLnModulateNormKey, CompiledAdaLnModulateNorm] = {}
_PROGRAM_CACHE_LOCK = threading.Lock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


def clear_caches() -> None:
    """Clear compiled AdaLN-modulate-norm program cache entries."""
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


def fused_adaln_modulate_norm_pointer_specs(
    *,
    has_weight: bool,
    weight_fp32: bool,
    has_scale: bool,
    scale_fp32: bool,
    has_shift: bool,
    shift_fp32: bool,
    has_residual_gate: bool,
    gate_fp32: bool,
    vectorized: bool,
) -> tuple[tuple[str, object, int], ...]:
    """Canonical 7-pointer ABI specification ``(name, cute_dtype, assumed_align)``."""
    bf16_align = 16 if vectorized else 2

    def _opt(active: bool, is_fp32: bool) -> tuple[object, int]:
        if not active:
            return (BFloat16, bf16_align)
        if is_fp32:
            return (Float32, 16 if vectorized else 4)
        return (BFloat16, bf16_align)

    w_dt, w_al = _opt(has_weight, weight_fp32)
    sc_dt, sc_al = _opt(has_scale, scale_fp32)
    sh_dt, sh_al = _opt(has_shift, shift_fp32)
    gt_dt, gt_al = _opt(has_residual_gate, gate_fp32)
    return (
        ("x", BFloat16, bf16_align),
        ("weight", w_dt, w_al),
        ("scale", sc_dt, sc_al),
        ("shift", sh_dt, sh_al),
        ("residual", BFloat16, bf16_align),
        ("gate", gt_dt, gt_al),
        ("out", BFloat16, bf16_align),
    )


def compile_fused_adaln_modulate_norm(
    *,
    hidden_size: int,
    norm_type: str = "layernorm",
    has_weight: bool = False,
    weight_fp32: bool = False,
    has_scale: bool = True,
    scale_fp32: bool = False,
    has_shift: bool = True,
    shift_fp32: bool = False,
    has_residual_gate: bool = False,
    gate_fp32: bool = False,
    gate_activation: str = "none",
    vectorized: bool = True,
    fast_math: bool = False,
    use_pdl: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> CompiledAdaLnModulateNorm:
    """Compile and cache ``FusedAdaLnModulateNormKernel`` for a static configuration.

    Note: ``vectorized`` defaults to ``True``, whereas ``fused_adaln_modulate_norm``
    selects ``vectorized=False`` whenever any active tensor pointer or stride is not
    16-byte aligned. Pre-compile with ``vectorized=False`` before CUDA-graph capture
    if launching on unaligned slices.
    """
    validate_adaln_geometry(
        hidden_size=hidden_size,
        norm_type=norm_type,
        gate_activation=gate_activation,
        vectorized=vectorized,
    )
    _require_strict_bool(has_weight, name="has_weight")
    _require_strict_bool(weight_fp32, name="weight_fp32")
    _require_strict_bool(has_scale, name="has_scale")
    _require_strict_bool(scale_fp32, name="scale_fp32")
    _require_strict_bool(has_shift, name="has_shift")
    _require_strict_bool(shift_fp32, name="shift_fp32")
    _require_strict_bool(has_residual_gate, name="has_residual_gate")
    _require_strict_bool(gate_fp32, name="gate_fp32")
    _require_strict_bool(fast_math, name="fast_math")
    _require_strict_bool(use_pdl, name="use_pdl")

    dev = _normalize_cuda_device(device)
    assert dev.index is not None

    eff_weight_fp32 = weight_fp32 if has_weight else False
    eff_scale_fp32 = scale_fp32 if has_scale else False
    eff_shift_fp32 = shift_fp32 if has_shift else False
    eff_gate_fp32 = gate_fp32 if has_residual_gate else False
    eff_gate_act = gate_activation if has_residual_gate else "none"

    key = FusedAdaLnModulateNormKey(
        device_ordinal=int(dev.index),
        hidden_size=hidden_size,
        norm_type=norm_type,
        has_weight=has_weight,
        weight_fp32=eff_weight_fp32,
        has_scale=has_scale,
        scale_fp32=eff_scale_fp32,
        has_shift=has_shift,
        shift_fp32=eff_shift_fp32,
        has_residual_gate=has_residual_gate,
        gate_fp32=eff_gate_fp32,
        gate_activation=eff_gate_act,
        vectorized=vectorized,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )
    is_planning = planning()
    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            retain_program_carriers(cached)
            for prog in program_keys(cached):
                record_program(prog, cached)
            return cached

    entry = FusedAdaLnModulateNormKernel(
        hidden_size=hidden_size,
        norm_type=norm_type,
        has_weight=has_weight,
        weight_fp32=eff_weight_fp32,
        has_scale=has_scale,
        scale_fp32=eff_scale_fp32,
        has_shift=has_shift,
        shift_fp32=eff_shift_fp32,
        has_residual_gate=has_residual_gate,
        gate_fp32=eff_gate_fp32,
        gate_activation=eff_gate_act,
        vectorized=vectorized,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=entry,
        cache_key=key,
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
                "fused_adaln_modulate_norm encountered a compile cache miss during "
                "CUDA Graph capture; pre-compile via "
                "compile_fused_adaln_modulate_norm(...) before capturing"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        pointer_specs = fused_adaln_modulate_norm_pointer_specs(
            has_weight=has_weight,
            weight_fp32=eff_weight_fp32,
            has_scale=has_scale,
            scale_fp32=eff_scale_fp32,
            has_shift=has_shift,
            shift_fp32=eff_shift_fp32,
            has_residual_gate=has_residual_gate,
            gate_fp32=eff_gate_fp32,
            vectorized=vectorized,
        )
        fake_ptrs = tuple(
            make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)
            for _, dtype, align in pointer_specs
        )
        raw_program = b12x_compile(
            entry,
            *fake_ptrs,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(1e-6),
            Int32(1),
            Int32(1),
            cu_stream,
            compile_spec=KernelCompileSpec.from_key(
                FUSED_ADALN_MODULATE_NORM_COMPILE_ID,
                FUSED_ADALN_MODULATE_NORM_COMPILE_VERSION,
                (
                    hidden_size,
                    norm_type,
                    has_weight,
                    eff_weight_fp32,
                    has_scale,
                    eff_scale_fp32,
                    has_shift,
                    eff_shift_fp32,
                    has_residual_gate,
                    eff_gate_fp32,
                    eff_gate_act,
                    vectorized,
                    fast_math,
                    use_pdl,
                ),
            ),
        )
        carrier = CompiledAdaLnModulateNorm(raw_program, key, pointer_specs)
        if not is_planning and not compile_only_launches_enabled():
            load_programs(carrier)

    if not is_planning:
        with _PROGRAM_CACHE_LOCK:
            carrier = _PROGRAM_CACHE.setdefault(key, carrier)
    retain_program_carriers(carrier)
    for prog in program_keys(carrier):
        record_program(prog, carrier)
    return carrier


def _check_tensor_layout(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {tensor.dtype}")
    if tensor.numel() == 0:
        return
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must have unit inner stride, got stride {tensor.stride()}"
        )
    align = tensor.element_size()
    if tensor.data_ptr() % align != 0:
        raise ValueError(f"{name} base pointer must be {align}-byte aligned")
    span = 1
    for size, stride in sorted(
        zip(tensor.shape, tensor.stride(), strict=True), key=lambda pair: pair[1]
    ):
        if size > 1:
            if stride < span:
                raise ValueError(f"{name} must have non-overlapping positive strides")
            span += (size - 1) * stride


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    start = t.data_ptr()
    end = start + t.element_size()
    for dim, stride in zip(t.shape, t.stride(), strict=True):
        if dim > 1:
            end += (dim - 1) * stride * t.element_size()
    return (start, end)


def _spans_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return False
    return a[0] < b[1] and b[0] < a[1]


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if ``a`` and ``b`` may share any storage byte."""
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.device != b.device:
        return False
    if not _spans_overlap(_tensor_byte_span(a), _tensor_byte_span(b)):
        return False
    # Exact disjointness for 2D/3D inner-column slices sharing identical outer strides (e.g. chunk()).
    if (
        a.ndim in (2, 3)
        and b.ndim == a.ndim
        and a.shape[:-1] == b.shape[:-1]
        and a.stride(-1) == 1
        and b.stride(-1) == 1
    ):
        outer_a = tuple(
            a.stride(i) * a.element_size() for i in range(a.ndim - 1) if a.shape[i] > 1
        )
        outer_b = tuple(
            b.stride(i) * b.element_size() for i in range(b.ndim - 1) if b.shape[i] > 1
        )
        if outer_a == outer_b and outer_a:
            min_outer = min(outer_a)
            rb_a = a.shape[-1] * a.element_size()
            rb_b = b.shape[-1] * b.element_size()
            if min_outer > 0 and rb_a <= min_outer and rb_b <= min_outer:
                if all(s % min_outer == 0 for s in outer_a):
                    mod_diff = (b.data_ptr() - a.data_ptr()) % min_outer
                    if rb_a <= mod_diff and mod_diff + rb_b <= min_outer:
                        return False
    return True


def _is_exact_same_layout_alias(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.data_ptr() != b.data_ptr() or a.shape != b.shape or a.dtype != b.dtype:
        return False
    for size, sa, sb in zip(a.shape, a.stride(), b.stride(), strict=True):
        if size > 1 and sa != sb:
            return False
    return True


def _check_aliasing(
    *,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    residual: torch.Tensor | None,
    gate: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """Allow exact in-place aliasing of ``out`` with ``x`` or ``residual`` only.

    Partial overlaps with ``x`` or ``residual`` and any overlap with broadcast
    parameters (``weight``, ``scale``, ``shift``, ``gate``) are rejected.
    """
    if _tensors_overlap(out, x) and not _is_exact_same_layout_alias(out, x):
        raise ValueError(
            "out may alias x only as an exact same-shape same-stride in-place buffer, "
            "not partially"
        )
    if (
        residual is not None
        and _tensors_overlap(out, residual)
        and not _is_exact_same_layout_alias(out, residual)
    ):
        raise ValueError(
            "out may alias residual only as an exact same-shape same-stride in-place "
            "buffer, not partially"
        )
    for name, param in (
        ("weight", weight),
        ("scale", scale),
        ("shift", shift),
        ("gate", gate),
    ):
        if param is not None and _tensors_overlap(out, param):
            raise ValueError(
                f"out must not alias broadcast parameter {name} (cross-CTA data race)"
            )


def _resolve_modulation_tensor(
    name: str,
    tensor: torch.Tensor | None,
    *,
    batch_size: int,
    hidden_size: int,
    device: torch.device,
) -> int:
    """Validate one modulation tensor and return its batch stride in bytes."""
    if tensor is None:
        return 0
    _check_tensor_layout(
        name,
        tensor,
        device=device,
        dtypes=(torch.bfloat16, torch.float32),
    )
    if tensor.ndim == 1:
        if tensor.shape != (hidden_size,):
            raise ValueError(
                f"{name} 1D shape must be ({hidden_size},), got {tuple(tensor.shape)}"
            )
        return 0
    if tensor.ndim == 2:
        b_mod, d_mod = int(tensor.shape[0]), int(tensor.shape[1])
        if d_mod != hidden_size:
            raise ValueError(
                f"{name} hidden dim {d_mod} does not match hidden_size {hidden_size}"
            )
        if b_mod not in (1, batch_size):
            raise ValueError(
                f"{name} batch dim {b_mod} must match batch_size {batch_size} or 1"
            )
        return 0 if b_mod <= 1 else int(tensor.stride(0)) * int(tensor.element_size())
    if tensor.ndim == 3:
        b_mod, s_mod, d_mod = (
            int(tensor.shape[0]),
            int(tensor.shape[1]),
            int(tensor.shape[2]),
        )
        if s_mod != 1 or d_mod != hidden_size:
            raise ValueError(
                f"{name} 3D shape must be (B_or_1, 1, {hidden_size}), "
                f"got {tuple(tensor.shape)}"
            )
        if b_mod not in (1, batch_size):
            raise ValueError(
                f"{name} batch dim {b_mod} must match batch_size {batch_size} or 1"
            )
        return 0 if b_mod <= 1 else int(tensor.stride(0)) * int(tensor.element_size())
    raise ValueError(
        f"{name} must have rank 1, 2, or 3, got shape {tuple(tensor.shape)}"
    )


def _infer_batch_and_seq(
    x: torch.Tensor,
    *,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    gate: torch.Tensor | None,
    tokens_per_batch: int | None,
) -> tuple[int, int, int, int]:
    """Return ``(batch_size, seq_len, total_tokens, hidden_size)`` with full validation."""
    if x.ndim not in (2, 3):
        raise ValueError(
            f"x must be rank-2 [M, D] or rank-3 [B, S, D], got shape {tuple(x.shape)}"
        )
    hidden_size = int(x.shape[-1])
    _require_strict_int(
        hidden_size, name="hidden_size", min_value=1, max_value=MAX_HIDDEN_SIZE
    )

    if x.ndim == 3:
        batch_size = int(x.shape[0])
        seq_len = int(x.shape[1])
        total_tokens = batch_size * seq_len
        if tokens_per_batch is not None:
            tpb = _require_strict_int(
                tokens_per_batch, name="tokens_per_batch", min_value=0
            )
            if tpb != seq_len:
                raise ValueError(
                    f"tokens_per_batch ({tpb}) must match x.shape[1] ({seq_len}) for 3D input"
                )
        if total_tokens >= 2**31:
            raise ValueError(
                f"total tokens B*S ({total_tokens}) exceeds Int32 grid_x domain"
            )
        return batch_size, seq_len, total_tokens, hidden_size

    # Rank-2 flattened [M, D]
    total_tokens = int(x.shape[0])
    if total_tokens >= 2**31:
        raise ValueError(f"num_tokens ({total_tokens}) exceeds Int32 grid_x domain")

    if tokens_per_batch is not None:
        seq_len = _require_strict_int(
            tokens_per_batch, name="tokens_per_batch", min_value=1
        )
        if total_tokens == 0:
            return 0, seq_len, 0, hidden_size
        if total_tokens % seq_len != 0:
            raise ValueError(
                f"num_tokens ({total_tokens}) must be divisible by "
                f"tokens_per_batch ({seq_len})"
            )
        batch_size = total_tokens // seq_len
        return batch_size, seq_len, total_tokens, hidden_size

    inferred_b: int | None = None
    for name, mod in (("scale", scale), ("shift", shift), ("gate", gate)):
        if mod is None or mod.ndim == 1:
            continue
        if mod.ndim not in (2, 3):
            raise ValueError(
                f"{name} must have rank 1, 2, or 3, got shape {tuple(mod.shape)}"
            )
        b_mod = int(mod.shape[0])
        if b_mod == 0:
            if total_tokens != 0:
                raise ValueError(
                    f"{name} has batch dim 0 for non-empty input ({total_tokens} tokens)"
                )
            inferred_b = 0
        elif b_mod > 1:
            if inferred_b is not None and inferred_b != b_mod:
                raise ValueError(
                    f"inconsistent modulation batch sizes: {inferred_b} vs {b_mod} ({name})"
                )
            inferred_b = b_mod

    if total_tokens == 0:
        return (0 if inferred_b is None else inferred_b), 0, 0, hidden_size
    if inferred_b is None:
        return 1, total_tokens, total_tokens, hidden_size
    if total_tokens % inferred_b != 0:
        raise ValueError(
            f"num_tokens ({total_tokens}) must be divisible by modulation "
            f"batch size ({inferred_b})"
        )
    return inferred_b, total_tokens // inferred_b, total_tokens, hidden_size


def _extract_token_strides_bytes(
    tensor: torch.Tensor, *, batch_size: int, seq_len: int
) -> tuple[int, int]:
    """Return ``(batch_stride_bytes, row_stride_bytes)`` with size-1 dims zeroed."""
    elem = int(tensor.element_size())
    if tensor.ndim == 3:
        b_stride = 0 if batch_size <= 1 else int(tensor.stride(0)) * elem
        r_stride = 0 if seq_len <= 1 else int(tensor.stride(1)) * elem
        return b_stride, r_stride
    row_stride = int(tensor.stride(0)) * elem
    b_stride = 0 if batch_size <= 1 else seq_len * row_stride
    r_stride = 0 if seq_len <= 1 else row_stride
    return b_stride, r_stride


def fused_adaln_modulate_norm(
    x: torch.Tensor,
    *,
    norm_type: str = "layernorm",
    weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    gate_activation: str = "none",
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
    tokens_per_batch: int | None = None,
    fast_math: bool = False,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Execute single-launch SM120 fused AdaLN / RMSNorm modulation (+ optional residual gate).

    Preconditions:
      - Capture-safe for CUDA Graphs once pre-compiled via
        ``compile_fused_adaln_modulate_norm(...)`` with caller-owned ``out``
        (zero allocations, zero host syncs, capture-time cache misses fail closed).
      - ``out`` may alias ``x`` or ``residual`` only as an exact same-shape,
        same-stride in-place buffer; partial overlaps and broadcast-parameter
        aliases are rejected.
    """
    if type(norm_type) is not str or norm_type not in SUPPORTED_NORM_TYPES:
        raise ValueError(
            f"norm_type must be one of {SUPPORTED_NORM_TYPES}, got {norm_type!r}"
        )
    if (
        type(gate_activation) is not str
        or gate_activation not in SUPPORTED_GATE_ACTIVATIONS
    ):
        raise ValueError(
            f"gate_activation must be one of {SUPPORTED_GATE_ACTIVATIONS}, "
            f"got {gate_activation!r}"
        )
    _require_strict_bool(fast_math, name="fast_math")
    _require_strict_bool(use_pdl, name="use_pdl")
    eps_f = _require_eps(eps)

    if (residual is None) != (gate is None):
        raise ValueError(
            "residual and gate must be provided together (both None or both tensors)"
        )

    batch_size, seq_len, total_tokens, hidden_size = _infer_batch_and_seq(
        x,
        scale=scale,
        shift=shift,
        gate=gate,
        tokens_per_batch=tokens_per_batch,
    )

    device = x.device
    if device.type != "cuda":
        raise ValueError(f"CUDA device required, got {device!r}")

    _check_tensor_layout("x", x, device=device, dtypes=(torch.bfloat16,))
    if weight is not None:
        if weight.ndim != 1 or weight.shape != (hidden_size,):
            raise ValueError(
                f"weight must have shape ({hidden_size},), got {tuple(weight.shape)}"
            )
        _check_tensor_layout(
            "weight", weight, device=device, dtypes=(torch.bfloat16, torch.float32)
        )
    if residual is not None:
        if residual.shape != x.shape:
            raise ValueError(
                f"residual shape {tuple(residual.shape)} must match x shape {tuple(x.shape)}"
            )
        _check_tensor_layout(
            "residual", residual, device=device, dtypes=(torch.bfloat16,)
        )

    if out is None:
        out_tensor = torch.empty_like(x)
    else:
        if out.shape != x.shape:
            raise ValueError(
                f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}"
            )
        _check_tensor_layout("out", out, device=device, dtypes=(torch.bfloat16,))
        out_tensor = out

    scale_batch_stride_bytes = _resolve_modulation_tensor(
        "scale",
        scale,
        batch_size=batch_size,
        hidden_size=hidden_size,
        device=device,
    )
    shift_batch_stride_bytes = _resolve_modulation_tensor(
        "shift",
        shift,
        batch_size=batch_size,
        hidden_size=hidden_size,
        device=device,
    )
    gate_batch_stride_bytes = _resolve_modulation_tensor(
        "gate",
        gate,
        batch_size=batch_size,
        hidden_size=hidden_size,
        device=device,
    )

    _check_aliasing(
        x=x,
        weight=weight,
        scale=scale,
        shift=shift,
        residual=residual,
        gate=gate,
        out=out_tensor,
    )

    if total_tokens == 0:
        return out_tensor

    x_batch_stride_bytes, x_row_stride_bytes = _extract_token_strides_bytes(
        x, batch_size=batch_size, seq_len=seq_len
    )
    out_batch_stride_bytes, out_row_stride_bytes = _extract_token_strides_bytes(
        out_tensor, batch_size=batch_size, seq_len=seq_len
    )
    if residual is not None:
        res_batch_stride_bytes, res_row_stride_bytes = _extract_token_strides_bytes(
            residual, batch_size=batch_size, seq_len=seq_len
        )
    else:
        res_batch_stride_bytes, res_row_stride_bytes = 0, 0

    has_weight = weight is not None
    weight_fp32 = bool(weight is not None and weight.dtype == torch.float32)
    has_scale = scale is not None
    scale_fp32 = bool(scale is not None and scale.dtype == torch.float32)
    has_shift = shift is not None
    shift_fp32 = bool(shift is not None and shift.dtype == torch.float32)
    has_residual_gate = residual is not None
    gate_fp32 = bool(gate is not None and gate.dtype == torch.float32)

    active_tensors = [x, out_tensor]
    for opt_t in (weight, scale, shift, residual, gate):
        if opt_t is not None:
            active_tensors.append(opt_t)
    strides_for_align = (
        x_batch_stride_bytes,
        x_row_stride_bytes,
        out_batch_stride_bytes,
        out_row_stride_bytes,
        res_batch_stride_bytes,
        res_row_stride_bytes,
        scale_batch_stride_bytes,
        shift_batch_stride_bytes,
        gate_batch_stride_bytes,
    )
    vectorized = (
        (hidden_size % _PACK_ELEMENTS == 0)
        and all((t.data_ptr() & 15) == 0 for t in active_tensors)
        and all((s & 15) == 0 for s in strides_for_align)
    )

    carrier = compile_fused_adaln_modulate_norm(
        hidden_size=hidden_size,
        norm_type=norm_type,
        has_weight=has_weight,
        weight_fp32=weight_fp32,
        has_scale=has_scale,
        scale_fp32=scale_fp32,
        has_shift=has_shift,
        shift_fp32=shift_fp32,
        has_residual_gate=has_residual_gate,
        gate_fp32=gate_fp32,
        gate_activation=gate_activation,
        vectorized=vectorized,
        fast_math=fast_math,
        use_pdl=use_pdl,
        device=device,
    )

    tensors = (
        x,
        weight if weight is not None else x,
        scale if scale is not None else x,
        shift if shift is not None else x,
        residual if residual is not None else x,
        gate if gate is not None else x,
        out_tensor,
    )
    ptrs = tuple(
        make_ptr(
            dtype,
            tensor.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=align,
        )
        for (_, dtype, align), tensor in zip(
            carrier.pointer_specs, tensors, strict=True
        )
    )

    with torch.cuda.device(device):
        run_compiled(
            carrier.program,
            (
                *ptrs,
                Int64(x_batch_stride_bytes),
                Int64(x_row_stride_bytes),
                Int64(res_batch_stride_bytes),
                Int64(res_row_stride_bytes),
                Int64(out_batch_stride_bytes),
                Int64(out_row_stride_bytes),
                Int64(scale_batch_stride_bytes),
                Int64(shift_batch_stride_bytes),
                Int64(gate_batch_stride_bytes),
                Float32(eps_f),
                Int32(total_tokens),
                Int32(seq_len),
                current_cuda_stream(),
            ),
        )
    return out_tensor


__all__ = [
    "CompiledAdaLnModulateNorm",
    "FUSED_ADALN_MODULATE_NORM_COMPILE_ID",
    "FUSED_ADALN_MODULATE_NORM_COMPILE_VERSION",
    "FusedAdaLnModulateNormKernel",
    "FusedAdaLnModulateNormKey",
    "MAX_HIDDEN_SIZE",
    "SUPPORTED_GATE_ACTIVATIONS",
    "SUPPORTED_NORM_TYPES",
    "clear_caches",
    "compile_fused_adaln_modulate_norm",
    "fused_adaln_modulate_norm",
    "fused_adaln_modulate_norm_pointer_specs",
    "is_supported",
    "validate_adaln_geometry",
]
