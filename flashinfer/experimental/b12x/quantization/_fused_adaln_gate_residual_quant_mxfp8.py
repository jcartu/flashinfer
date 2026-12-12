# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120 gated residual, norm, AdaLN, and MXFP8 quantization."""

from __future__ import annotations

from dataclasses import dataclass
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
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    pow2_ceil_ue8m0,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_u16,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache, retain_program_carriers
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_ID = (
    "quantization.fused_adaln_gate_residual_quant_mxfp8"
)
FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_VERSION = 1
MXFP8_BLOCK_SIZE = 32
MXFP8_ROW_TILE = 128
MXFP8_K_TILE = 4
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_SCALE_LAYOUTS = ("linear", "swizzled")
_PDL_ENV_VAR = "B12X_FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_PDL"
_CUDA_ORDINAL_RE = re.compile(r"\Acuda:(0|[1-9][0-9]{0,2})\Z")
_MAX_DEVICE_ORDINAL = 127
_MAX_I32 = (1 << 31) - 1
_MAX_HIDDEN_SIZE = 65536
_MAX_F32 = 3.4028234663852886e38
_MAX_SINGLE_PASS_STEPS = 4
_PROGRAM_CACHE: dict[tuple[object, ...], object] = {}
_PROGRAM_CACHE_LOCK = threading.RLock()
register_program_cache(_PROGRAM_CACHE, lock=_PROGRAM_CACHE_LOCK)


@dsl_user_op
def _sqrt_rn_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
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


def _require_strict_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _require_strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_dtype(dtype: Any, name: str = "dtype") -> torch.dtype:
    if dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"{name} must be BF16 or FP16, got {dtype!r}")
    return dtype


def _cutlass_dtype(dtype: torch.dtype):
    return BFloat16 if dtype is torch.bfloat16 else Float16


def _dtype_tag(dtype: torch.dtype) -> str:
    return "bf16" if dtype is torch.bfloat16 else "fp16"


def _validate_hidden_size(hidden_size: Any) -> int:
    value = _require_strict_int(hidden_size, "hidden_size", min_value=32)
    if value % 32 or value > _MAX_HIDDEN_SIZE:
        raise ValueError(
            f"hidden_size must be a multiple of 32 in [32, {_MAX_HIDDEN_SIZE}]"
        )
    return value


def _validate_eps(eps: Any) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("eps must be a real scalar")
    value = float(eps)
    if not 2.0**-126 <= value <= _MAX_F32:
        raise ValueError("eps must be a positive normal FP32 value")
    return value


def _validate_scale_layout(scale_layout: Any) -> str:
    if scale_layout not in SUPPORTED_SCALE_LAYOUTS:
        raise ValueError(f"scale_layout must be one of {SUPPORTED_SCALE_LAYOUTS}")
    return scale_layout


def _select_warps(hidden_size: int) -> int:
    if hidden_size <= 256:
        return 1
    if hidden_size <= 512:
        return 2
    if hidden_size <= 1024:
        return 4
    if hidden_size <= 2048:
        return 8
    return 16


def mxfp8_scale_shape(
    num_rows: int, hidden_size: int, *, scale_layout: str = "linear"
) -> tuple[int, ...]:
    rows = _require_strict_int(num_rows, "num_rows")
    groups = _validate_hidden_size(hidden_size) // 32
    if _validate_scale_layout(scale_layout) == "linear":
        return rows, groups
    return ((rows + 127) // 128) * 128, ((groups + 3) // 4) * 4


def mxfp8_scale_nbytes(
    num_rows: int, hidden_size: int, *, scale_layout: str = "linear"
) -> int:
    shape = mxfp8_scale_shape(num_rows, hidden_size, scale_layout=scale_layout)
    return shape[0] * shape[1]


def _parse_cuda_device_for_gating(device: Any) -> tuple[bool, int | None]:
    if device is None or device == "cuda":
        return True, None
    if isinstance(device, bool):
        return False, None
    if type(device) is int:
        ok = 0 <= device <= _MAX_DEVICE_ORDINAL
        return ok, device if ok else None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return False, None
        ordinal = device.index
        if ordinal is not None and not 0 <= ordinal <= _MAX_DEVICE_ORDINAL:
            return False, None
        return True, ordinal
    if isinstance(device, str):
        match = _CUDA_ORDINAL_RE.fullmatch(device)
        if match is None:
            return False, None
        ordinal = int(match.group(1))
        ok = ordinal <= _MAX_DEVICE_ORDINAL
        return ok, ordinal if ok else None
    return False, None


def is_supported(device: torch.device | str | int | None = None) -> bool:
    valid, ordinal = _parse_cuda_device_for_gating(device)
    if not valid or not torch.cuda.is_available():
        return False
    try:
        count = int(torch.cuda.device_count())
        if count <= 0 or (ordinal is not None and ordinal >= count):
            return False
        target = torch.device("cuda", ordinal) if ordinal is not None else None
        return bool(default_is_supported(target))
    except Exception:
        return False


def _resolve_use_pdl(use_pdl: bool | None, device: torch.device) -> bool:
    if use_pdl is None:
        return bool(
            sm120_consumer_pdl_enabled(device, env_var=_PDL_ENV_VAR, default=False)
        )
    return _require_strict_bool(use_pdl, "use_pdl")


def _resolve_compile_device(device: Any) -> tuple[torch.device, int]:
    valid, ordinal = _parse_cuda_device_for_gating(device)
    if not valid:
        raise ValueError(f"invalid CUDA device specification: {device!r}")
    if ordinal is None:
        ordinal = int(torch.cuda.current_device())
    elif torch.cuda.is_available() and ordinal >= int(torch.cuda.device_count()):
        raise ValueError(f"CUDA device ordinal {ordinal} is out of range")
    return torch.device("cuda", ordinal), ordinal


def clear_caches() -> None:
    with _PROGRAM_CACHE_LOCK:
        _PROGRAM_CACHE.clear()


class FusedAdaLnGateResidualQuantMxfp8Kernel:
    """One-CTA-per-row fused DiT inter-sublayer boundary kernel."""

    def __init__(
        self,
        *,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        norm_mode: str = "rms",
        has_bias_1d: bool = False,
        has_weight: bool = False,
        has_bias: bool = False,
        modulate: bool = False,
        scale_layout: str = "linear",
        use_pdl: bool = False,
        fast_math: bool = False,
    ) -> None:
        self.hidden_size = _validate_hidden_size(hidden_size)
        self.dtype = _require_dtype(dtype)
        self.elem_type = _cutlass_dtype(dtype)
        self.is_bf16 = dtype is torch.bfloat16
        if norm_mode not in ("rms", "layer"):
            raise ValueError("norm_mode must be rms or layer")
        self.norm_mode = norm_mode
        self.has_bias_1d = _require_strict_bool(has_bias_1d, "has_bias_1d")
        self.has_weight = _require_strict_bool(has_weight, "has_weight")
        self.has_bias = _require_strict_bool(has_bias, "has_bias")
        self.modulate = _require_strict_bool(modulate, "modulate")
        self.scale_layout = _validate_scale_layout(scale_layout)
        self.is_swizzled = scale_layout == "swizzled"
        self.use_pdl = _require_strict_bool(use_pdl, "use_pdl")
        self.fast_math = _require_strict_bool(fast_math, "fast_math")
        self.groups_k = hidden_size // 32
        self.k_tiles = (self.groups_k + 3) // 4
        self.warps = _select_warps(hidden_size)
        self.threads = self.warps * 32
        self.block_merge_steps = (self.warps - 1).bit_length()
        self.elems_per_step = self.threads * 8
        self.num_steps = (hidden_size + self.elems_per_step - 1) // self.elems_per_step
        self.single_pass = self.num_steps <= _MAX_SINGLE_PASS_STEPS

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
        out_q_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        eps: Float32,
        num_rows: Int32,
        gate_seq_len: Int32,
        mod_seq_len: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            residual_ptr,
            sublayer_ptr,
            gate_ptr,
            bias_1d_ptr,
            residual_out_ptr,
            weight_ptr,
            bias_ptr,
            next_scale_ptr,
            next_shift_ptr,
            out_q_ptr,
            out_sf_ptr,
            eps,
            num_rows,
            gate_seq_len,
            mod_seq_len,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _load_8(self, base_addr: Int64, elem_off: Int64):
        byte_addr = base_addr + elem_off * Int64(2)
        values = cute.make_rmem_tensor((8,), Float32)
        if (byte_addr & Int64(15)) == Int64(0):
            w0, w1, w2, w3 = ld_global_v4_u32(byte_addr)
            words = cute.make_rmem_tensor((4,), Uint32)
            words[0] = w0
            words[1] = w1
            words[2] = w2
            words[3] = w3
            for pair in cutlass.range_constexpr(4):
                word = words[pair]
                if const_expr(self.is_bf16):
                    values[pair * 2] = u32_as_f32(word << Uint32(16))
                    values[pair * 2 + 1] = u32_as_f32(word & Uint32(0xFFFF0000))
                else:
                    lo, hi = f16x2_to_f32x2(word)
                    values[pair * 2] = lo
                    values[pair * 2 + 1] = hi
        else:
            for index in cutlass.range_constexpr(8):
                raw = Uint32(ld_global_u16(byte_addr + Int64(index * 2)))
                if const_expr(self.is_bf16):
                    values[index] = u32_as_f32(raw << Uint32(16))
                else:
                    lo, _ = f16x2_to_f32x2(raw)
                    values[index] = lo
        return (
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
        )

    @cute.jit
    def _joined_8(
        self,
        residual_base: Int64,
        sublayer_base: Int64,
        gate_base: Int64,
        bias_1d_base: Int64,
        row_off: Int64,
        gate_off: Int64,
        col: Int32,
    ):
        r0, r1, r2, r3, r4, r5, r6, r7 = self._load_8(
            residual_base, row_off + Int64(col)
        )
        s0, s1, s2, s3, s4, s5, s6, s7 = self._load_8(
            sublayer_base, row_off + Int64(col)
        )
        g0, g1, g2, g3, g4, g5, g6, g7 = self._load_8(gate_base, gate_off + Int64(col))
        b0 = b1 = b2 = b3 = b4 = b5 = b6 = b7 = Float32(0.0)
        if const_expr(self.has_bias_1d):
            b0, b1, b2, b3, b4, b5, b6, b7 = self._load_8(bias_1d_base, Int64(col))
        return (
            r0 + g0 * (s0 + b0),
            r1 + g1 * (s1 + b1),
            r2 + g2 * (s2 + b2),
            r3 + g3 * (s3 + b3),
            r4 + g4 * (s4 + b4),
            r5 + g5 * (s5 + b5),
            r6 + g6 * (s6 + b6),
            r7 + g7 * (s7 + b7),
        )

    @cute.jit
    def _store_8_residual(self, base_addr: Int64, elem_off: Int64, values) -> None:
        if const_expr(self.is_bf16):
            p0 = pack_f32x2_to_bf16x2(values[0], values[1])
            p1 = pack_f32x2_to_bf16x2(values[2], values[3])
            p2 = pack_f32x2_to_bf16x2(values[4], values[5])
            p3 = pack_f32x2_to_bf16x2(values[6], values[7])
        else:
            p0 = pack_f32x2_to_f16x2(values[0], values[1])
            p1 = pack_f32x2_to_f16x2(values[2], values[3])
            p2 = pack_f32x2_to_f16x2(values[4], values[5])
            p3 = pack_f32x2_to_f16x2(values[6], values[7])
        byte_addr = base_addr + elem_off * Int64(2)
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
            for index in cutlass.range_constexpr(4):
                st_global_u8(
                    addr + Int64(index),
                    Uint8((packed >> Uint32(index * 8)) & Uint32(0xFF)),
                )

    @cute.jit
    def _store_scale_u32(
        self, sf_base: Int64, row: Int32, group0: Int32, packed: Uint32
    ) -> None:
        if const_expr(self.is_swizzled):
            offset = (
                Int64(row >> Int32(7)) * Int64(self.k_tiles * 512)
                + Int64(group0 >> Int32(2)) * Int64(512)
                + Int64((row & Int32(31)) * 16 + ((row >> Int32(5)) & Int32(3)) * 4)
            )
        else:
            offset = Int64(row) * Int64(self.groups_k) + Int64(group0)
        self._store_u32_or_bytes(sf_base + offset, packed)

    @cute.kernel
    def kernel(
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
        out_q_ptr: cute.Pointer,
        out_sf_ptr: cute.Pointer,
        eps: Float32,
        num_rows: Int32,
        gate_seq_len: Int32,
        mod_seq_len: Int32,
    ) -> None:
        row = Int32(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        smem = cutlass.memory.SmemAllocator()
        s_count = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), 16)
        s_anchor = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), 16)
        s_dmean = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), 16)
        s_m2 = smem.allocate_tensor(Float32, cute.make_layout((self.warps,)), 16)
        s_stats = smem.allocate_tensor(Float32, cute.make_layout((3,)), 16)
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        residual_base = Int64(residual_ptr.toint())
        sublayer_base = Int64(sublayer_ptr.toint())
        gate_base = Int64(gate_ptr.toint())
        bias_1d_base = Int64(bias_1d_ptr.toint())
        residual_out_base = Int64(residual_out_ptr.toint())
        weight_base = Int64(weight_ptr.toint())
        bias_base = Int64(bias_ptr.toint())
        next_scale_base = Int64(next_scale_ptr.toint())
        next_shift_base = Int64(next_shift_ptr.toint())
        q_base = Int64(out_q_ptr.toint())
        sf_base = Int64(out_sf_ptr.toint())
        row_off = Int64(row) * Int64(self.hidden_size)
        gate_off = Int64(row // gate_seq_len) * Int64(self.hidden_size)
        mod_off = Int64(row // mod_seq_len) * Int64(self.hidden_size)
        h_cache = cute.make_rmem_tensor(
            (self.num_steps * 8 if self.single_pass else 1,), Float32
        )

        t_count = Float32(0.0)
        t_anchor = Float32(0.0)
        t_sum = Float32(0.0)
        t_sum2 = Float32(0.0)
        for step in cutlass.range_constexpr(self.num_steps):
            col = Int32(step * self.elems_per_step) + tid * Int32(8)
            if col < Int32(self.hidden_size):
                h = self._joined_8(
                    residual_base,
                    sublayer_base,
                    gate_base,
                    bias_1d_base,
                    row_off,
                    gate_off,
                    col,
                )
                if const_expr(self.single_pass):
                    for index in cutlass.range_constexpr(8):
                        h_cache[step * 8 + index] = h[index]
                if const_expr(self.norm_mode == "rms"):
                    for index in cutlass.range_constexpr(8):
                        t_sum = t_sum + h[index] * h[index]
                else:
                    if t_count == Float32(0.0):
                        t_anchor = h[0]
                    local_sum = Float32(0.0)
                    local_sum2 = Float32(0.0)
                    for index in cutlass.range_constexpr(8):
                        shifted = h[index] - t_anchor
                        local_sum = local_sum + shifted
                        local_sum2 = local_sum2 + shifted * shifted
                    t_sum = t_sum + local_sum
                    t_sum2 = t_sum2 + local_sum2
                    t_count = t_count + Float32(8.0)

        row_anchor = Float32(0.0)
        row_dmean = Float32(0.0)
        row_rstd = Float32(0.0)
        if const_expr(self.norm_mode == "rms"):
            total = t_sum
            for offset in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=16 >> offset)
            if lane == Int32(0):
                s_count[warp] = total
            cute.arch.sync_threads()
            square_sum = Float32(0.0)
            for index in cutlass.range_constexpr(self.warps):
                square_sum = square_sum + s_count[index]
            if const_expr(self.fast_math):
                row_rstd = cute.math.rsqrt(
                    square_sum * Float32(1.0 / self.hidden_size) + eps, fastmath=True
                )
            else:
                mean_square = div_rn_f32(square_sum, Float32(self.hidden_size))
                row_rstd = div_rn_f32(Float32(1.0), _sqrt_rn_f32(mean_square + eps))
        else:
            t_dmean = Float32(0.0)
            t_m2 = Float32(0.0)
            if t_count > Float32(0.0):
                if const_expr(self.fast_math):
                    t_dmean = t_sum * cute.arch.rcp_approx(t_count)
                else:
                    t_dmean = div_rn_f32(t_sum, t_count)
                t_m2 = fmax_f32(t_sum2 - t_sum * t_dmean, Float32(0.0))
            w_count, w_anchor, w_dmean, w_m2 = t_count, t_anchor, t_dmean, t_m2
            for stage in cutlass.range_constexpr(5):
                offset = 16 >> stage
                o_count = cute.arch.shuffle_sync_down(w_count, offset=offset)
                o_anchor = cute.arch.shuffle_sync_down(w_anchor, offset=offset)
                o_dmean = cute.arch.shuffle_sync_down(w_dmean, offset=offset)
                o_m2 = cute.arch.shuffle_sync_down(w_m2, offset=offset)
                if lane < Int32(offset):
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
            if const_expr(self.warps == 1):
                if lane == Int32(0):
                    if const_expr(self.fast_math):
                        variance = fmax_f32(
                            w_m2 * Float32(1.0 / self.hidden_size), Float32(0.0)
                        )
                        row_rstd = cute.math.rsqrt(variance + eps, fastmath=True)
                    else:
                        variance = fmax_f32(
                            div_rn_f32(w_m2, Float32(self.hidden_size)), Float32(0.0)
                        )
                        row_rstd = div_rn_f32(
                            Float32(1.0), _sqrt_rn_f32(variance + eps)
                        )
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
                cute.arch.sync_threads()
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
                    for stage in cutlass.range_constexpr(self.block_merge_steps):
                        offset = (self.warps >> 1) >> stage
                        o_count = cute.arch.shuffle_sync_down(b_count, offset=offset)
                        o_anchor = cute.arch.shuffle_sync_down(b_anchor, offset=offset)
                        o_dmean = cute.arch.shuffle_sync_down(b_dmean, offset=offset)
                        o_m2 = cute.arch.shuffle_sync_down(b_m2, offset=offset)
                        if lane < Int32(offset):
                            b_count, b_anchor, b_dmean, b_m2 = _chan_merge_pair(
                                b_count,
                                b_anchor,
                                b_dmean,
                                b_m2,
                                o_count,
                                o_anchor,
                                o_dmean,
                                o_m2,
                                self.fast_math,
                            )
                    if lane == Int32(0):
                        if const_expr(self.fast_math):
                            variance = fmax_f32(
                                b_m2 * Float32(1.0 / self.hidden_size), Float32(0.0)
                            )
                            rstd = cute.math.rsqrt(variance + eps, fastmath=True)
                        else:
                            variance = fmax_f32(
                                div_rn_f32(b_m2, Float32(self.hidden_size)),
                                Float32(0.0),
                            )
                            rstd = div_rn_f32(
                                Float32(1.0), _sqrt_rn_f32(variance + eps)
                            )
                        s_stats[0] = b_anchor
                        s_stats[1] = b_dmean
                        s_stats[2] = rstd
                cute.arch.sync_threads()
                row_anchor = Float32(s_stats[0])
                row_dmean = Float32(s_stats[1])
                row_rstd = Float32(s_stats[2])

        subgroup_lane = lane & Int32(3)
        half_lane0 = (lane >> Int32(4)) << Int32(4)
        for step in cutlass.range_constexpr(self.num_steps):
            col = Int32(step * self.elems_per_step) + tid * Int32(8)
            in_bounds = col < Int32(self.hidden_size)
            y = cute.make_rmem_tensor((8,), Float32)
            for index in cutlass.range_constexpr(8):
                y[index] = Float32(0.0)
            if in_bounds:
                if const_expr(self.single_pass):
                    h = (
                        h_cache[step * 8 + 0],
                        h_cache[step * 8 + 1],
                        h_cache[step * 8 + 2],
                        h_cache[step * 8 + 3],
                        h_cache[step * 8 + 4],
                        h_cache[step * 8 + 5],
                        h_cache[step * 8 + 6],
                        h_cache[step * 8 + 7],
                    )
                else:
                    h = self._joined_8(
                        residual_base,
                        sublayer_base,
                        gate_base,
                        bias_1d_base,
                        row_off,
                        gate_off,
                        col,
                    )
                self._store_8_residual(residual_out_base, row_off + Int64(col), h)
                for index in cutlass.range_constexpr(8):
                    if const_expr(self.norm_mode == "rms"):
                        y[index] = h[index] * row_rstd
                    else:
                        y[index] = ((h[index] - row_anchor) - row_dmean) * row_rstd
                if const_expr(self.has_weight):
                    w = self._load_8(weight_base, Int64(col))
                    for index in cutlass.range_constexpr(8):
                        y[index] = y[index] * w[index]
                if const_expr(self.has_bias):
                    b = self._load_8(bias_base, Int64(col))
                    for index in cutlass.range_constexpr(8):
                        y[index] = y[index] + b[index]
                if const_expr(self.modulate):
                    sc = self._load_8(next_scale_base, mod_off + Int64(col))
                    sh = self._load_8(next_shift_base, mod_off + Int64(col))
                    for index in cutlass.range_constexpr(8):
                        y[index] = y[index] * (Float32(1.0) + sc[index]) + sh[index]

            amax = Float32(0.0)
            for index in cutlass.range_constexpr(8):
                amax = fmax_f32(amax, fabs_f32(y[index]))
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
            _, scale_byte = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
            if amax == Float32(0.0):
                scale_byte = Uint32(0)
            elif scale_byte > Uint32(254):
                scale_byte = Uint32(254)
            inv_scale = _ue8m0_inv_scale_exact(scale_byte)
            if in_bounds:
                q0 = cvt_f32x4_to_e4m3x4(
                    y[0] * inv_scale,
                    y[1] * inv_scale,
                    y[2] * inv_scale,
                    y[3] * inv_scale,
                )
                q1 = cvt_f32x4_to_e4m3x4(
                    y[4] * inv_scale,
                    y[5] * inv_scale,
                    y[6] * inv_scale,
                    y[7] * inv_scale,
                )
                q_addr = q_base + row_off + Int64(col)
                if (q_addr & Int64(7)) == Int64(0):
                    st_global_v2_u32(q_addr, q0, q1)
                else:
                    self._store_u32_or_bytes(q_addr, q0)
                    self._store_u32_or_bytes(q_addr + Int64(4), q1)
            sb0 = scale_byte & Uint32(0xFF)
            sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
            sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
            sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
            packed = (
                sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
            )
            group = col >> Int32(5)
            half_group0 = (
                Int32(step * self.elems_per_step)
                + (warp * Int32(32) + half_lane0) * Int32(8)
            ) >> Int32(5)
            if const_expr(self.is_swizzled):
                if half_group0 < Int32(self.groups_k) and (lane & Int32(15)) == Int32(
                    0
                ):
                    self._store_scale_u32(sf_base, row, half_group0, packed)
            else:
                if half_group0 + Int32(3) < Int32(self.groups_k):
                    if (lane & Int32(15)) == Int32(0):
                        self._store_scale_u32(sf_base, row, half_group0, packed)
                elif in_bounds and subgroup_lane == Int32(0):
                    scale_offset = Int64(row) * Int64(self.groups_k) + Int64(group)
                    st_global_u8(sf_base + scale_offset, Uint8(sb0))

        if const_expr(self.is_swizzled):
            if row == Int32(0):
                remainder = num_rows & Int32(127)
                if remainder != Int32(0):
                    pad_rows = Int32(128) - remainder
                    pad_total = pad_rows * Int32(self.k_tiles)
                    index = tid
                    while index < pad_total:
                        row_delta = index // Int32(self.k_tiles)
                        tile_k = index - row_delta * Int32(self.k_tiles)
                        pad_row = num_rows + row_delta
                        pad_offset = (
                            Int64(num_rows >> Int32(7)) * Int64(self.k_tiles * 512)
                            + Int64(tile_k) * Int64(512)
                            + Int64(
                                (pad_row & Int32(31)) * 16
                                + ((pad_row >> Int32(5)) & Int32(3)) * 4
                            )
                        )
                        self._store_u32_or_bytes(sf_base + pad_offset, Uint32(0))
                        index = index + Int32(self.threads)
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class _CompiledAdaLnGateResidualQuantMxfp8:
    compiled: object
    use_pdl: bool
    fast_math: bool
    compile_spec: KernelCompileSpec

    def __call__(self, *args: Any) -> Any:
        return run_compiled(self.compiled, args)


def _make_fake_compile_pointers(dtype: torch.dtype) -> tuple[cute.Pointer, ...]:
    elem_type = _cutlass_dtype(dtype)
    native = tuple(
        make_ptr(elem_type, 16, cute.AddressSpace.gmem, assumed_align=2)
        for _ in range(9)
    )
    return native + tuple(
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1) for _ in range(2)
    )


def _compile_device(
    *,
    device: torch.device,
    device_ordinal: int,
    hidden_size: int,
    dtype: torch.dtype,
    norm_mode: str,
    has_bias_1d: bool,
    has_weight: bool,
    has_bias: bool,
    modulate: bool,
    scale_layout: str,
    use_pdl: bool,
    fast_math: bool,
    stream: cuda.CUstream | None = None,
) -> _CompiledAdaLnGateResidualQuantMxfp8:
    spec_tuple = (
        int(hidden_size),
        _dtype_tag(dtype),
        str(norm_mode),
        bool(has_bias_1d),
        bool(has_weight),
        bool(has_bias),
        bool(modulate),
        str(scale_layout),
        bool(use_pdl),
        bool(fast_math),
    )
    key = (int(device_ordinal), *spec_tuple)
    is_deferred = planning() or compile_only_launches_enabled()
    if not is_deferred:
        with _PROGRAM_CACHE_LOCK:
            cached = _PROGRAM_CACHE.get(key)
        if cached is not None:
            for program in program_keys(cached):
                record_program(program, cached.compiled)
            retain_program_carriers(cached)
            return cached
    if not planning() and not is_supported(device):
        raise RuntimeError(
            "fused_adaln_gate_residual_quant_mxfp8 requires an SM120/SM121 CUDA device"
        )
    with torch.cuda.device(device):
        if not is_deferred:
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing and stream is not None:
                result, status = cuda.cuStreamIsCapturing(stream)
                capturing = (
                    result != cuda.CUresult.CUDA_SUCCESS
                    or status
                    != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
                )
            if capturing:
                raise RuntimeError(
                    "compile cache miss during CUDA Graph capture; pre-compile first"
                )
        kernel = FusedAdaLnGateResidualQuantMxfp8Kernel(
            hidden_size=hidden_size,
            dtype=dtype,
            norm_mode=norm_mode,
            has_bias_1d=has_bias_1d,
            has_weight=has_weight,
            has_bias=has_bias,
            modulate=modulate,
            scale_layout=scale_layout,
            use_pdl=use_pdl,
            fast_math=fast_math,
        )
        compile_spec = KernelCompileSpec.from_key(
            FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_ID,
            FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_VERSION,
            spec_tuple,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=compile_spec
        )
        compiled = b12x_compile(
            kernel,
            *_make_fake_compile_pointers(dtype),
            Float32(1.0e-6),
            Int32(1),
            Int32(1),
            Int32(1),
            current_cuda_stream() if stream is None else stream,
            compile_spec=compile_spec,
        )
    carrier = _CompiledAdaLnGateResidualQuantMxfp8(
        compiled=compiled,
        use_pdl=use_pdl,
        fast_math=fast_math,
        compile_spec=compile_spec,
    )
    attach_programs(carrier, compiled)
    if is_deferred:
        return carrier
    load_programs(carrier)
    with _PROGRAM_CACHE_LOCK:
        existing = _PROGRAM_CACHE.setdefault(key, carrier)
    for program in program_keys(existing):
        record_program(program, existing.compiled)
    retain_program_carriers(existing)
    return existing


def compile_fused_adaln_gate_residual_quant_mxfp8(
    *,
    hidden_size: int,
    dtype: torch.dtype = torch.bfloat16,
    norm_mode: str = "rms",
    has_bias_1d: bool = False,
    has_weight: bool = False,
    has_bias: bool = False,
    modulate: bool = False,
    scale_layout: str = "linear",
    use_pdl: bool | None = None,
    fast_math: bool = False,
    device: torch.device | str | int | None = None,
    stream: cuda.CUstream | None = None,
) -> _CompiledAdaLnGateResidualQuantMxfp8:
    width = _validate_hidden_size(hidden_size)
    _require_dtype(dtype)
    if norm_mode not in ("rms", "layer"):
        raise ValueError("norm_mode must be rms or layer")
    for name, value in (
        ("has_bias_1d", has_bias_1d),
        ("has_weight", has_weight),
        ("has_bias", has_bias),
        ("modulate", modulate),
        ("fast_math", fast_math),
    ):
        _require_strict_bool(value, name)
    layout = _validate_scale_layout(scale_layout)
    dev, ordinal = _resolve_compile_device(device)
    carrier = _compile_device(
        device=dev,
        device_ordinal=ordinal,
        hidden_size=width,
        dtype=dtype,
        norm_mode=norm_mode,
        has_bias_1d=has_bias_1d,
        has_weight=has_weight,
        has_bias=has_bias,
        modulate=modulate,
        scale_layout=layout,
        use_pdl=_resolve_use_pdl(use_pdl, dev),
        fast_math=fast_math,
        stream=stream,
    )
    if planning() or compile_only_launches_enabled():
        retain_program_carriers(carrier)
    return carrier


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    start = tensor.data_ptr()
    end = start + tensor.element_size()
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if size > 1:
            end += (size - 1) * stride * tensor.element_size()
    return start, end


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    a, b = _tensor_byte_span(left), _tensor_byte_span(right)
    return a is not None and b is not None and a[0] < b[1] and b[0] < a[1]


def _exact_same_buffer(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.dtype is right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
        and left.data_ptr() == right.data_ptr()
    )


def _check_contiguous_cuda(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.device != device or tensor.dtype != dtype:
        raise ValueError(f"{name} must match the input device and dtype")
    if tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}")


def _validate_swizzled_scale_tensor(
    out_sf: torch.Tensor, *, num_rows: int, hidden_size: int
) -> None:
    groups = hidden_size // 32
    m_tiles, k_tiles = (num_rows + 127) // 128, (groups + 3) // 4
    nbytes = m_tiles * k_tiles * 512
    if tuple(out_sf.shape) == (32, 4, m_tiles, 4, k_tiles, 1):
        expected = (16, 4, k_tiles * 512, 1, 512, nbytes)
        if num_rows == 0 or out_sf.stride() == expected:
            return
        raise ValueError("out_sf 6D MMA view has a noncanonical stride")
    if not out_sf.is_contiguous():
        raise ValueError("out_sf must be contiguous or a canonical 6D MMA view")
    accepted = (
        (m_tiles * 128, k_tiles * 4),
        (1, m_tiles, k_tiles, 32, 4, 4),
        (m_tiles, k_tiles, 32, 4, 4),
        (nbytes,),
    )
    if tuple(out_sf.shape) not in accepted:
        raise ValueError("out_sf has an invalid swizzled shape")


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
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
) -> None:
    inputs = [
        ("residual", residual),
        ("sublayer", sublayer),
        ("gate", gate),
        ("bias_1d", bias_1d),
        ("weight", weight),
        ("bias", bias),
        ("next_scale", next_scale),
        ("next_shift", next_shift),
    ]
    for out_name, output in (
        ("residual_out", residual_out),
        ("out_q", out_q),
        ("out_sf", out_sf),
    ):
        for in_name, source in inputs:
            if source is None or not _tensors_overlap(output, source):
                continue
            if out_name == "residual_out" and in_name == "residual":
                if _exact_same_buffer(output, source):
                    continue
            raise ValueError(f"{out_name} must not overlap input {in_name}")
    if _tensors_overlap(residual_out, out_q) or _tensors_overlap(residual_out, out_sf):
        raise ValueError("residual_out must not overlap quantized outputs")
    if _tensors_overlap(out_q, out_sf):
        raise ValueError("out_q and out_sf must not overlap")


def fused_adaln_gate_residual_quant_mxfp8(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    bias_1d: torch.Tensor | None = None,
    norm_mode: str = "rms",
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    eps: float = 1.0e-6,
    scale_layout: str = "linear",
    scale_dtype: torch.dtype = torch.uint8,
    use_pdl: bool | None = None,
    fast_math: bool = False,
    stream: cuda.CUstream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``residual_out, float8_e4m3fn values, ue8m0 scales``."""
    if not isinstance(residual, torch.Tensor) or residual.device.type != "cuda":
        raise ValueError("residual must be a CUDA tensor")
    if not isinstance(sublayer, torch.Tensor):
        raise TypeError("sublayer must be a torch.Tensor")
    if residual.ndim != 2 or sublayer.shape != residual.shape:
        raise ValueError("residual and sublayer must have matching [M, D] shapes")
    dtype = _require_dtype(residual.dtype, "residual.dtype")
    rows, width = int(residual.shape[0]), _validate_hidden_size(int(residual.shape[1]))
    if rows > _MAX_I32:
        raise ValueError("num_rows exceeds the Int32 launch domain")
    if norm_mode not in ("rms", "layer"):
        raise ValueError("norm_mode must be rms or layer")
    layout = _validate_scale_layout(scale_layout)
    eps = _validate_eps(eps)
    _require_strict_bool(fast_math, "fast_math")
    if scale_dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("scale_dtype must be uint8 or float8_e8m0fnu")
    if (next_scale is None) != (next_shift is None):
        raise ValueError("next_scale and next_shift must be supplied together")
    device = residual.device
    _check_contiguous_cuda(
        "residual", residual, device=device, shape=(rows, width), dtype=dtype
    )
    _check_contiguous_cuda(
        "sublayer", sublayer, device=device, shape=(rows, width), dtype=dtype
    )
    if not isinstance(gate, torch.Tensor):
        raise TypeError("gate must be a torch.Tensor")
    if gate.ndim != 2 or gate.shape[1] != width:
        raise ValueError("gate must have shape [B, D] or [M, D]")
    gate_rows = int(gate.shape[0])
    _check_contiguous_cuda(
        "gate", gate, device=device, shape=(gate_rows, width), dtype=dtype
    )
    if rows and (gate_rows <= 0 or rows % gate_rows):
        raise ValueError("gate batch rows must divide residual rows")
    for name, value in (("bias_1d", bias_1d), ("weight", weight), ("bias", bias)):
        if value is not None:
            _check_contiguous_cuda(
                name, value, device=device, shape=(width,), dtype=dtype
            )
    mod_rows = rows
    if next_scale is not None:
        if not isinstance(next_scale, torch.Tensor) or not isinstance(
            next_shift, torch.Tensor
        ):
            raise TypeError("next_scale and next_shift must be torch.Tensor instances")
        if next_scale.ndim != 2 or next_scale.shape[1] != width:
            raise ValueError("next_scale and next_shift must be [B, D] or [M, D]")
        mod_rows = int(next_scale.shape[0])
        if next_shift.shape != next_scale.shape:
            raise ValueError("next_scale and next_shift must have matching shapes")
        for name, value in (("next_scale", next_scale), ("next_shift", next_shift)):
            _check_contiguous_cuda(
                name, value, device=device, shape=(mod_rows, width), dtype=dtype
            )
        if rows and (mod_rows <= 0 or rows % mod_rows):
            raise ValueError("modulation batch rows must divide residual rows")
    if residual_out is None:
        residual_out = torch.empty_like(residual)
    else:
        _check_contiguous_cuda(
            "residual_out",
            residual_out,
            device=device,
            shape=(rows, width),
            dtype=dtype,
        )
    if out_q is None:
        out_q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
    else:
        _check_contiguous_cuda(
            "out_q",
            out_q,
            device=device,
            shape=(rows, width),
            dtype=torch.float8_e4m3fn,
        )
    if out_sf is None:
        out_sf = torch.empty(
            mxfp8_scale_shape(rows, width, scale_layout=layout),
            dtype=scale_dtype,
            device=device,
        )
    else:
        if not isinstance(out_sf, torch.Tensor):
            raise TypeError("out_sf must be a torch.Tensor")
        if out_sf.device != device or out_sf.dtype != scale_dtype:
            raise ValueError("out_sf must match the requested device and scale dtype")
        if layout == "linear":
            expected = mxfp8_scale_shape(rows, width, scale_layout=layout)
            if tuple(out_sf.shape) != expected or not out_sf.is_contiguous():
                raise ValueError(f"out_sf must be contiguous with shape {expected}")
        else:
            _validate_swizzled_scale_tensor(out_sf, num_rows=rows, hidden_size=width)
    _check_aliasing(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        bias_1d=bias_1d,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        out_q=out_q,
        out_sf=out_sf,
    )
    if rows == 0:
        return residual_out, out_q, out_sf

    ordinal = int(device.index)
    norm_device = torch.device("cuda", ordinal)
    pdl = _resolve_use_pdl(use_pdl, norm_device)
    compiled = _compile_device(
        device=norm_device,
        device_ordinal=ordinal,
        hidden_size=width,
        dtype=dtype,
        norm_mode=norm_mode,
        has_bias_1d=bias_1d is not None,
        has_weight=weight is not None,
        has_bias=bias is not None,
        modulate=next_scale is not None,
        scale_layout=layout,
        use_pdl=pdl,
        fast_math=fast_math,
        stream=stream,
    )
    if planning() or compile_only_launches_enabled():
        retain_program_carriers(compiled)
        return residual_out, out_q, out_sf
    elem_type = _cutlass_dtype(dtype)

    def native_ptr(value: torch.Tensor | None) -> cute.Pointer:
        return make_ptr(
            elem_type,
            16 if value is None else value.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=2,
        )

    with torch.cuda.device(norm_device):
        compiled(
            native_ptr(residual),
            native_ptr(sublayer),
            native_ptr(gate),
            native_ptr(bias_1d),
            native_ptr(residual_out),
            native_ptr(weight),
            native_ptr(bias),
            native_ptr(next_scale),
            native_ptr(next_shift),
            make_ptr(Uint8, out_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(Uint8, out_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=1),
            Float32(eps),
            Int32(rows),
            Int32(rows // gate_rows),
            Int32(rows // mod_rows),
            current_cuda_stream() if stream is None else stream,
        )
    return residual_out, out_q, out_sf


__all__ = [
    "FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_ID",
    "FUSED_ADALN_GATE_RESIDUAL_QUANT_MXFP8_COMPILE_VERSION",
    "FusedAdaLnGateResidualQuantMxfp8Kernel",
    "MXFP8_BLOCK_SIZE",
    "MXFP8_K_TILE",
    "MXFP8_ROW_TILE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_SCALE_LAYOUTS",
    "clear_caches",
    "compile_fused_adaln_gate_residual_quant_mxfp8",
    "fused_adaln_gate_residual_quant_mxfp8",
    "is_supported",
    "mxfp8_scale_nbytes",
    "mxfp8_scale_shape",
]
