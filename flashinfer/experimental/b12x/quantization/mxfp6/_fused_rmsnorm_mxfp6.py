# SPDX-License-Identifier: Apache-2.0
"""SM120 fused RMSNorm + block-32 MXFP6 (E3M2/E2M3) quantization kernel.

Single-launch CuTe-DSL kernel fusing:
  1. Optional residual add (BF16: ``h = bf16(f32(x) + f32(residual))``) with
     optional ``residual_out`` store (exact in-place aliasing supported).
  2. Pure-FP64 RMSNorm reduction (sum-of-squares, warp/block reduction, mean,
     and inverse RMS in IEEE FP64 when ``fast_math=False``) with BF16 or FP32
     affine weight and optional BF16 ``normed_out`` store.
  3. Inline block-32 MXFP6 (E3M2/E2M3) quantization producing the exact
     one-code-per-byte ``mxf8f6f4`` byte-container layout and swizzled UE8M0
     blockscaled-SFA layout matching ``bf16_to_fp6_small_m`` and
     ``bf16_to_fp6_tma`` bit-for-bit.
  4. Optional fused per-row dynamic global-scale recipe (row amax, ``gs_r``,
     in-register BF16 pre-scale, ``inv_gs_out``) or scalar ``global_scale``,
     plus optional GEMM epilogue ``alpha_out = 1 / (gs * w_gscale)``.
  5. Built-in SM120 Programmatic Dependent Launch (PDL):
     ``griddepcontrol_wait()`` at entry before any global access, and
     ``sync_threads()`` followed by ``griddepcontrol_launch_dependents()`` at
     epilogue after all global stores.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.cute.typing import AddressSpace
import torch

from b12x._lib import gating as _gating
from b12x._lib.compile_plan import (
    attach_programs,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
    run_compiled,
)
from b12x._lib.fp6 import (
    FLOAT6_E2M3_MAX,
    FLOAT6_E3M2_MAX,
    SF_VEC_SIZE_FP6,
    cvt_e2m3x8_f32,
    cvt_e3m2x8_f32,
    fp6_block_ue8m0_exact,
    mx_gs_numerator,
    mxfp6_swizzled_scale_offset,
    ue8m0_output_scale_exact,
)
from b12x._lib.intrinsics.math import (
    align_up,
    cvt_f32_to_bf16_bits,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u8,
    st_global_u16,
    st_global_u64,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import block_reduce, warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
)
from b12x._lib.utils.pointers import make_ptr

Fp6ActFormat = Literal["e3m2", "e2m3"]
SUPPORTED_FORMATS: tuple[str, ...] = ("e3m2", "e2m3")

_TILE_M = 128
_SF_VEC_SIZE = SF_VEC_SIZE_FP6  # 32
_ELEMS_PER_LANE = 8  # 16 bytes (1 x 128-bit load) per lane; 4 lanes = 32-elem block
_MAX_THREADS_PER_CTA = 256
_MAX_REG_CHUNKS = 8  # Up to 256 * 8 * 8 = 16384 hidden elements cached in registers
_MAX_GRID_X = 65535
_MAX_HIDDEN_SIZE = 1 << 24
_MAX_ROWS = (1 << 31) - 1 - _MAX_GRID_X
_KERNEL_CACHE_VERSION = 1

_GS_NUMERATOR = {fmt: mx_gs_numerator(fmt) for fmt in SUPPORTED_FORMATS}
_FMT_MAX = {
    "e3m2": FLOAT6_E3M2_MAX,
    "e2m3": FLOAT6_E2M3_MAX,
}

_EXEC_CACHE_LOCK = threading.RLock()
_EXEC_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_EXEC_CACHE, lock=_EXEC_CACHE_LOCK)


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    multiple_of: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    if multiple_of is not None and value % multiple_of != 0:
        raise ValueError(f"{name} must be a multiple of {multiple_of}, got {value}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} must be a float (not bool), got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return result


def _require_fmt(fmt: object) -> str:
    if not isinstance(fmt, str) or fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"fmt must be one of {SUPPORTED_FORMATS}, got {fmt!r}")
    return fmt


def _select_threads_per_cta(hidden_size: int) -> int:
    """Choose warp-multiple thread count (32..256) with 8 elements per lane."""
    needed_warps = (hidden_size + 255) // 256
    if needed_warps <= 1:
        return 32
    if needed_warps <= 2:
        return 64
    if needed_warps <= 4:
        return 128
    return _MAX_THREADS_PER_CTA


def _validate_mode_flags(
    *,
    has_residual: bool,
    write_residual_out: bool,
    per_row_gs: bool,
    has_global_scale: bool,
) -> None:
    if write_residual_out and not has_residual:
        raise ValueError("write_residual_out=True requires has_residual=True")
    if per_row_gs and has_global_scale:
        raise ValueError(
            "per_row_gs=True computes dynamic per-row global scales and cannot "
            "be combined with has_global_scale=True"
        )


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    return start, start + int(tensor.nbytes)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.nbytes == 0 or b.nbytes == 0:
        return False
    a0, a1 = _tensor_byte_span(a)
    b0, b1 = _tensor_byte_span(b)
    return a0 < b1 and b0 < a1


def _tensors_exact_alias(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device == b.device and a.data_ptr() == b.data_ptr() and a.nbytes == b.nbytes
    )


def _resolve_device_ordinal(device: torch.device | int | str | None) -> int:
    if isinstance(device, bool):
        raise TypeError("device must not be a bool")
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"device ordinal must be non-negative, got {device}")
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"CUDA device required, got {dev}")
    return int(torch.cuda.current_device()) if dev.index is None else int(dev.index)


def is_supported(device: torch.device | int | str | None = None) -> bool:
    """Return True on SM120/SM121 with ``nvidia-cutlass-dsl >= 4.6.0``.

    Delegates to :func:`b12x._lib.gating.default_is_supported` while rejecting
    ``bool`` values and out-of-range CUDA ordinals cleanly without raising.
    """
    if isinstance(device, bool):
        return False
    try:
        # Torch device indices can wrap before the runtime sees the ordinal.
        if isinstance(device, str) and device.startswith("cuda:"):
            ordinal = device[5:]
            if not ordinal.isdecimal():
                return False
            device = int(ordinal)
        if isinstance(device, int):
            if not 0 <= device < torch.cuda.device_count():
                return False
            device = torch.device("cuda", device)
        if device is not None:
            device = torch.device(device)
            if device.type != "cuda" or (
                device.index is not None
                and not 0 <= device.index < torch.cuda.device_count()
            ):
                return False
        return bool(_gating.default_is_supported(device))
    except (RuntimeError, AssertionError, ValueError, TypeError, OverflowError):
        return False


def mxfp6_scale_storage_size(m: int, k: int) -> int:
    """Flat UE8M0 swizzled scale byte count for logical ``(m, k)``."""
    m = _require_int(m, "m", min_value=1, max_value=_MAX_ROWS)
    k = _require_int(
        k,
        "k",
        min_value=_SF_VEC_SIZE,
        max_value=_MAX_HIDDEN_SIZE,
        multiple_of=_SF_VEC_SIZE,
    )
    return align_up(m, _TILE_M) * align_up(k // _SF_VEC_SIZE, 4)


@dataclass
class FusedRmsNormMxfp6Outputs:
    """Caller-owned output tensors for :func:`fused_rmsnorm_mxfp6`."""

    codes: torch.Tensor
    scales: torch.Tensor
    normed_out: torch.Tensor | None = None
    residual_out: torch.Tensor | None = None
    alpha_out: torch.Tensor | None = None
    inv_gs_out: torch.Tensor | None = None


def allocate_fused_rmsnorm_mxfp6_outputs(
    m: int,
    k: int,
    *,
    device: torch.device | int | str = "cuda",
    write_normed_out: bool = False,
    write_residual_out: bool = False,
    per_row_gs: bool = True,
    has_alpha: bool = True,
    pad_rows: bool = True,
    zero_init: bool = True,
) -> FusedRmsNormMxfp6Outputs:
    """Allocate contiguous 16-byte-aligned output buffers for ``(m, k)``.

    When ``pad_rows=True`` (default), ``codes`` has shape
    ``(align_up(m, 128), k)`` matching ``allocate_bf16_to_fp6_tma_outputs`` in
    ``emit="bytes"`` mode. ``scales`` always has flat size
    ``align_up(m, 128) * align_up(k // 32, 4)`` for the swizzled blockscaled
    SFA layout.
    """
    m = _require_int(m, "m", min_value=1, max_value=_MAX_ROWS)
    k = _require_int(
        k,
        "k",
        min_value=_SF_VEC_SIZE,
        max_value=_MAX_HIDDEN_SIZE,
        multiple_of=_SF_VEC_SIZE,
    )
    write_normed_out = _require_bool(write_normed_out, "write_normed_out")
    write_residual_out = _require_bool(write_residual_out, "write_residual_out")
    per_row_gs = _require_bool(per_row_gs, "per_row_gs")
    has_alpha = _require_bool(has_alpha, "has_alpha")
    pad_rows = _require_bool(pad_rows, "pad_rows")
    zero_init = _require_bool(zero_init, "zero_init")
    if isinstance(device, bool):
        raise TypeError("device must not be a bool")

    rows_pad = align_up(m, _TILE_M)
    cols_pad_sf = align_up(k // _SF_VEC_SIZE, 4)
    code_rows = rows_pad if pad_rows else m
    if not zero_init and (rows_pad != m or cols_pad_sf * _SF_VEC_SIZE != k):
        raise ValueError(
            "zero_init=False requires padding-aligned m (m % 128 == 0) and "
            f"k (k % 128 == 0); got m={m}, k={k}"
        )
    alloc = torch.zeros if zero_init else torch.empty
    codes = alloc((code_rows, k), dtype=torch.uint8, device=device)
    scales = alloc((rows_pad * cols_pad_sf,), dtype=torch.uint8, device=device)
    normed_out = (
        torch.empty((m, k), dtype=torch.bfloat16, device=device)
        if write_normed_out
        else None
    )
    residual_out = (
        torch.empty((m, k), dtype=torch.bfloat16, device=device)
        if write_residual_out
        else None
    )
    alpha_out = (
        torch.empty((1,), dtype=torch.float32, device=device) if has_alpha else None
    )
    inv_gs_out = (
        torch.empty((m,), dtype=torch.bfloat16, device=device) if per_row_gs else None
    )
    return FusedRmsNormMxfp6Outputs(
        codes=codes,
        scales=scales,
        normed_out=normed_out,
        residual_out=residual_out,
        alpha_out=alpha_out,
        inv_gs_out=inv_gs_out,
    )


@cute.jit
def _pack_bf16x2_ieee(v0: Float32, v1: Float32) -> Uint32:
    """Pack two float32 values into one bf16x2 u32 using IEEE round-to-nearest."""
    lo = cvt_f32_to_bf16_bits(v0)
    hi = cvt_f32_to_bf16_bits(v1)
    return lo | (hi << Uint32(16))


@cute.jit
def _unpack_bf16x2(word: Uint32) -> tuple[Float32, Float32]:
    """Unpack one bf16x2 u32 into two exact float32 values."""
    return u32_as_f32(word << Uint32(16)), u32_as_f32(word & Uint32(0xFFFF0000))


class FusedRmsNormMxfp6Kernel:
    """Single-launch SM120 CuTe-DSL fused RMSNorm + MXFP6 quantization kernel.

    One CTA processes one row per grid-stride iteration. Within each row, each
    4-lane subgroup owns one 32-element MXFP6 block (8 contiguous elements per
    lane = 16-byte coalesced vector loads and 8-byte coalesced byte-container
    stores). For ``hidden_size <= 16384``, input rows are cached in registers
    as packed ``bf16x2`` words so global inputs and weights are each read once.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        fmt: str = "e3m2",
        has_residual: bool = False,
        write_residual_out: bool = False,
        weight_is_fp32: bool = False,
        write_normed_out: bool = False,
        per_row_gs: bool = True,
        has_global_scale: bool = False,
        has_alpha: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ) -> None:
        self.hidden_size = _require_int(
            hidden_size,
            "hidden_size",
            min_value=_SF_VEC_SIZE,
            max_value=_MAX_HIDDEN_SIZE,
            multiple_of=_SF_VEC_SIZE,
        )
        self.fmt = _require_fmt(fmt)
        self.has_residual = _require_bool(has_residual, "has_residual")
        self.write_residual_out = _require_bool(
            write_residual_out, "write_residual_out"
        )
        self.weight_is_fp32 = _require_bool(weight_is_fp32, "weight_is_fp32")
        self.write_normed_out = _require_bool(write_normed_out, "write_normed_out")
        self.per_row_gs = _require_bool(per_row_gs, "per_row_gs")
        self.has_global_scale = _require_bool(has_global_scale, "has_global_scale")
        self.has_alpha = _require_bool(has_alpha, "has_alpha")
        self.fast_math = _require_bool(fast_math, "fast_math")
        self.use_pdl = _require_bool(use_pdl, "use_pdl")
        _validate_mode_flags(
            has_residual=self.has_residual,
            write_residual_out=self.write_residual_out,
            per_row_gs=self.per_row_gs,
            has_global_scale=self.has_global_scale,
        )

        self.threads_per_cta = _select_threads_per_cta(self.hidden_size)
        self.num_warps = self.threads_per_cta // 32
        self.elems_per_iter = self.threads_per_cta * _ELEMS_PER_LANE
        self.num_chunks = (
            self.hidden_size + self.elems_per_iter - 1
        ) // self.elems_per_iter
        self.cache_in_regs = self.num_chunks <= _MAX_REG_CHUNKS
        self.num_blocks = self.hidden_size // _SF_VEC_SIZE
        self.cols_padded_div4 = align_up(self.num_blocks, 4) // 4
        self.fmt_max = float(_FMT_MAX[self.fmt])
        self.gs_numerator = float(_GS_NUMERATOR[self.fmt])

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        residual_out_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        normed_out_ptr: cute.Pointer,
        codes_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        global_scale_ptr: cute.Pointer,
        w_gscale_ptr: cute.Pointer,
        alpha_out_ptr: cute.Pointer,
        inv_gs_out_ptr: cute.Pointer,
        num_rows: Int32,
        eps: Float32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            x_ptr,
            residual_ptr,
            residual_out_ptr,
            weight_ptr,
            normed_out_ptr,
            codes_ptr,
            sfa_ptr,
            global_scale_ptr,
            w_gscale_ptr,
            alpha_out_ptr,
            inv_gs_out_ptr,
            num_rows,
            eps,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _quantize_and_store_chunk(
        self,
        mCodes: cute.Tensor,
        mSFA: cute.Tensor,
        row: Int32,
        col: Int32,
        blk: Int32,
        lane: Int32,
        in_bounds: cutlass.Boolean,
        y0: Float32,
        y1: Float32,
        y2: Float32,
        y3: Float32,
        y4: Float32,
        y5: Float32,
        y6: Float32,
        y7: Float32,
        gs_row: Float32,
        gs_quant: Float32,
    ) -> None:
        v0 = Float32(0.0)
        v1 = Float32(0.0)
        v2 = Float32(0.0)
        v3 = Float32(0.0)
        v4 = Float32(0.0)
        v5 = Float32(0.0)
        v6 = Float32(0.0)
        v7 = Float32(0.0)
        if in_bounds:
            if cutlass.const_expr(self.per_row_gs):
                v0 = u32_as_f32(cvt_f32_to_bf16_bits(y0 * gs_row) << Uint32(16))
                v1 = u32_as_f32(cvt_f32_to_bf16_bits(y1 * gs_row) << Uint32(16))
                v2 = u32_as_f32(cvt_f32_to_bf16_bits(y2 * gs_row) << Uint32(16))
                v3 = u32_as_f32(cvt_f32_to_bf16_bits(y3 * gs_row) << Uint32(16))
                v4 = u32_as_f32(cvt_f32_to_bf16_bits(y4 * gs_row) << Uint32(16))
                v5 = u32_as_f32(cvt_f32_to_bf16_bits(y5 * gs_row) << Uint32(16))
                v6 = u32_as_f32(cvt_f32_to_bf16_bits(y6 * gs_row) << Uint32(16))
                v7 = u32_as_f32(cvt_f32_to_bf16_bits(y7 * gs_row) << Uint32(16))
            else:
                v0 = y0
                v1 = y1
                v2 = y2
                v3 = y3
                v4 = y4
                v5 = y5
                v6 = y6
                v7 = y7

        bmax = fmax_f32(
            fmax_f32(
                fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                fmax_f32(fabs_f32(v2), fabs_f32(v3)),
            ),
            fmax_f32(
                fmax_f32(fabs_f32(v4), fabs_f32(v5)),
                fmax_f32(fabs_f32(v6), fabs_f32(v7)),
            ),
        )
        # Keep warp butterfly shuffles warp-uniform outside in_bounds guard.
        bmax = fmax_f32(bmax, cute.arch.shuffle_sync_bfly(bmax, offset=1))
        bmax = fmax_f32(bmax, cute.arch.shuffle_sync_bfly(bmax, offset=2))

        if in_bounds:
            scale_byte = Uint8(0)
            q64 = Uint64(0)
            if gs_quant != Float32(0.0):
                scale_u32 = fp6_block_ue8m0_exact(bmax, gs_quant, Float32(self.fmt_max))
                scale_byte = Uint8(scale_u32 & Uint32(0xFF))
                inv_scale = ue8m0_output_scale_exact(scale_u32, gs_quant)
                if inv_scale != Float32(0.0):
                    if cutlass.const_expr(self.fmt == "e2m3"):
                        q64 = cvt_e2m3x8_f32(
                            v0 * inv_scale,
                            v1 * inv_scale,
                            v2 * inv_scale,
                            v3 * inv_scale,
                            v4 * inv_scale,
                            v5 * inv_scale,
                            v6 * inv_scale,
                            v7 * inv_scale,
                        )
                    else:
                        q64 = cvt_e3m2x8_f32(
                            v0 * inv_scale,
                            v1 * inv_scale,
                            v2 * inv_scale,
                            v3 * inv_scale,
                            v4 * inv_scale,
                            v5 * inv_scale,
                            v6 * inv_scale,
                            v7 * inv_scale,
                        )
            byte_offset = Int64(row) * Int64(self.hidden_size) + Int64(col)
            st_global_u64(get_ptr_as_int64(mCodes, byte_offset), q64)
            if (lane & Int32(3)) == Int32(0):
                sf_offset = mxfp6_swizzled_scale_offset(
                    row, blk, Int32(self.cols_padded_div4)
                )
                st_global_u8(get_ptr_as_int64(mSFA, sf_offset), scale_byte)

    @cute.jit
    def _load_weight8(
        self,
        mWeight: cute.Tensor,
        col: Int32,
    ) -> tuple[
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
        Float32,
    ]:
        if cutlass.const_expr(self.weight_is_fp32):
            w_addr = get_ptr_as_int64(mWeight, Int64(col))
            wf0, wf1, wf2, wf3 = ld_global_nc_v4_f32(w_addr)
            wf4, wf5, wf6, wf7 = ld_global_nc_v4_f32(w_addr + Int64(16))
            return wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7
        w0, w1, w2, w3 = ld_global_nc_v4_u32(get_ptr_as_int64(mWeight, Int64(col)))
        wf0, wf1 = _unpack_bf16x2(w0)
        wf2, wf3 = _unpack_bf16x2(w1)
        wf4, wf5 = _unpack_bf16x2(w2)
        wf6, wf7 = _unpack_bf16x2(w3)
        return wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7

    @cute.jit
    def _load_row_chunk_bf16_words(
        self,
        mX: cute.Tensor,
        mRes: cute.Tensor,
        row_offset: Int64,
        col: Int32,
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        x0, x1, x2, x3 = ld_global_v4_u32(get_ptr_as_int64(mX, row_offset + Int64(col)))
        if cutlass.const_expr(self.has_residual):
            r0, r1, r2, r3 = ld_global_v4_u32(
                get_ptr_as_int64(mRes, row_offset + Int64(col))
            )
            xv0, xv1 = _unpack_bf16x2(x0)
            rv0, rv1 = _unpack_bf16x2(r0)
            x0 = _pack_bf16x2_ieee(xv0 + rv0, xv1 + rv1)

            xv2, xv3 = _unpack_bf16x2(x1)
            rv2, rv3 = _unpack_bf16x2(r1)
            x1 = _pack_bf16x2_ieee(xv2 + rv2, xv3 + rv3)

            xv4, xv5 = _unpack_bf16x2(x2)
            rv4, rv5 = _unpack_bf16x2(r2)
            x2 = _pack_bf16x2_ieee(xv4 + rv4, xv5 + rv5)

            xv6, xv7 = _unpack_bf16x2(x3)
            rv6, rv7 = _unpack_bf16x2(r3)
            x3 = _pack_bf16x2_ieee(xv6 + rv6, xv7 + rv7)
        return x0, x1, x2, x3

    @cute.jit
    def _norm_words(
        self,
        h0: Uint32,
        h1: Uint32,
        h2: Uint32,
        h3: Uint32,
        mWeight: cute.Tensor,
        col: Int32,
        inv_rms64: Float64,
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        v0, v1 = _unpack_bf16x2(h0)
        v2, v3 = _unpack_bf16x2(h1)
        v4, v5 = _unpack_bf16x2(h2)
        v6, v7 = _unpack_bf16x2(h3)
        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = self._load_weight8(mWeight, col)
        y0 = _pack_bf16x2_ieee(
            Float32(Float64(v0) * inv_rms64 * Float64(wf0)),
            Float32(Float64(v1) * inv_rms64 * Float64(wf1)),
        )
        y1 = _pack_bf16x2_ieee(
            Float32(Float64(v2) * inv_rms64 * Float64(wf2)),
            Float32(Float64(v3) * inv_rms64 * Float64(wf3)),
        )
        y2 = _pack_bf16x2_ieee(
            Float32(Float64(v4) * inv_rms64 * Float64(wf4)),
            Float32(Float64(v5) * inv_rms64 * Float64(wf5)),
        )
        y3 = _pack_bf16x2_ieee(
            Float32(Float64(v6) * inv_rms64 * Float64(wf6)),
            Float32(Float64(v7) * inv_rms64 * Float64(wf7)),
        )
        return y0, y1, y2, y3

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        residual_out_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        normed_out_ptr: cute.Pointer,
        codes_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        global_scale_ptr: cute.Pointer,
        w_gscale_ptr: cute.Pointer,
        alpha_out_ptr: cute.Pointer,
        inv_gs_out_ptr: cute.Pointer,
        num_rows: Int32,
        eps: Float32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx_raw, _, _ = cute.arch.thread_idx()
        bidx_raw, _, _ = cute.arch.block_idx()
        gdim_raw, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_raw)
        bidx = Int32(bidx_raw)
        gdim = Int32(gdim_raw)
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)

        huge = Int64(1) << Int64(50)
        mX = cute.make_tensor(x_ptr, cute.make_layout((huge,)))
        mRes = cute.make_tensor(residual_ptr, cute.make_layout((huge,)))
        mResOut = cute.make_tensor(residual_out_ptr, cute.make_layout((huge,)))
        mWeight = cute.make_tensor(
            weight_ptr, cute.make_layout((Int64(self.hidden_size),))
        )
        mNormed = cute.make_tensor(normed_out_ptr, cute.make_layout((huge,)))
        mCodes = cute.make_tensor(codes_ptr, cute.make_layout((huge,)))
        mSFA = cute.make_tensor(sfa_ptr, cute.make_layout((huge,)))
        mGlobalScale = cute.make_tensor(global_scale_ptr, cute.make_layout((1,)))
        mWgs = cute.make_tensor(w_gscale_ptr, cute.make_layout((1,)))
        mAlpha = cute.make_tensor(alpha_out_ptr, cute.make_layout((1,)))
        mInvGs = cute.make_tensor(inv_gs_out_ptr, cute.make_layout((huge,)))

        smem = cutlass.utils.SmemAllocator()
        red_f64 = smem.allocate_tensor(
            element_type=Float64,
            layout=cute.make_layout((self.num_warps,)),
            byte_alignment=16,
        )
        red_f32 = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((1, self.num_warps)),
            byte_alignment=16,
        )

        gs_quant = Float32(1.0)
        if cutlass.const_expr((not self.per_row_gs) and self.has_global_scale):
            gs_quant = Float32(mGlobalScale[Int32(0)])

        if cutlass.const_expr(self.has_alpha):
            if bidx == Int32(0) and tidx == Int32(0):
                alpha_val = div_rn_f32(
                    Float32(1.0),
                    gs_quant * Float32(mWgs[Int32(0)]),
                )
                st_global_f32(get_ptr_as_int64(mAlpha, Int64(0)), alpha_val)

        row = bidx
        while row < num_rows:
            row_offset = Int64(row) * Int64(self.hidden_size)

            if cutlass.const_expr(self.cache_in_regs):
                reg_buf = cute.make_rmem_tensor((self.num_chunks, 4), Uint32)
                ss64 = Float64(0.0)
                for chunk in cutlass.range_constexpr(self.num_chunks):
                    col = (Int32(chunk * self.threads_per_cta) + tidx) * Int32(
                        _ELEMS_PER_LANE
                    )
                    if col < Int32(self.hidden_size):
                        h0, h1, h2, h3 = self._load_row_chunk_bf16_words(
                            mX, mRes, row_offset, col
                        )
                        reg_buf[chunk, 0] = h0
                        reg_buf[chunk, 1] = h1
                        reg_buf[chunk, 2] = h2
                        reg_buf[chunk, 3] = h3
                        if cutlass.const_expr(
                            self.has_residual and self.write_residual_out
                        ):
                            st_global_v4_u32(
                                get_ptr_as_int64(mResOut, row_offset + Int64(col)),
                                h0,
                                h1,
                                h2,
                                h3,
                            )
                        v0, v1 = _unpack_bf16x2(h0)
                        v2, v3 = _unpack_bf16x2(h1)
                        v4, v5 = _unpack_bf16x2(h2)
                        v6, v7 = _unpack_bf16x2(h3)
                        ss64 = (
                            ss64
                            + Float64(v0) * Float64(v0)
                            + Float64(v1) * Float64(v1)
                            + Float64(v2) * Float64(v2)
                            + Float64(v3) * Float64(v3)
                            + Float64(v4) * Float64(v4)
                            + Float64(v5) * Float64(v5)
                            + Float64(v6) * Float64(v6)
                            + Float64(v7) * Float64(v7)
                        )

                for shift in cutlass.range_constexpr(5):
                    ss64 = ss64 + cute.arch.shuffle_sync_bfly(ss64, offset=1 << shift)
                if lane == Int32(0):
                    red_f64[warp] = ss64
                cute.arch.sync_threads()
                if tidx == Int32(0):
                    total_ss64 = Float64(0.0)
                    for w_idx in cutlass.range_constexpr(self.num_warps):
                        total_ss64 = total_ss64 + red_f64[Int32(w_idx)]
                    mean_sq64 = total_ss64 / Float64(float(self.hidden_size))
                    if cutlass.const_expr(self.fast_math):
                        inv_rms_val = Float64(
                            cute.math.rsqrt(Float32(mean_sq64) + eps, fastmath=True)
                        )
                    else:
                        inv_rms_val = Float64(1.0) / cute.math.sqrt(
                            mean_sq64 + Float64(eps), fastmath=False
                        )
                    red_f64[Int32(0)] = inv_rms_val
                cute.arch.sync_threads()
                inv_rms64 = red_f64[Int32(0)]

                if cutlass.const_expr(self.per_row_gs):
                    local_amax = Float32(0.0)
                    for chunk in cutlass.range_constexpr(self.num_chunks):
                        col = (Int32(chunk * self.threads_per_cta) + tidx) * Int32(
                            _ELEMS_PER_LANE
                        )
                        if col < Int32(self.hidden_size):
                            y0, y1, y2, y3 = self._norm_words(
                                reg_buf[chunk, 0],
                                reg_buf[chunk, 1],
                                reg_buf[chunk, 2],
                                reg_buf[chunk, 3],
                                mWeight,
                                col,
                                inv_rms64,
                            )
                            reg_buf[chunk, 0] = y0
                            reg_buf[chunk, 1] = y1
                            reg_buf[chunk, 2] = y2
                            reg_buf[chunk, 3] = y3
                            if cutlass.const_expr(self.write_normed_out):
                                st_global_v4_u32(
                                    get_ptr_as_int64(mNormed, row_offset + Int64(col)),
                                    y0,
                                    y1,
                                    y2,
                                    y3,
                                )
                            for w_word in (y0, y1, y2, y3):
                                hi_abs = u32_as_f32(w_word & Uint32(0x7FFF0000))
                                lo_abs = u32_as_f32(
                                    (w_word << Uint32(16)) & Uint32(0x7FFF0000)
                                )
                                local_amax = fmax_f32(
                                    local_amax, fmax_f32(hi_abs, lo_abs)
                                )

                    local_amax = warp_reduce(local_amax, fmax_f32)
                    amax_r = block_reduce(local_amax, fmax_f32, red_f32, Float32(0.0))
                    gs_row = div_rn_f32(
                        Float32(self.gs_numerator),
                        fmax_f32(amax_r, Float32(1e-6)),
                    )
                    if tidx == Int32(0):
                        inv_r = div_rn_f32(Float32(1.0), gs_row)
                        st_global_u16(
                            get_ptr_as_int64(mInvGs, Int64(row)),
                            cvt_f32_to_bf16_bits(inv_r),
                        )

                    for chunk in cutlass.range_constexpr(self.num_chunks):
                        col = (Int32(chunk * self.threads_per_cta) + tidx) * Int32(
                            _ELEMS_PER_LANE
                        )
                        blk = col // Int32(_SF_VEC_SIZE)
                        in_bounds = col < Int32(self.hidden_size)
                        yf0 = Float32(0.0)
                        yf1 = Float32(0.0)
                        yf2 = Float32(0.0)
                        yf3 = Float32(0.0)
                        yf4 = Float32(0.0)
                        yf5 = Float32(0.0)
                        yf6 = Float32(0.0)
                        yf7 = Float32(0.0)
                        if in_bounds:
                            yf0, yf1 = _unpack_bf16x2(reg_buf[chunk, 0])
                            yf2, yf3 = _unpack_bf16x2(reg_buf[chunk, 1])
                            yf4, yf5 = _unpack_bf16x2(reg_buf[chunk, 2])
                            yf6, yf7 = _unpack_bf16x2(reg_buf[chunk, 3])
                        self._quantize_and_store_chunk(
                            mCodes,
                            mSFA,
                            row,
                            col,
                            blk,
                            lane,
                            in_bounds,
                            yf0,
                            yf1,
                            yf2,
                            yf3,
                            yf4,
                            yf5,
                            yf6,
                            yf7,
                            gs_row,
                            gs_quant,
                        )
                else:
                    for chunk in cutlass.range_constexpr(self.num_chunks):
                        col = (Int32(chunk * self.threads_per_cta) + tidx) * Int32(
                            _ELEMS_PER_LANE
                        )
                        blk = col // Int32(_SF_VEC_SIZE)
                        in_bounds = col < Int32(self.hidden_size)
                        yf0 = Float32(0.0)
                        yf1 = Float32(0.0)
                        yf2 = Float32(0.0)
                        yf3 = Float32(0.0)
                        yf4 = Float32(0.0)
                        yf5 = Float32(0.0)
                        yf6 = Float32(0.0)
                        yf7 = Float32(0.0)
                        if in_bounds:
                            y0, y1, y2, y3 = self._norm_words(
                                reg_buf[chunk, 0],
                                reg_buf[chunk, 1],
                                reg_buf[chunk, 2],
                                reg_buf[chunk, 3],
                                mWeight,
                                col,
                                inv_rms64,
                            )
                            if cutlass.const_expr(self.write_normed_out):
                                st_global_v4_u32(
                                    get_ptr_as_int64(mNormed, row_offset + Int64(col)),
                                    y0,
                                    y1,
                                    y2,
                                    y3,
                                )
                            yf0, yf1 = _unpack_bf16x2(y0)
                            yf2, yf3 = _unpack_bf16x2(y1)
                            yf4, yf5 = _unpack_bf16x2(y2)
                            yf6, yf7 = _unpack_bf16x2(y3)
                        self._quantize_and_store_chunk(
                            mCodes,
                            mSFA,
                            row,
                            col,
                            blk,
                            lane,
                            in_bounds,
                            yf0,
                            yf1,
                            yf2,
                            yf3,
                            yf4,
                            yf5,
                            yf6,
                            yf7,
                            Float32(1.0),
                            gs_quant,
                        )
            else:
                # Streaming fallback for hidden_size > 16384: avoid register
                # spilling and keep all output writes in the final pass so
                # exact in-place aliasing stays valid.
                ss64 = Float64(0.0)
                chunk_i = Int32(0)
                while chunk_i < Int32(self.num_chunks):
                    col = (chunk_i * Int32(self.threads_per_cta) + tidx) * Int32(
                        _ELEMS_PER_LANE
                    )
                    if col < Int32(self.hidden_size):
                        h0, h1, h2, h3 = self._load_row_chunk_bf16_words(
                            mX, mRes, row_offset, col
                        )
                        v0, v1 = _unpack_bf16x2(h0)
                        v2, v3 = _unpack_bf16x2(h1)
                        v4, v5 = _unpack_bf16x2(h2)
                        v6, v7 = _unpack_bf16x2(h3)
                        ss64 = (
                            ss64
                            + Float64(v0) * Float64(v0)
                            + Float64(v1) * Float64(v1)
                            + Float64(v2) * Float64(v2)
                            + Float64(v3) * Float64(v3)
                            + Float64(v4) * Float64(v4)
                            + Float64(v5) * Float64(v5)
                            + Float64(v6) * Float64(v6)
                            + Float64(v7) * Float64(v7)
                        )
                    chunk_i = chunk_i + Int32(1)

                for shift in cutlass.range_constexpr(5):
                    ss64 = ss64 + cute.arch.shuffle_sync_bfly(ss64, offset=1 << shift)
                if lane == Int32(0):
                    red_f64[warp] = ss64
                cute.arch.sync_threads()
                if tidx == Int32(0):
                    total_ss64 = Float64(0.0)
                    for w_idx in cutlass.range_constexpr(self.num_warps):
                        total_ss64 = total_ss64 + red_f64[Int32(w_idx)]
                    mean_sq64 = total_ss64 / Float64(float(self.hidden_size))
                    if cutlass.const_expr(self.fast_math):
                        inv_rms_val = Float64(
                            cute.math.rsqrt(Float32(mean_sq64) + eps, fastmath=True)
                        )
                    else:
                        inv_rms_val = Float64(1.0) / cute.math.sqrt(
                            mean_sq64 + Float64(eps), fastmath=False
                        )
                    red_f64[Int32(0)] = inv_rms_val
                cute.arch.sync_threads()
                inv_rms64 = red_f64[Int32(0)]

                gs_row = Float32(1.0)
                if cutlass.const_expr(self.per_row_gs):
                    local_amax = Float32(0.0)
                    chunk_i = Int32(0)
                    while chunk_i < Int32(self.num_chunks):
                        col = (chunk_i * Int32(self.threads_per_cta) + tidx) * Int32(
                            _ELEMS_PER_LANE
                        )
                        if col < Int32(self.hidden_size):
                            h0, h1, h2, h3 = self._load_row_chunk_bf16_words(
                                mX, mRes, row_offset, col
                            )
                            y0, y1, y2, y3 = self._norm_words(
                                h0, h1, h2, h3, mWeight, col, inv_rms64
                            )
                            for w_word in (y0, y1, y2, y3):
                                hi_abs = u32_as_f32(w_word & Uint32(0x7FFF0000))
                                lo_abs = u32_as_f32(
                                    (w_word << Uint32(16)) & Uint32(0x7FFF0000)
                                )
                                local_amax = fmax_f32(
                                    local_amax, fmax_f32(hi_abs, lo_abs)
                                )
                        chunk_i = chunk_i + Int32(1)
                    local_amax = warp_reduce(local_amax, fmax_f32)
                    amax_r = block_reduce(local_amax, fmax_f32, red_f32, Float32(0.0))
                    gs_row = div_rn_f32(
                        Float32(self.gs_numerator),
                        fmax_f32(amax_r, Float32(1e-6)),
                    )
                    if tidx == Int32(0):
                        inv_r = div_rn_f32(Float32(1.0), gs_row)
                        st_global_u16(
                            get_ptr_as_int64(mInvGs, Int64(row)),
                            cvt_f32_to_bf16_bits(inv_r),
                        )

                chunk_i = Int32(0)
                while chunk_i < Int32(self.num_chunks):
                    col = (chunk_i * Int32(self.threads_per_cta) + tidx) * Int32(
                        _ELEMS_PER_LANE
                    )
                    blk = col // Int32(_SF_VEC_SIZE)
                    in_bounds = col < Int32(self.hidden_size)
                    yf0 = Float32(0.0)
                    yf1 = Float32(0.0)
                    yf2 = Float32(0.0)
                    yf3 = Float32(0.0)
                    yf4 = Float32(0.0)
                    yf5 = Float32(0.0)
                    yf6 = Float32(0.0)
                    yf7 = Float32(0.0)
                    if in_bounds:
                        h0, h1, h2, h3 = self._load_row_chunk_bf16_words(
                            mX, mRes, row_offset, col
                        )
                        if cutlass.const_expr(
                            self.has_residual and self.write_residual_out
                        ):
                            st_global_v4_u32(
                                get_ptr_as_int64(mResOut, row_offset + Int64(col)),
                                h0,
                                h1,
                                h2,
                                h3,
                            )
                        y0, y1, y2, y3 = self._norm_words(
                            h0, h1, h2, h3, mWeight, col, inv_rms64
                        )
                        if cutlass.const_expr(self.write_normed_out):
                            st_global_v4_u32(
                                get_ptr_as_int64(mNormed, row_offset + Int64(col)),
                                y0,
                                y1,
                                y2,
                                y3,
                            )
                        yf0, yf1 = _unpack_bf16x2(y0)
                        yf2, yf3 = _unpack_bf16x2(y1)
                        yf4, yf5 = _unpack_bf16x2(y2)
                        yf6, yf7 = _unpack_bf16x2(y3)
                    self._quantize_and_store_chunk(
                        mCodes,
                        mSFA,
                        row,
                        col,
                        blk,
                        lane,
                        in_bounds,
                        yf0,
                        yf1,
                        yf2,
                        yf3,
                        yf4,
                        yf5,
                        yf6,
                        yf7,
                        gs_row,
                        gs_quant,
                    )
                    chunk_i = chunk_i + Int32(1)

            row = row + gdim
            if row < num_rows:
                # Ensure all warps finish reading red_f64 / red_f32 before
                # the next grid-stride row overwrites shared memory.
                cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class FusedRmsNormMxfp6Bundle:
    """Prepared launcher bundle sharing a dynamic-grid compiled executable."""

    compiled: object
    hidden_size: int
    fmt: str
    has_residual: bool
    write_residual_out: bool
    weight_is_fp32: bool
    write_normed_out: bool
    per_row_gs: bool
    has_global_scale: bool
    has_alpha: bool
    fast_math: bool
    use_pdl: bool
    device_ordinal: int
    max_m: int | None = None

    def launch(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        codes: torch.Tensor,
        scales: torch.Tensor,
        eps: float = 1e-6,
        residual: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        normed_out: torch.Tensor | None = None,
        global_scale: torch.Tensor | None = None,
        w_gscale: torch.Tensor | None = None,
        alpha_out: torch.Tensor | None = None,
        inv_gs_out: torch.Tensor | None = None,
        stream: cuda.CUstream | int | None = None,
    ) -> None:
        if isinstance(stream, bool):
            raise TypeError("stream must not be a bool")
        _validate_runtime_tensors(
            x=x,
            weight=weight,
            codes=codes,
            scales=scales,
            eps=eps,
            hidden_size=self.hidden_size,
            max_m=self.max_m,
            has_residual=self.has_residual,
            write_residual_out=self.write_residual_out,
            weight_is_fp32=self.weight_is_fp32,
            write_normed_out=self.write_normed_out,
            per_row_gs=self.per_row_gs,
            has_global_scale=self.has_global_scale,
            has_alpha=self.has_alpha,
            residual=residual,
            residual_out=residual_out,
            normed_out=normed_out,
            global_scale=global_scale,
            w_gscale=w_gscale,
            alpha_out=alpha_out,
            inv_gs_out=inv_gs_out,
            expected_device_ordinal=self.device_ordinal,
        )
        self._launch_unchecked(
            x,
            weight,
            codes=codes,
            scales=scales,
            eps=eps,
            residual=residual,
            residual_out=residual_out,
            normed_out=normed_out,
            global_scale=global_scale,
            w_gscale=w_gscale,
            alpha_out=alpha_out,
            inv_gs_out=inv_gs_out,
            stream=stream,
        )

    def _launch_unchecked(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        codes: torch.Tensor,
        scales: torch.Tensor,
        eps: float = 1e-6,
        residual: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        normed_out: torch.Tensor | None = None,
        global_scale: torch.Tensor | None = None,
        w_gscale: torch.Tensor | None = None,
        alpha_out: torch.Tensor | None = None,
        inv_gs_out: torch.Tensor | None = None,
        stream: cuda.CUstream | int | None = None,
    ) -> None:
        num_rows = int(x.shape[0])
        grid_x = min(num_rows, _MAX_GRID_X)
        weight_cute = Float32 if self.weight_is_fp32 else BFloat16

        x_ptr = make_ptr(BFloat16, x.data_ptr(), AddressSpace.gmem, assumed_align=16)
        res_ptr = (
            make_ptr(BFloat16, residual.data_ptr(), AddressSpace.gmem, assumed_align=16)
            if residual is not None
            else x_ptr
        )
        res_out_ptr = (
            make_ptr(
                BFloat16, residual_out.data_ptr(), AddressSpace.gmem, assumed_align=16
            )
            if residual_out is not None
            else x_ptr
        )
        weight_ptr = make_ptr(
            weight_cute, weight.data_ptr(), AddressSpace.gmem, assumed_align=16
        )
        normed_ptr = (
            make_ptr(
                BFloat16, normed_out.data_ptr(), AddressSpace.gmem, assumed_align=16
            )
            if normed_out is not None
            else x_ptr
        )
        codes_ptr = make_ptr(
            Uint8, codes.data_ptr(), AddressSpace.gmem, assumed_align=16
        )
        sfa_ptr = make_ptr(
            Uint8, scales.data_ptr(), AddressSpace.gmem, assumed_align=16
        )
        dummy_f32_ptr = make_ptr(
            Float32, codes.data_ptr(), AddressSpace.gmem, assumed_align=4
        )
        gs_ptr = (
            make_ptr(
                Float32, global_scale.data_ptr(), AddressSpace.gmem, assumed_align=4
            )
            if global_scale is not None
            else dummy_f32_ptr
        )
        wgs_ptr = (
            make_ptr(Float32, w_gscale.data_ptr(), AddressSpace.gmem, assumed_align=4)
            if w_gscale is not None
            else dummy_f32_ptr
        )
        alpha_ptr = (
            make_ptr(Float32, alpha_out.data_ptr(), AddressSpace.gmem, assumed_align=4)
            if alpha_out is not None
            else dummy_f32_ptr
        )
        inv_gs_ptr = (
            make_ptr(
                BFloat16, inv_gs_out.data_ptr(), AddressSpace.gmem, assumed_align=2
            )
            if inv_gs_out is not None
            else make_ptr(BFloat16, x.data_ptr(), AddressSpace.gmem, assumed_align=2)
        )
        if stream is None and torch.cuda.current_device() != self.device_ordinal:
            raise ValueError(
                "select the input CUDA device before using its current stream"
            )
        cu_stream = cuda_stream_from_int_or_current(stream)
        run_compiled(
            self.compiled,
            (
                x_ptr,
                res_ptr,
                res_out_ptr,
                weight_ptr,
                normed_ptr,
                codes_ptr,
                sfa_ptr,
                gs_ptr,
                wgs_ptr,
                alpha_ptr,
                inv_gs_ptr,
                Int32(num_rows),
                Float32(float(eps)),
                Int32(grid_x),
                cu_stream,
            ),
        )

    __call__ = launch


def _check_cuda_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    dtype: torch.dtype,
    alignment: int,
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor, got {tensor.device}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on device {device}, got {tensor.device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % alignment != 0:
        raise ValueError(
            f"{name} must be {alignment}-byte aligned, got data_ptr % {alignment} = "
            f"{tensor.data_ptr() % alignment}"
        )


def _validate_runtime_tensors(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    eps: float,
    hidden_size: int,
    max_m: int | None,
    has_residual: bool,
    write_residual_out: bool,
    weight_is_fp32: bool,
    write_normed_out: bool,
    per_row_gs: bool,
    has_global_scale: bool,
    has_alpha: bool,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    normed_out: torch.Tensor | None,
    global_scale: torch.Tensor | None,
    w_gscale: torch.Tensor | None,
    alpha_out: torch.Tensor | None,
    inv_gs_out: torch.Tensor | None,
    expected_device_ordinal: int | None = None,
) -> None:
    _require_float(eps, "eps", min_value=0.0)
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.device.type != "cuda":
        raise ValueError(f"x must be a CUDA tensor, got {x.device}")
    device = x.device
    if expected_device_ordinal is not None and device.index is not None:
        if int(device.index) != expected_device_ordinal:
            raise ValueError(
                f"x is on device cuda:{device.index}, expected cuda:{expected_device_ordinal}"
            )
    _check_cuda_tensor(x, "x", dtype=torch.bfloat16, alignment=16, device=device)
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (M, K), got shape {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if m <= 0 or m > _MAX_ROWS:
        raise ValueError(f"x row count must be in [1, {_MAX_ROWS}], got {m}")
    if max_m is not None and m > max_m:
        raise ValueError(f"x row count {m} exceeds bundle max_m={max_m}")
    if k != hidden_size:
        raise ValueError(
            f"x hidden dim {k} differs from prepared hidden_size={hidden_size}"
        )

    expected_w_dtype = torch.float32 if weight_is_fp32 else torch.bfloat16
    _check_cuda_tensor(
        weight, "weight", dtype=expected_w_dtype, alignment=16, device=device
    )
    if tuple(weight.shape) != (k,):
        raise ValueError(f"weight must have shape ({k},), got {tuple(weight.shape)}")

    _check_cuda_tensor(codes, "codes", dtype=torch.uint8, alignment=16, device=device)
    if codes.ndim == 1:
        if codes.numel() < m * k:
            raise ValueError(
                f"flat codes buffer needs >= {m * k} bytes, got {codes.numel()}"
            )
    elif codes.ndim == 2:
        if int(codes.shape[0]) < m or int(codes.shape[1]) != k:
            raise ValueError(
                f"codes must have shape (>= {m}, {k}), got {tuple(codes.shape)}"
            )
    else:
        raise ValueError(f"codes must be 1D or 2D, got shape {tuple(codes.shape)}")

    if not isinstance(scales, torch.Tensor):
        raise TypeError(f"scales must be a torch.Tensor, got {type(scales).__name__}")
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(
            f"scales must have dtype uint8 or float8_e8m0fnu, got {scales.dtype}"
        )
    _check_cuda_tensor(
        scales, "scales", dtype=scales.dtype, alignment=16, device=device
    )
    min_scale_bytes = mxfp6_scale_storage_size(m, k)
    if scales.numel() < min_scale_bytes:
        raise ValueError(
            f"scales buffer needs >= {min_scale_bytes} bytes, got {scales.numel()}"
        )

    if has_residual:
        if residual is None:
            raise ValueError("residual tensor is required when has_residual=True")
        _check_cuda_tensor(
            residual, "residual", dtype=torch.bfloat16, alignment=16, device=device
        )
        if tuple(residual.shape) != (m, k):
            raise ValueError(
                f"residual must have shape {(m, k)}, got {tuple(residual.shape)}"
            )
    elif residual is not None:
        raise ValueError(
            "residual was provided for a bundle compiled with has_residual=False"
        )

    if write_residual_out:
        if residual_out is None:
            raise ValueError(
                "residual_out tensor is required when write_residual_out=True"
            )
        _check_cuda_tensor(
            residual_out,
            "residual_out",
            dtype=torch.bfloat16,
            alignment=16,
            device=device,
        )
        if tuple(residual_out.shape) != (m, k):
            raise ValueError(
                f"residual_out must have shape {(m, k)}, got {tuple(residual_out.shape)}"
            )
    elif residual_out is not None:
        raise ValueError(
            "residual_out was provided for a bundle compiled with write_residual_out=False"
        )

    if write_normed_out:
        if normed_out is None:
            raise ValueError("normed_out tensor is required when write_normed_out=True")
        _check_cuda_tensor(
            normed_out,
            "normed_out",
            dtype=torch.bfloat16,
            alignment=16,
            device=device,
        )
        if tuple(normed_out.shape) != (m, k):
            raise ValueError(
                f"normed_out must have shape {(m, k)}, got {tuple(normed_out.shape)}"
            )
    elif normed_out is not None:
        raise ValueError(
            "normed_out was provided for a bundle compiled with write_normed_out=False"
        )

    if per_row_gs:
        if global_scale is not None:
            raise ValueError("global_scale must be None when per_row_gs=True")
        if inv_gs_out is None:
            raise ValueError("inv_gs_out is required when per_row_gs=True")
        _check_cuda_tensor(
            inv_gs_out,
            "inv_gs_out",
            dtype=torch.bfloat16,
            alignment=2,
            device=device,
        )
        if inv_gs_out.ndim != 1 or int(inv_gs_out.shape[0]) < m:
            raise ValueError(
                f"inv_gs_out must be 1D with length >= {m}, got {tuple(inv_gs_out.shape)}"
            )
    else:
        if inv_gs_out is not None:
            raise ValueError("inv_gs_out must be None when per_row_gs=False")
        if has_global_scale:
            if global_scale is None:
                raise ValueError("global_scale is required when has_global_scale=True")
            _check_cuda_tensor(
                global_scale,
                "global_scale",
                dtype=torch.float32,
                alignment=4,
                device=device,
            )
            if global_scale.numel() != 1:
                raise ValueError(
                    f"global_scale must have 1 element, got shape {tuple(global_scale.shape)}"
                )
        elif global_scale is not None:
            raise ValueError(
                "global_scale was provided for a bundle compiled with has_global_scale=False"
            )

    if has_alpha:
        if w_gscale is None or alpha_out is None:
            raise ValueError(
                "w_gscale and alpha_out are both required when has_alpha=True"
            )
        _check_cuda_tensor(
            w_gscale, "w_gscale", dtype=torch.float32, alignment=4, device=device
        )
        _check_cuda_tensor(
            alpha_out, "alpha_out", dtype=torch.float32, alignment=4, device=device
        )
        if w_gscale.numel() != 1:
            raise ValueError(
                f"w_gscale must have 1 element, got shape {tuple(w_gscale.shape)}"
            )
        if alpha_out.numel() != 1:
            raise ValueError(
                f"alpha_out must have 1 element, got shape {tuple(alpha_out.shape)}"
            )
    else:
        if w_gscale is not None or alpha_out is not None:
            raise ValueError("w_gscale and alpha_out must be None when has_alpha=False")

    _validate_aliasing(
        x=x,
        weight=weight,
        codes=codes,
        scales=scales,
        residual=residual,
        residual_out=residual_out,
        normed_out=normed_out,
        global_scale=global_scale,
        w_gscale=w_gscale,
        alpha_out=alpha_out,
        inv_gs_out=inv_gs_out,
    )


def _validate_aliasing(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    residual: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    normed_out: torch.Tensor | None,
    global_scale: torch.Tensor | None,
    w_gscale: torch.Tensor | None,
    alpha_out: torch.Tensor | None,
    inv_gs_out: torch.Tensor | None,
) -> None:
    """Enforce output disjointness and exact-only in-place aliasing rules."""
    outputs: list[tuple[str, torch.Tensor]] = [("codes", codes), ("scales", scales)]
    if residual_out is not None:
        outputs.append(("residual_out", residual_out))
    if normed_out is not None:
        outputs.append(("normed_out", normed_out))
    if alpha_out is not None:
        outputs.append(("alpha_out", alpha_out))
    if inv_gs_out is not None:
        outputs.append(("inv_gs_out", inv_gs_out))
    for i in range(len(outputs)):
        name_a, ten_a = outputs[i]
        for j in range(i + 1, len(outputs)):
            name_b, ten_b = outputs[j]
            if _tensors_overlap(ten_a, ten_b):
                raise ValueError(
                    f"output buffers {name_a} and {name_b} must not overlap"
                )

    ro_inputs: list[tuple[str, torch.Tensor]] = [("weight", weight)]
    if global_scale is not None:
        ro_inputs.append(("global_scale", global_scale))
    if w_gscale is not None:
        ro_inputs.append(("w_gscale", w_gscale))
    for in_name, in_ten in ro_inputs:
        for out_name, out_ten in outputs:
            if _tensors_overlap(in_ten, out_ten):
                raise ValueError(
                    f"output {out_name} must not overlap read-only input {in_name}"
                )

    non_alias_outputs = [
        (name, ten)
        for name, ten in outputs
        if name not in ("residual_out", "normed_out")
    ]
    for in_name, in_ten in (
        (("x", x), ("residual", residual)) if residual is not None else (("x", x),)
    ):
        for out_name, out_ten in non_alias_outputs:
            if _tensors_overlap(in_ten, out_ten):
                raise ValueError(f"output {out_name} must not overlap input {in_name}")
        for alias_name, alias_ten in (
            ("residual_out", residual_out),
            ("normed_out", normed_out),
        ):
            if alias_ten is not None and _tensors_overlap(in_ten, alias_ten):
                if not _tensors_exact_alias(in_ten, alias_ten):
                    raise ValueError(
                        f"output {alias_name} may alias {in_name} only exactly, "
                        "not partially"
                    )


def compile_fused_rmsnorm_mxfp6(
    hidden_size: int,
    *,
    max_m: int | None = None,
    fmt: str = "e3m2",
    has_residual: bool = False,
    write_residual_out: bool = False,
    weight_is_fp32: bool = False,
    write_normed_out: bool = False,
    per_row_gs: bool = True,
    has_global_scale: bool = False,
    has_alpha: bool = False,
    fast_math: bool = False,
    use_pdl: bool = True,
    device: torch.device | int | str | None = None,
) -> FusedRmsNormMxfp6Bundle:
    """Compile (or reuse from ``_EXEC_CACHE``) a dynamic-grid fused kernel bundle.

    ``grid_x`` and ``num_rows`` are runtime ``Int32`` arguments, so distinct
    ``max_m`` bundles for the same ``(device, hidden_size, fmt, flags...)``
    share one compiled executable in ``_EXEC_CACHE``.
    """
    hidden_size = _require_int(
        hidden_size,
        "hidden_size",
        min_value=_SF_VEC_SIZE,
        max_value=_MAX_HIDDEN_SIZE,
        multiple_of=_SF_VEC_SIZE,
    )
    if max_m is not None:
        max_m = _require_int(max_m, "max_m", min_value=1, max_value=_MAX_ROWS)
    fmt = _require_fmt(fmt)
    has_residual = _require_bool(has_residual, "has_residual")
    write_residual_out = _require_bool(write_residual_out, "write_residual_out")
    weight_is_fp32 = _require_bool(weight_is_fp32, "weight_is_fp32")
    write_normed_out = _require_bool(write_normed_out, "write_normed_out")
    per_row_gs = _require_bool(per_row_gs, "per_row_gs")
    has_global_scale = _require_bool(has_global_scale, "has_global_scale")
    has_alpha = _require_bool(has_alpha, "has_alpha")
    fast_math = _require_bool(fast_math, "fast_math")
    use_pdl = _require_bool(use_pdl, "use_pdl")
    _validate_mode_flags(
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        per_row_gs=per_row_gs,
        has_global_scale=has_global_scale,
    )
    device_ordinal = _resolve_device_ordinal(device)

    spec_key = (
        hidden_size,
        fmt,
        has_residual,
        write_residual_out,
        weight_is_fp32,
        write_normed_out,
        per_row_gs,
        has_global_scale,
        has_alpha,
        fast_math,
        use_pdl,
    )
    cache_key = (device_ordinal, *spec_key)

    with _EXEC_CACHE_LOCK:
        compiled = _EXEC_CACHE.get(cache_key)

    if compiled is None:
        kernel = FusedRmsNormMxfp6Kernel(
            hidden_size,
            fmt=fmt,
            has_residual=has_residual,
            write_residual_out=write_residual_out,
            weight_is_fp32=weight_is_fp32,
            write_normed_out=write_normed_out,
            per_row_gs=per_row_gs,
            has_global_scale=has_global_scale,
            has_alpha=has_alpha,
            fast_math=fast_math,
            use_pdl=use_pdl,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=cache_key
        )
        weight_cute = Float32 if weight_is_fp32 else BFloat16
        bf16_ptr = make_ptr(BFloat16, 16, AddressSpace.gmem, assumed_align=16)
        w_ptr = make_ptr(weight_cute, 16, AddressSpace.gmem, assumed_align=16)
        u8_ptr = make_ptr(Uint8, 16, AddressSpace.gmem, assumed_align=16)
        f32_ptr = make_ptr(Float32, 4, AddressSpace.gmem, assumed_align=4)
        inv_gs_ptr = make_ptr(BFloat16, 2, AddressSpace.gmem, assumed_align=2)
        with torch.cuda.device(device_ordinal):
            if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("compile MXFP6 RMSNorm before CUDA graph capture")
            fresh = b12x_compile(
                kernel,
                bf16_ptr,
                bf16_ptr,
                bf16_ptr,
                w_ptr,
                bf16_ptr,
                u8_ptr,
                u8_ptr,
                f32_ptr,
                f32_ptr,
                f32_ptr,
                inv_gs_ptr,
                Int32(1),
                Float32(1e-6),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "quantization.fused_rmsnorm_mxfp6",
                    _KERNEL_CACHE_VERSION,
                    spec_key,
                ),
            )
        with _EXEC_CACHE_LOCK:
            compiled = _EXEC_CACHE.setdefault(cache_key, fresh)

    retain_program_carriers(compiled)
    for program in program_keys(compiled):
        record_program(program, compiled)

    bundle = FusedRmsNormMxfp6Bundle(
        compiled=compiled,
        hidden_size=hidden_size,
        fmt=fmt,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        weight_is_fp32=weight_is_fp32,
        write_normed_out=write_normed_out,
        per_row_gs=per_row_gs,
        has_global_scale=has_global_scale,
        has_alpha=has_alpha,
        fast_math=fast_math,
        use_pdl=use_pdl,
        device_ordinal=device_ordinal,
        max_m=max_m,
    )
    return attach_programs(bundle, compiled)


def fused_rmsnorm_mxfp6(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    eps: float = 1e-6,
    fmt: str = "e3m2",
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    normed_out: torch.Tensor | None = None,
    per_row_gs: bool = True,
    global_scale: torch.Tensor | None = None,
    w_gscale: torch.Tensor | None = None,
    alpha_out: torch.Tensor | None = None,
    inv_gs_out: torch.Tensor | None = None,
    fast_math: bool = False,
    use_pdl: bool = True,
    stream: cuda.CUstream | int | None = None,
) -> FusedRmsNormMxfp6Outputs:
    """Run fused [Residual-Add] + Pure-FP64 RMSNorm + Block-32 MXFP6 Quantize.

    All output buffers are caller-owned and CUDA-graph capture safe.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D (M, K), got shape {tuple(x.shape)}")
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"weight must be a torch.Tensor, got {type(weight).__name__}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"weight must have dtype bfloat16 or float32, got {weight.dtype}"
        )
    if isinstance(stream, bool):
        raise TypeError("stream must not be a bool")
    if (w_gscale is None) != (alpha_out is None):
        raise ValueError(
            "w_gscale and alpha_out must either both be provided or both be None"
        )

    per_row_gs = _require_bool(per_row_gs, "per_row_gs")
    fast_math = _require_bool(fast_math, "fast_math")
    use_pdl = _require_bool(use_pdl, "use_pdl")
    fmt = _require_fmt(fmt)
    _require_float(eps, "eps", min_value=0.0)

    has_residual = residual is not None
    write_residual_out = residual_out is not None
    write_normed_out = normed_out is not None
    has_global_scale = global_scale is not None
    has_alpha = w_gscale is not None
    weight_is_fp32 = weight.dtype == torch.float32
    _validate_mode_flags(
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        per_row_gs=per_row_gs,
        has_global_scale=has_global_scale,
    )
    hidden_size = int(x.shape[1])
    _validate_runtime_tensors(
        x=x,
        weight=weight,
        codes=codes,
        scales=scales,
        eps=eps,
        hidden_size=hidden_size,
        max_m=None,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        weight_is_fp32=weight_is_fp32,
        write_normed_out=write_normed_out,
        per_row_gs=per_row_gs,
        has_global_scale=has_global_scale,
        has_alpha=has_alpha,
        residual=residual,
        residual_out=residual_out,
        normed_out=normed_out,
        global_scale=global_scale,
        w_gscale=w_gscale,
        alpha_out=alpha_out,
        inv_gs_out=inv_gs_out,
    )
    bundle = compile_fused_rmsnorm_mxfp6(
        hidden_size,
        fmt=fmt,
        has_residual=has_residual,
        write_residual_out=write_residual_out,
        weight_is_fp32=weight_is_fp32,
        write_normed_out=write_normed_out,
        per_row_gs=per_row_gs,
        has_global_scale=has_global_scale,
        has_alpha=has_alpha,
        fast_math=fast_math,
        use_pdl=use_pdl,
        device=x.device,
    )
    bundle._launch_unchecked(
        x,
        weight,
        codes=codes,
        scales=scales,
        eps=eps,
        residual=residual,
        residual_out=residual_out,
        normed_out=normed_out,
        global_scale=global_scale,
        w_gscale=w_gscale,
        alpha_out=alpha_out,
        inv_gs_out=inv_gs_out,
        stream=stream,
    )
    return FusedRmsNormMxfp6Outputs(
        codes=codes,
        scales=scales,
        normed_out=normed_out,
        residual_out=residual_out,
        alpha_out=alpha_out,
        inv_gs_out=inv_gs_out,
    )


__all__ = [
    "Fp6ActFormat",
    "FusedRmsNormMxfp6Bundle",
    "FusedRmsNormMxfp6Kernel",
    "FusedRmsNormMxfp6Outputs",
    "SUPPORTED_FORMATS",
    "allocate_fused_rmsnorm_mxfp6_outputs",
    "compile_fused_rmsnorm_mxfp6",
    "fused_rmsnorm_mxfp6",
    "is_supported",
    "mxfp6_scale_storage_size",
]
