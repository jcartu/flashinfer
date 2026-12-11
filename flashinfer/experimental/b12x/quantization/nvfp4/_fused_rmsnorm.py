# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 single-launch fused [Residual-Add] + RMSNorm + NVFP4 block-16 quantization.

Eliminates 1 to 2 kernel launches and up to 2 full BF16 HBM round-trips per
normalization boundary by fusing:

1. Optional residual add (``h = BF16(x + residual)`` written once to
   ``residual_out``, either in-place on ``residual`` or out-of-place).
2. FP32 RMSNorm (``y = BF16(h * rsqrt(mean(h^2) + eps) * (w + weight_offset))``)
   supporting both BF16 and FP32 weights and Gemma-style ``weight_offset=1.0``.
3. Optional BF16 normed output emission (``normed_out``) for dual-consumer
   layers (for example, MoE router + NVFP4 projection) without a second read.
4. Optional dynamic per-row global scale computation
   (``gs = (448 * 6) / row_amax`` written to ``global_scale_out[row]``) or
   static scalar / per-row ``global_scale``.
5. Inline 16-element NVFP4 E2M1 + UE4M3 block quantization writing packed FP4
   bytes directly to ``fp4_out`` and UE4M3 block scales directly into either
   SM120 128x4 swizzled MMA layout (with deterministic zero-padding for rows
   ``[m, align_up(m, 128))``) or linear ``[m, k // 16]`` layout.
6. SM120 Programmatic Dependent Launch (PDL) wait at entry before any global
   access and dependent launch trigger at exit.

For ``64 <= K <= 4096``, every 16-element NVFP4 block stays 100% register-
resident (48 bytes static SMEM). For ``4096 < K <= 8192``, a single FP32
SMEM staging buffer (up to 32,816 bytes total static SMEM, <= 48 KiB)
holds the row across passes so HBM is still read exactly once.
"""

from __future__ import annotations

import math
import struct
from contextlib import nullcontext

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.math import align_up, div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u8,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.quantization import (
    quantize_block_fp4,
    quantize_block_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

FUSED_RMSNORM_NVFP4_THREADS = 256
FUSED_RMSNORM_NVFP4_WARPS = 8
FUSED_RMSNORM_NVFP4_MIN_K = 64
FUSED_RMSNORM_NVFP4_MAX_K = 8192
FUSED_RMSNORM_NVFP4_MAX_GRID_CTAS = 4096
FUSED_RMSNORM_NVFP4_MAX_M = (1 << 31) - 1 - 128 - FUSED_RMSNORM_NVFP4_MAX_GRID_CTAS
FUSED_RMSNORM_NVFP4_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
_NVFP4_MAX_PRODUCT = 448.0 * 6.0


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_float_param(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Fused RMSNorm NVFP4 {name} must be a real number, got {type(val).__name__}"
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Fused RMSNorm NVFP4 {name} must be finite, got {val!r}")
    try:
        narrowed = struct.unpack("f", struct.pack("f", fval))[0]
    except OverflowError as exc:
        raise ValueError(
            f"Fused RMSNorm NVFP4 {name} overflows float32, got {val!r}"
        ) from exc
    if not math.isfinite(narrowed):
        raise ValueError(
            f"Fused RMSNorm NVFP4 {name} is non-finite in float32, got {val!r}"
        )
    return float(narrowed)


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


@dsl_user_op
def _pack_f32x2_to_bf16_rn(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two FP32 values into BF16x2 with IEEE round-to-nearest-even (preserves +/-Inf)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _tensors_overlap_bytes(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Return True iff two contiguous tensors on the same device share any byte."""
    if lhs.device != rhs.device or lhs.numel() == 0 or rhs.numel() == 0:
        return False
    lhs_start = int(lhs.data_ptr())
    lhs_end = lhs_start + int(lhs.numel()) * int(lhs.element_size())
    rhs_start = int(rhs.data_ptr())
    rhs_end = rhs_start + int(rhs.numel()) * int(rhs.element_size())
    return lhs_start < rhs_end and rhs_start < lhs_end


def _validate_k_layout_dtype(
    *,
    k: int,
    scale_layout: str,
    weight_dtype: torch.dtype,
) -> None:
    if (
        not _is_valid_int(k)
        or k < FUSED_RMSNORM_NVFP4_MIN_K
        or k > FUSED_RMSNORM_NVFP4_MAX_K
        or k % 64 != 0
    ):
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires {FUSED_RMSNORM_NVFP4_MIN_K} <= k <= "
            f"{FUSED_RMSNORM_NVFP4_MAX_K} and k % 64 == 0, got k={k!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_RMSNORM_NVFP4_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"Fused RMSNorm NVFP4 scale_layout must be one of "
            f"{FUSED_RMSNORM_NVFP4_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    if weight_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(
            f"Fused RMSNorm NVFP4 requires bfloat16 or float32 weight, got {weight_dtype}"
        )


def _validate_fused_rmsnorm_geometry(
    *,
    k: int,
    scale_layout: str,
    weight_dtype: torch.dtype,
    eps: float,
    weight_offset: float,
) -> tuple[float, float]:
    _validate_k_layout_dtype(k=k, scale_layout=scale_layout, weight_dtype=weight_dtype)
    eps_f = _validate_float_param("eps", eps)
    if eps_f <= 0.0:
        raise ValueError(f"Fused RMSNorm NVFP4 eps must be > 0 in float32, got {eps!r}")
    off_f = _validate_float_param("weight_offset", weight_offset)
    return eps_f, off_f


def fused_rmsnorm_nvfp4_supported(
    *,
    m: int,
    k: int,
    scale_layout: str = "swizzled_128x4",
    weight_dtype: torch.dtype = torch.bfloat16,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> bool:
    """Return True iff the geometry and parameter contracts are supported.

    Checks tensor dimensions, layout, weight dtype, and scalar parameter
    validity only (does not probe SM12x or CUTLASS-DSL runtime availability).
    """
    if not _is_valid_int(m) or m < 1 or m > FUSED_RMSNORM_NVFP4_MAX_M:
        return False
    try:
        _validate_fused_rmsnorm_geometry(
            k=k,
            scale_layout=scale_layout,
            weight_dtype=weight_dtype,
            eps=eps,
            weight_offset=weight_offset,
        )
    except (TypeError, ValueError):
        return False
    return True


def fused_rmsnorm_nvfp4_scale_shape(
    m: int, k: int, *, scale_layout: str = "swizzled_128x4"
) -> tuple[int, int]:
    """Return the required 2D ``(rows, cols)`` shape for ``scale_out``."""
    if not _is_valid_int(m) or m < 0:
        raise ValueError(f"Fused RMSNorm NVFP4 m must be >= 0, got {m!r}")
    _validate_k_layout_dtype(
        k=k,
        scale_layout=scale_layout,
        weight_dtype=torch.bfloat16,
    )
    cols = int(k) // 16
    if m == 0:
        return (0, cols)
    rows = align_up(int(m), 128) if scale_layout == "swizzled_128x4" else int(m)
    return (rows, cols)


class FusedRmsNormNvfp4Kernel:
    """Single-launch SM120 CuTe-DSL [Residual-Add] + RMSNorm + NVFP4 quant kernel."""

    def __init__(
        self,
        *,
        max_m: int,
        k: int,
        scale_layout: str = "swizzled_128x4",
        weight_dtype: torch.dtype = torch.bfloat16,
        fuse_residual: bool = False,
        emit_normed: bool = False,
        dynamic_global_scale: bool = False,
        per_row_global_scale: bool = False,
        has_weight_offset: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_RMSNORM_NVFP4_MAX_M:
            raise ValueError(
                f"Fused RMSNorm NVFP4 requires 1 <= max_m <= {FUSED_RMSNORM_NVFP4_MAX_M}, "
                f"got {max_m!r}"
            )
        _validate_k_layout_dtype(
            k=k,
            scale_layout=scale_layout,
            weight_dtype=weight_dtype,
        )
        self.max_m = int(max_m)
        self.k = int(k)
        self.k_blocks = self.k // 16
        self.num_k_groups = self.k // 64
        # Fixed 256-thread (8-warp) CTA matches the 8-warp reduction and
        # parallel 4-byte swizzled scale zero-padding loop.
        self.threads = FUSED_RMSNORM_NVFP4_THREADS
        self.warps = FUSED_RMSNORM_NVFP4_WARPS
        self.chunks = (self.k_blocks + self.threads - 1) // self.threads
        self.use_smem_row = self.chunks > 1

        self.scale_layout = str(scale_layout)
        self.is_swizzled = self.scale_layout == "swizzled_128x4"
        self.weight_is_fp32 = weight_dtype == torch.float32
        self.fuse_residual = bool(fuse_residual)
        self.emit_normed = bool(emit_normed)
        self.dynamic_global_scale = bool(dynamic_global_scale)
        self.per_row_global_scale = bool(per_row_global_scale)
        self.has_weight_offset = bool(has_weight_offset)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)

        max_rows_work = align_up(self.max_m, 128) if self.is_swizzled else self.max_m
        self.grid_ctas = min(max_rows_work, FUSED_RMSNORM_NVFP4_MAX_GRID_CTAS)

    def smem_bytes(self) -> int:
        """Return static shared memory footprint in bytes (48 B..32,816 B, <= 48 KiB)."""
        base = 8 * 4 + 4 * 4  # red[8] + scalar[4] (padded to 16B)
        return base + (self.k * 4 if self.use_smem_row else 0)

    def _smem_cls(self):
        class S:
            pass

        ann = {
            "red": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "scalar": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
        }
        if self.use_smem_row:
            ann["row_buf"] = cute.struct.Align[
                cute.struct.MemRange[Float32, self.k], 16
            ]
        S.__annotations__ = ann
        return cute.struct(S)

    @cute.jit
    def _load_weight_16(self, w_base: Int64, k_blk: Int32):
        w_vals = cute.make_rmem_tensor((16,), Float32)
        if cutlass.const_expr(self.weight_is_fp32):
            off = w_base + Int64(k_blk * Int32(16)) * Int64(4)
            f0, f1, f2, f3 = ld_global_nc_v4_f32(off)
            f4, f5, f6, f7 = ld_global_nc_v4_f32(off + Int64(16))
            f8, f9, f10, f11 = ld_global_nc_v4_f32(off + Int64(32))
            f12, f13, f14, f15 = ld_global_nc_v4_f32(off + Int64(48))
            w_vals[0] = f0
            w_vals[1] = f1
            w_vals[2] = f2
            w_vals[3] = f3
            w_vals[4] = f4
            w_vals[5] = f5
            w_vals[6] = f6
            w_vals[7] = f7
            w_vals[8] = f8
            w_vals[9] = f9
            w_vals[10] = f10
            w_vals[11] = f11
            w_vals[12] = f12
            w_vals[13] = f13
            w_vals[14] = f14
            w_vals[15] = f15
        else:
            off = w_base + Int64(k_blk * Int32(16)) * Int64(2)
            u0, u1, u2, u3 = ld_global_nc_v4_u32(off)
            u4, u5, u6, u7 = ld_global_nc_v4_u32(off + Int64(16))
            us = (u0, u1, u2, u3, u4, u5, u6, u7)
            for i in cutlass.range_constexpr(8):
                v0, v1 = bfloat2_to_float2_scaled(us[i], Float32(1.0))
                w_vals[2 * i] = v0
                w_vals[2 * i + 1] = v1
        return w_vals

    @cute.jit
    def _store_bf16_16(self, dst_addr: Int64, vals: cute.Tensor):
        p0 = _pack_f32x2_to_bf16_rn(vals[0], vals[1])
        p1 = _pack_f32x2_to_bf16_rn(vals[2], vals[3])
        p2 = _pack_f32x2_to_bf16_rn(vals[4], vals[5])
        p3 = _pack_f32x2_to_bf16_rn(vals[6], vals[7])
        p4 = _pack_f32x2_to_bf16_rn(vals[8], vals[9])
        p5 = _pack_f32x2_to_bf16_rn(vals[10], vals[11])
        p6 = _pack_f32x2_to_bf16_rn(vals[12], vals[13])
        p7 = _pack_f32x2_to_bf16_rn(vals[14], vals[15])
        st_global_v4_u32(dst_addr, p0, p1, p2, p3)
        st_global_v4_u32(dst_addr + Int64(16), p4, p5, p6, p7)

    @cute.jit
    def _scale_byte_addr(self, sf_base: Int64, row: Int64, k_blk: Int32) -> Int64:
        if cutlass.const_expr(self.is_swizzled):
            row_tile = row >> Int64(7)
            row_in_128 = Int32(row & Int64(127))
            quarter = row_in_128 >> Int32(5)
            lane32 = row_in_128 & Int32(31)
            k_group = k_blk >> Int32(2)
            k_in_4 = k_blk & Int32(3)
            return (
                sf_base
                + row_tile * Int64(self.num_k_groups * 512)
                + Int64(k_group) * Int64(512)
                + Int64(lane32 * Int32(16) + quarter * Int32(4) + k_in_4)
            )
        else:
            return sf_base + row * Int64(self.k_blocks) + Int64(k_blk)

    @cute.jit
    def _cta_reduce_sum_lane0(self, val: Float32, tid: Int32, smem_red) -> Float32:
        """CTA sum reduction; return value is valid on warp 0 / thread 0 only."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        s = val
        s = s + cute.arch.shuffle_sync_bfly(s, offset=16)
        s = s + cute.arch.shuffle_sync_bfly(s, offset=8)
        s = s + cute.arch.shuffle_sync_bfly(s, offset=4)
        s = s + cute.arch.shuffle_sync_bfly(s, offset=2)
        s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
        if lane == Int32(0):
            smem_red[warp] = s
        cute.arch.sync_threads()
        total = Float32(0.0)
        if warp == Int32(0):
            w_val = smem_red[lane] if lane < Int32(8) else Float32(0.0)
            w_val = w_val + cute.arch.shuffle_sync_bfly(w_val, offset=4)
            w_val = w_val + cute.arch.shuffle_sync_bfly(w_val, offset=2)
            w_val = w_val + cute.arch.shuffle_sync_bfly(w_val, offset=1)
            total = w_val
        return total

    @cute.jit
    def _cta_reduce_max_lane0(self, val: Float32, tid: Int32, smem_red) -> Float32:
        """CTA max reduction; return value is valid on warp 0 / thread 0 only."""
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        m = val
        m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=16))
        m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=8))
        m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=4))
        m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=2))
        m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=1))
        if lane == Int32(0):
            smem_red[warp] = m
        cute.arch.sync_threads()
        total = Float32(0.0)
        if warp == Int32(0):
            w_val = smem_red[lane] if lane < Int32(8) else Float32(0.0)
            w_val = fmax_f32(w_val, cute.arch.shuffle_sync_bfly(w_val, offset=4))
            w_val = fmax_f32(w_val, cute.arch.shuffle_sync_bfly(w_val, offset=2))
            w_val = fmax_f32(w_val, cute.arch.shuffle_sync_bfly(w_val, offset=1))
            total = w_val
        return total

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Pointer,
        residual_bf16: cute.Pointer,
        residual_out_bf16: cute.Pointer,
        weight_ptr: cute.Pointer,
        global_scale_in: cute.Pointer,
        global_scale_out: cute.Pointer,
        normed_out_bf16: cute.Pointer,
        fp4_out_u8: cute.Pointer,
        scale_out_u8: cute.Pointer,
        eps: Float32,
        weight_offset: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16,
            residual_bf16,
            residual_out_bf16,
            weight_ptr,
            global_scale_in,
            global_scale_out,
            normed_out_bf16,
            fp4_out_u8,
            scale_out_u8,
            eps,
            weight_offset,
            runtime_m,
            runtime_rows_padded,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Pointer,
        residual_bf16: cute.Pointer,
        residual_out_bf16: cute.Pointer,
        weight_ptr: cute.Pointer,
        global_scale_in: cute.Pointer,
        global_scale_out: cute.Pointer,
        normed_out_bf16: cute.Pointer,
        fp4_out_u8: cute.Pointer,
        scale_out_u8: cute.Pointer,
        eps: Float32,
        weight_offset: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
    ):
        bid_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        bid = Int32(bid_x)
        tid = Int32(tid_x)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
        smem_red = storage.red.get_tensor(cute.make_layout((8,)))
        smem_scalar = storage.scalar.get_tensor(cute.make_layout((4,)))
        if cutlass.const_expr(self.use_smem_row):
            smem_row = storage.row_buf.get_tensor(cute.make_layout((self.k,)))

        x_root = Int64(x_bf16.toint())
        res_in_root = Int64(residual_bf16.toint())
        res_out_root = Int64(residual_out_bf16.toint())
        w_root = Int64(weight_ptr.toint())
        gs_in_t = _flat(global_scale_in)
        gs_out_root = Int64(global_scale_out.toint())
        norm_out_root = Int64(normed_out_bf16.toint())
        fp4_root = Int64(fp4_out_u8.toint())
        sf_root = Int64(scale_out_u8.toint())

        inv_k = Float32(1.0 / float(self.k))

        row = Int64(bid)
        rows_bound = Int64(runtime_rows_padded)
        m_bound = Int64(runtime_m)
        row_stride = Int64(self.grid_ctas)
        while row < rows_bound:
            if row < m_bound:
                row_bf16_off = row * Int64(self.k) * Int64(2)
                x_row = x_root + row_bf16_off
                res_in_row = res_in_root + row_bf16_off
                res_out_row = res_out_root + row_bf16_off
                norm_out_row = norm_out_root + row_bf16_off
                fp4_row = fp4_root + row * Int64(self.k // 2)

                if cutlass.const_expr(not self.use_smem_row):
                    # Fast register-resident path (64 <= K <= 4096): 1 block-16 per thread
                    h_vals = cute.make_rmem_tensor((16,), Float32)
                    local_sq = Float32(0.0)
                    local_hmax = Float32(0.0)
                    if tid < Int32(self.k_blocks):
                        blk_off = Int64(tid * Int32(16)) * Int64(2)
                        x0, x1, x2, x3 = ld_global_v4_u32(x_row + blk_off)
                        x4, x5, x6, x7 = ld_global_v4_u32(x_row + blk_off + Int64(16))
                        xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                        if cutlass.const_expr(self.fuse_residual):
                            r0, r1, r2, r3 = ld_global_v4_u32(res_in_row + blk_off)
                            r4, r5, r6, r7 = ld_global_v4_u32(
                                res_in_row + blk_off + Int64(16)
                            )
                            rs = (r0, r1, r2, r3, r4, r5, r6, r7)
                            for i in cutlass.range_constexpr(8):
                                vx0, vx1 = bfloat2_to_float2_scaled(xs[i], Float32(1.0))
                                vr0, vr1 = bfloat2_to_float2_scaled(rs[i], Float32(1.0))
                                s0 = Float32(BFloat16(vx0 + vr0))
                                s1 = Float32(BFloat16(vx1 + vr1))
                                h_vals[2 * i] = s0
                                h_vals[2 * i + 1] = s1
                                local_hmax = fmax_f32(
                                    local_hmax, fmax_f32(fabs_f32(s0), fabs_f32(s1))
                                )
                                local_sq = local_sq + s0 * s0 + s1 * s1
                            self._store_bf16_16(res_out_row + blk_off, h_vals)
                        else:
                            for i in cutlass.range_constexpr(8):
                                vx0, vx1 = bfloat2_to_float2_scaled(xs[i], Float32(1.0))
                                h_vals[2 * i] = vx0
                                h_vals[2 * i + 1] = vx1
                                local_hmax = fmax_f32(
                                    local_hmax, fmax_f32(fabs_f32(vx0), fabs_f32(vx1))
                                )
                                local_sq = local_sq + vx0 * vx0 + vx1 * vx1

                    total_sq = self._cta_reduce_sum_lane0(local_sq, tid, smem_red)
                    cute.arch.sync_threads()
                    row_hmax = self._cta_reduce_max_lane0(local_hmax, tid, smem_red)
                    if tid == Int32(0):
                        h_scale = Float32(1.0)
                        if row_hmax > Float32(1.0e16):
                            if row_hmax <= Float32(3.4028235e38):
                                s_ref = row_hmax
                                if eps > Float32(1.0e30):
                                    eps_sqrt = div_rn_f32(
                                        Float32(1.0), cute.math.rsqrt(eps)
                                    )
                                    s_ref = fmax_f32(s_ref, eps_sqrt)
                                h_scale = div_rn_f32(Float32(1.0), s_ref)
                        elif eps > Float32(1.0e30):
                            if row_hmax <= Float32(3.4028235e38):
                                eps_sqrt = div_rn_f32(
                                    Float32(1.0), cute.math.rsqrt(eps)
                                )
                                s_ref = fmax_f32(row_hmax, eps_sqrt)
                                h_scale = div_rn_f32(Float32(1.0), s_ref)
                        elif row_hmax > Float32(0.0):
                            if row_hmax < Float32(1.0e-15):
                                if eps < Float32(1.0e-4):
                                    h_scale = Float32(1.1805916207174113e21)  # 2**70
                        smem_scalar[2] = h_scale
                        if h_scale == Float32(1.0):
                            smem_scalar[0] = cute.math.rsqrt(
                                total_sq * inv_k + eps, fastmath=self.fast_math
                            )
                    cute.arch.sync_threads()
                    h_scale = smem_scalar[2]
                    if h_scale != Float32(1.0):
                        scaled_sq = Float32(0.0)
                        if tid < Int32(self.k_blocks):
                            for i in cutlass.range_constexpr(16):
                                hs = h_vals[i] * h_scale
                                scaled_sq = scaled_sq + hs * hs
                        total_scaled_sq = self._cta_reduce_sum_lane0(
                            scaled_sq, tid, smem_red
                        )
                        if tid == Int32(0):
                            eps_s = (eps * h_scale) * h_scale
                            inv_rms_s = cute.math.rsqrt(
                                total_scaled_sq * inv_k + eps_s,
                                fastmath=self.fast_math,
                            )
                            combined = h_scale * inv_rms_s
                            if combined <= Float32(3.4028235e38):
                                smem_scalar[0] = combined
                                smem_scalar[2] = Float32(1.0)
                            else:
                                smem_scalar[0] = inv_rms_s
                        cute.arch.sync_threads()
                    inv_rms = smem_scalar[0]
                    h_scale = smem_scalar[2]

                    y_vals = cute.make_rmem_tensor((16,), Float32)
                    blk_amax = Float32(0.0)
                    if tid < Int32(self.k_blocks):
                        w_vals = self._load_weight_16(w_root, tid)
                        for i in cutlass.range_constexpr(16):
                            w_eff = (
                                w_vals[i] + weight_offset
                                if cutlass.const_expr(self.has_weight_offset)
                                else w_vals[i]
                            )
                            yv = Float32(
                                BFloat16(((h_vals[i] * h_scale) * inv_rms) * w_eff)
                            )
                            y_vals[i] = yv
                            ay = fabs_f32(yv)
                            if ay <= Float32(3.4028235e38):
                                blk_amax = fmax_f32(blk_amax, ay)
                            else:
                                blk_amax = Float32(Float32.inf)
                        if cutlass.const_expr(self.emit_normed):
                            self._store_bf16_16(
                                norm_out_row + Int64(tid * Int32(16)) * Int64(2),
                                y_vals,
                            )

                    if cutlass.const_expr(self.dynamic_global_scale):
                        row_amax = self._cta_reduce_max_lane0(blk_amax, tid, smem_red)
                        if tid == Int32(0):
                            dyn_gs = Float32(1.0)
                            if row_amax > Float32(1.0e-12):
                                if row_amax <= Float32(3.4028235e38):
                                    dyn_gs = div_rn_f32(
                                        Float32(_NVFP4_MAX_PRODUCT), row_amax
                                    )
                            st_global_f32(gs_out_root + row * Int64(4), dyn_gs)
                            smem_scalar[1] = dyn_gs
                        cute.arch.sync_threads()
                        gs = smem_scalar[1]
                    else:
                        gs_idx = (
                            Int32(row)
                            if cutlass.const_expr(self.per_row_global_scale)
                            else Int32(0)
                        )
                        gs = Float32(gs_in_t[gs_idx])

                    if tid < Int32(self.k_blocks):
                        if cutlass.const_expr(self.fast_math):
                            packed64, scale_b = quantize_block_fp4_fast(
                                y_vals, blk_amax, gs
                            )
                        else:
                            packed64, scale_b = quantize_block_fp4(y_vals, blk_amax, gs)
                        st_global_u64(fp4_row + Int64(tid) * Int64(8), packed64)
                        st_global_u8(self._scale_byte_addr(sf_root, row, tid), scale_b)
                else:
                    # SMEM-staged path (4096 < K <= 8192): single HBM read, <= 32.8 KiB SMEM
                    local_sq = Float32(0.0)
                    local_hmax = Float32(0.0)
                    for ch in cutlass.range_constexpr(self.chunks):
                        k_blk = Int32(ch * self.threads) + tid
                        if k_blk < Int32(self.k_blocks):
                            blk_off = Int64(k_blk * Int32(16)) * Int64(2)
                            h_vals = cute.make_rmem_tensor((16,), Float32)
                            x0, x1, x2, x3 = ld_global_v4_u32(x_row + blk_off)
                            x4, x5, x6, x7 = ld_global_v4_u32(
                                x_row + blk_off + Int64(16)
                            )
                            xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                            if cutlass.const_expr(self.fuse_residual):
                                r0, r1, r2, r3 = ld_global_v4_u32(res_in_row + blk_off)
                                r4, r5, r6, r7 = ld_global_v4_u32(
                                    res_in_row + blk_off + Int64(16)
                                )
                                rs = (r0, r1, r2, r3, r4, r5, r6, r7)
                                for i in cutlass.range_constexpr(8):
                                    vx0, vx1 = bfloat2_to_float2_scaled(
                                        xs[i], Float32(1.0)
                                    )
                                    vr0, vr1 = bfloat2_to_float2_scaled(
                                        rs[i], Float32(1.0)
                                    )
                                    s0 = Float32(BFloat16(vx0 + vr0))
                                    s1 = Float32(BFloat16(vx1 + vr1))
                                    h_vals[2 * i] = s0
                                    h_vals[2 * i + 1] = s1
                                    local_hmax = fmax_f32(
                                        local_hmax,
                                        fmax_f32(fabs_f32(s0), fabs_f32(s1)),
                                    )
                                    local_sq = local_sq + s0 * s0 + s1 * s1
                                self._store_bf16_16(res_out_row + blk_off, h_vals)
                            else:
                                for i in cutlass.range_constexpr(8):
                                    vx0, vx1 = bfloat2_to_float2_scaled(
                                        xs[i], Float32(1.0)
                                    )
                                    h_vals[2 * i] = vx0
                                    h_vals[2 * i + 1] = vx1
                                    local_hmax = fmax_f32(
                                        local_hmax,
                                        fmax_f32(fabs_f32(vx0), fabs_f32(vx1)),
                                    )
                                    local_sq = local_sq + vx0 * vx0 + vx1 * vx1
                            sm_base = k_blk * Int32(16)
                            for i in cutlass.range_constexpr(16):
                                smem_row[sm_base + Int32(i)] = h_vals[i]

                    total_sq = self._cta_reduce_sum_lane0(local_sq, tid, smem_red)
                    cute.arch.sync_threads()
                    row_hmax = self._cta_reduce_max_lane0(local_hmax, tid, smem_red)
                    if tid == Int32(0):
                        h_scale = Float32(1.0)
                        if row_hmax > Float32(1.0e16):
                            if row_hmax <= Float32(3.4028235e38):
                                s_ref = row_hmax
                                if eps > Float32(1.0e30):
                                    eps_sqrt = div_rn_f32(
                                        Float32(1.0), cute.math.rsqrt(eps)
                                    )
                                    s_ref = fmax_f32(s_ref, eps_sqrt)
                                h_scale = div_rn_f32(Float32(1.0), s_ref)
                        elif eps > Float32(1.0e30):
                            if row_hmax <= Float32(3.4028235e38):
                                eps_sqrt = div_rn_f32(
                                    Float32(1.0), cute.math.rsqrt(eps)
                                )
                                s_ref = fmax_f32(row_hmax, eps_sqrt)
                                h_scale = div_rn_f32(Float32(1.0), s_ref)
                        elif row_hmax > Float32(0.0):
                            if row_hmax < Float32(1.0e-15):
                                if eps < Float32(1.0e-4):
                                    h_scale = Float32(1.1805916207174113e21)  # 2**70
                        smem_scalar[2] = h_scale
                        if h_scale == Float32(1.0):
                            smem_scalar[0] = cute.math.rsqrt(
                                total_sq * inv_k + eps, fastmath=self.fast_math
                            )
                    cute.arch.sync_threads()
                    h_scale = smem_scalar[2]
                    if h_scale != Float32(1.0):
                        scaled_sq = Float32(0.0)
                        for ch in cutlass.range_constexpr(self.chunks):
                            k_blk = Int32(ch * self.threads) + tid
                            if k_blk < Int32(self.k_blocks):
                                sm_base = k_blk * Int32(16)
                                for i in cutlass.range_constexpr(16):
                                    hs = smem_row[sm_base + Int32(i)] * h_scale
                                    scaled_sq = scaled_sq + hs * hs
                        total_scaled_sq = self._cta_reduce_sum_lane0(
                            scaled_sq, tid, smem_red
                        )
                        if tid == Int32(0):
                            eps_s = (eps * h_scale) * h_scale
                            inv_rms_s = cute.math.rsqrt(
                                total_scaled_sq * inv_k + eps_s,
                                fastmath=self.fast_math,
                            )
                            combined = h_scale * inv_rms_s
                            if combined <= Float32(3.4028235e38):
                                smem_scalar[0] = combined
                                smem_scalar[2] = Float32(1.0)
                            else:
                                smem_scalar[0] = inv_rms_s
                        cute.arch.sync_threads()
                    inv_rms = smem_scalar[0]
                    h_scale = smem_scalar[2]

                    if cutlass.const_expr(self.dynamic_global_scale):
                        local_amax = Float32(0.0)
                        for ch in cutlass.range_constexpr(self.chunks):
                            k_blk = Int32(ch * self.threads) + tid
                            if k_blk < Int32(self.k_blocks):
                                w_vals = self._load_weight_16(w_root, k_blk)
                                y_vals = cute.make_rmem_tensor((16,), Float32)
                                sm_base = k_blk * Int32(16)
                                for i in cutlass.range_constexpr(16):
                                    w_eff = (
                                        w_vals[i] + weight_offset
                                        if cutlass.const_expr(self.has_weight_offset)
                                        else w_vals[i]
                                    )
                                    yv = Float32(
                                        BFloat16(
                                            (
                                                (smem_row[sm_base + Int32(i)] * h_scale)
                                                * inv_rms
                                            )
                                            * w_eff
                                        )
                                    )
                                    y_vals[i] = yv
                                    smem_row[sm_base + Int32(i)] = yv
                                    ay = fabs_f32(yv)
                                    if ay <= Float32(3.4028235e38):
                                        local_amax = fmax_f32(local_amax, ay)
                                    else:
                                        local_amax = Float32(Float32.inf)
                                if cutlass.const_expr(self.emit_normed):
                                    self._store_bf16_16(
                                        norm_out_row
                                        + Int64(k_blk * Int32(16)) * Int64(2),
                                        y_vals,
                                    )
                        row_amax = self._cta_reduce_max_lane0(local_amax, tid, smem_red)
                        if tid == Int32(0):
                            dyn_gs = Float32(1.0)
                            if row_amax > Float32(1.0e-12):
                                if row_amax <= Float32(3.4028235e38):
                                    dyn_gs = div_rn_f32(
                                        Float32(_NVFP4_MAX_PRODUCT), row_amax
                                    )
                            st_global_f32(gs_out_root + row * Int64(4), dyn_gs)
                            smem_scalar[1] = dyn_gs
                        cute.arch.sync_threads()
                        gs = smem_scalar[1]

                        for ch in cutlass.range_constexpr(self.chunks):
                            k_blk = Int32(ch * self.threads) + tid
                            if k_blk < Int32(self.k_blocks):
                                y_vals = cute.make_rmem_tensor((16,), Float32)
                                blk_amax = Float32(0.0)
                                sm_base = k_blk * Int32(16)
                                for i in cutlass.range_constexpr(16):
                                    yv = smem_row[sm_base + Int32(i)]
                                    y_vals[i] = yv
                                    ay = fabs_f32(yv)
                                    if ay <= Float32(3.4028235e38):
                                        blk_amax = fmax_f32(blk_amax, ay)
                                    else:
                                        blk_amax = Float32(Float32.inf)
                                if cutlass.const_expr(self.fast_math):
                                    packed64, scale_b = quantize_block_fp4_fast(
                                        y_vals, blk_amax, gs
                                    )
                                else:
                                    packed64, scale_b = quantize_block_fp4(
                                        y_vals, blk_amax, gs
                                    )
                                st_global_u64(
                                    fp4_row + Int64(k_blk) * Int64(8), packed64
                                )
                                st_global_u8(
                                    self._scale_byte_addr(sf_root, row, k_blk), scale_b
                                )
                    else:
                        gs_idx = (
                            Int32(row)
                            if cutlass.const_expr(self.per_row_global_scale)
                            else Int32(0)
                        )
                        gs = Float32(gs_in_t[gs_idx])
                        for ch in cutlass.range_constexpr(self.chunks):
                            k_blk = Int32(ch * self.threads) + tid
                            if k_blk < Int32(self.k_blocks):
                                w_vals = self._load_weight_16(w_root, k_blk)
                                y_vals = cute.make_rmem_tensor((16,), Float32)
                                blk_amax = Float32(0.0)
                                sm_base = k_blk * Int32(16)
                                for i in cutlass.range_constexpr(16):
                                    w_eff = (
                                        w_vals[i] + weight_offset
                                        if cutlass.const_expr(self.has_weight_offset)
                                        else w_vals[i]
                                    )
                                    yv = Float32(
                                        BFloat16(
                                            (
                                                (smem_row[sm_base + Int32(i)] * h_scale)
                                                * inv_rms
                                            )
                                            * w_eff
                                        )
                                    )
                                    y_vals[i] = yv
                                    ay = fabs_f32(yv)
                                    if ay <= Float32(3.4028235e38):
                                        blk_amax = fmax_f32(blk_amax, ay)
                                    else:
                                        blk_amax = Float32(Float32.inf)
                                if cutlass.const_expr(self.emit_normed):
                                    self._store_bf16_16(
                                        norm_out_row
                                        + Int64(k_blk * Int32(16)) * Int64(2),
                                        y_vals,
                                    )
                                if cutlass.const_expr(self.fast_math):
                                    packed64, scale_b = quantize_block_fp4_fast(
                                        y_vals, blk_amax, gs
                                    )
                                else:
                                    packed64, scale_b = quantize_block_fp4(
                                        y_vals, blk_amax, gs
                                    )
                                st_global_u64(
                                    fp4_row + Int64(k_blk) * Int64(8), packed64
                                )
                                st_global_u8(
                                    self._scale_byte_addr(sf_root, row, k_blk), scale_b
                                )

                # Synchronize before reusing SMEM on the next grid-strided row.
                cute.arch.sync_threads()
            else:
                # Zero padding row in swizzled_128x4 scale storage (4 bytes per k_group).
                if cutlass.const_expr(self.is_swizzled):
                    if tid < Int32(self.num_k_groups):
                        row_tile = row >> Int64(7)
                        row_in_128 = Int32(row & Int64(127))
                        quarter = row_in_128 >> Int32(5)
                        lane32 = row_in_128 & Int32(31)
                        pad_off = (
                            row_tile * Int64(self.num_k_groups * 512)
                            + Int64(tid) * Int64(512)
                            + Int64(lane32 * Int32(16) + quarter * Int32(4))
                        )
                        st_global_u32(sf_root + pad_off, Uint32(0))
            row = row + row_stride

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def _restore_fused_rmsnorm_nvfp4_bundle(
    kernels: tuple[object],
    metadata: dict[str, object],
) -> _FusedRmsNormNvfp4Bundle:
    return _FusedRmsNormNvfp4Bundle(
        kernels,
        max_m=int(metadata["max_m"]),
        k=int(metadata["k"]),
        scale_layout=str(metadata["scale_layout"]),
        weight_dtype=metadata["weight_dtype"],
        fuse_residual=bool(metadata["fuse_residual"]),
        emit_normed=bool(metadata["emit_normed"]),
        dynamic_global_scale=bool(metadata["dynamic_global_scale"]),
        per_row_global_scale=bool(metadata["per_row_global_scale"]),
        has_weight_offset=bool(metadata["has_weight_offset"]),
        fast_math=bool(metadata["fast_math"]),
        use_pdl=bool(metadata["use_pdl"]),
        grid_ctas=int(metadata["grid_ctas"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )


class _FusedRmsNormNvfp4Bundle(tuple):
    """Compiled fused RMSNorm + NVFP4 bundle carrying validated metadata."""

    def __new__(
        cls,
        kernels: tuple[object],
        *,
        max_m: int,
        k: int,
        scale_layout: str,
        weight_dtype: torch.dtype,
        fuse_residual: bool,
        emit_normed: bool,
        dynamic_global_scale: bool,
        per_row_global_scale: bool,
        has_weight_offset: bool,
        fast_math: bool,
        use_pdl: bool,
        grid_ctas: int,
        device_ordinal: int,
    ):
        obj = super().__new__(cls, kernels)
        obj.max_m = int(max_m)
        obj.k = int(k)
        obj.scale_layout = str(scale_layout)
        obj.weight_dtype = weight_dtype
        obj.fuse_residual = bool(fuse_residual)
        obj.emit_normed = bool(emit_normed)
        obj.dynamic_global_scale = bool(dynamic_global_scale)
        obj.per_row_global_scale = bool(per_row_global_scale)
        obj.has_weight_offset = bool(has_weight_offset)
        obj.fast_math = bool(fast_math)
        obj.use_pdl = bool(use_pdl)
        obj.grid_ctas = int(grid_ctas)
        obj.device_ordinal = int(device_ordinal)
        return obj

    def _metadata(self) -> dict[str, object]:
        return {
            "max_m": self.max_m,
            "k": self.k,
            "scale_layout": self.scale_layout,
            "weight_dtype": self.weight_dtype,
            "fuse_residual": self.fuse_residual,
            "emit_normed": self.emit_normed,
            "dynamic_global_scale": self.dynamic_global_scale,
            "per_row_global_scale": self.per_row_global_scale,
            "has_weight_offset": self.has_weight_offset,
            "fast_math": self.fast_math,
            "use_pdl": self.use_pdl,
            "grid_ctas": self.grid_ctas,
            "device_ordinal": self.device_ordinal,
        }

    def __reduce__(self):
        return (_restore_fused_rmsnorm_nvfp4_bundle, (tuple(self), self._metadata()))

    def __copy__(self):
        return _restore_fused_rmsnorm_nvfp4_bundle(tuple(self), self._metadata())

    def __deepcopy__(self, memo):
        return _restore_fused_rmsnorm_nvfp4_bundle(tuple(self), dict(self._metadata()))


_COMPILED_CACHE: dict[tuple, _FusedRmsNormNvfp4Bundle] = {}
register_program_cache(_COMPILED_CACHE)


def compile_fused_rmsnorm_nvfp4(
    *,
    max_m: int,
    k: int,
    scale_layout: str = "swizzled_128x4",
    weight_dtype: torch.dtype = torch.bfloat16,
    fuse_residual: bool = False,
    emit_normed: bool = False,
    dynamic_global_scale: bool = False,
    per_row_global_scale: bool = False,
    has_weight_offset: bool = False,
    fast_math: bool = False,
    device_ordinal: int | None = None,
) -> _FusedRmsNormNvfp4Bundle:
    """Compile (or retrieve cached) single-launch fused RMSNorm + NVFP4 kernel."""
    if not _is_valid_int(max_m) or max_m < 1:
        raise ValueError(f"Fused RMSNorm NVFP4 requires max_m >= 1, got {max_m!r}")
    _validate_k_layout_dtype(
        k=k,
        scale_layout=scale_layout,
        weight_dtype=weight_dtype,
    )
    if dynamic_global_scale and per_row_global_scale:
        raise ValueError(
            "Fused RMSNorm NVFP4 cannot enable both dynamic_global_scale and "
            "per_row_global_scale"
        )
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    dev = torch.device("cuda", dev_idx)
    use_pdl = sm120_consumer_pdl_enabled(dev, default=True)

    kernel = FusedRmsNormNvfp4Kernel(
        max_m=int(max_m),
        k=int(k),
        scale_layout=scale_layout,
        weight_dtype=weight_dtype,
        fuse_residual=fuse_residual,
        emit_normed=emit_normed,
        dynamic_global_scale=dynamic_global_scale,
        per_row_global_scale=per_row_global_scale,
        has_weight_offset=has_weight_offset,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )
    spec_key = (
        int(kernel.grid_ctas),
        int(k),
        str(scale_layout),
        str(weight_dtype),
        bool(fuse_residual),
        bool(emit_normed),
        bool(dynamic_global_scale),
        bool(per_row_global_scale),
        bool(has_weight_offset),
        bool(fast_math),
        bool(use_pdl),
    )
    cache_key = (dev_idx, int(max_m), *spec_key)
    cached = _COMPILED_CACHE.get(cache_key)
    if cached is not None:
        return cached

    gmem = cute.AddressSpace.gmem
    p_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    p_w = make_ptr(
        Float32 if weight_dtype == torch.float32 else BFloat16,
        16,
        gmem,
        assumed_align=16,
    )
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)
    rows_pad = (
        align_up(int(max_m), 128) if scale_layout == "swizzled_128x4" else int(max_m)
    )

    device_ctx = (
        torch.cuda.device(dev_idx) if torch.cuda.is_available() else nullcontext()
    )
    with device_ctx:
        stream = current_cuda_stream()
        c_kernel = b12x_compile(
            kernel,
            p_bf16,
            p_bf16,
            p_bf16,
            p_w,
            p_f32,
            p_f32,
            p_bf16,
            p_u8,
            p_u8,
            Float32(1e-6),
            Float32(0.0),
            Int32(max_m),
            Int32(rows_pad),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "quantization.fused_rmsnorm_nvfp4",
                1,
                spec_key,
                labels=(
                    "grid_ctas",
                    "k",
                    "scale_layout",
                    "weight_dtype",
                    "fuse_residual",
                    "emit_normed",
                    "dynamic_global_scale",
                    "per_row_global_scale",
                    "has_weight_offset",
                    "fast_math",
                    "use_pdl",
                ),
            ),
        )

    bundle = _FusedRmsNormNvfp4Bundle(
        (c_kernel,),
        max_m=int(max_m),
        k=int(k),
        scale_layout=scale_layout,
        weight_dtype=weight_dtype,
        fuse_residual=fuse_residual,
        emit_normed=emit_normed,
        dynamic_global_scale=dynamic_global_scale,
        per_row_global_scale=per_row_global_scale,
        has_weight_offset=has_weight_offset,
        fast_math=fast_math,
        use_pdl=use_pdl,
        grid_ctas=kernel.grid_ctas,
        device_ordinal=dev_idx,
    )
    _COMPILED_CACHE[cache_key] = bundle
    return bundle


def launch_fused_rmsnorm_nvfp4(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    global_scale_out: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    normed_out: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    scale_layout: str = "swizzled_128x4",
    fast_math: bool = False,
    compiled: _FusedRmsNormNvfp4Bundle | None = None,
    max_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate inputs and launch fused [Residual-Add] + RMSNorm + NVFP4 quant."""
    if x.ndim != 2:
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires 2D x, got shape {tuple(x.shape)}"
        )
    if x.dtype != torch.bfloat16:
        raise TypeError(f"Fused RMSNorm NVFP4 requires bfloat16 x, got {x.dtype}")
    if not x.is_contiguous() or int(x.data_ptr()) % 16 != 0:
        raise ValueError("Fused RMSNorm NVFP4 requires 16-byte aligned contiguous x")

    m, k = int(x.shape[0]), int(x.shape[1])
    eps_f, off_f = _validate_fused_rmsnorm_geometry(
        k=k,
        scale_layout=scale_layout,
        weight_dtype=weight.dtype,
        eps=eps,
        weight_offset=weight_offset,
    )
    if weight.ndim != 1 or int(weight.shape[0]) != k:
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires 1D weight of length {k}, "
            f"got {tuple(weight.shape)}"
        )
    if (
        not weight.is_contiguous()
        or weight.device != x.device
        or int(weight.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires 16-byte aligned contiguous weight on {x.device}"
        )

    fuse_residual = residual is not None
    if not fuse_residual and residual_out is not None:
        raise ValueError(
            "Fused RMSNorm NVFP4 residual_out requires residual to be provided"
        )
    eff_res_out = residual if (fuse_residual and residual_out is None) else residual_out
    emit_normed = normed_out is not None
    dynamic_gs = global_scale is None
    if dynamic_gs:
        if global_scale_out is None:
            raise ValueError(
                "Fused RMSNorm NVFP4 requires global_scale_out when global_scale is None"
            )
        per_row_gs = False
    else:
        if global_scale_out is not None:
            raise ValueError(
                "Fused RMSNorm NVFP4 accepts either static global_scale or "
                "dynamic global_scale_out, not both"
            )
        if global_scale.dtype != torch.float32:
            raise TypeError(
                f"Fused RMSNorm NVFP4 requires float32 global_scale, got {global_scale.dtype}"
            )
        if (
            not global_scale.is_contiguous()
            or global_scale.device != x.device
            or int(global_scale.data_ptr()) % 4 != 0
        ):
            raise ValueError(
                f"Fused RMSNorm NVFP4 requires 4-byte aligned contiguous global_scale on {x.device}"
            )
        gs_numel = int(global_scale.numel())
        if gs_numel == 1:
            per_row_gs = bool(
                compiled is not None
                and isinstance(compiled, _FusedRmsNormNvfp4Bundle)
                and compiled.per_row_global_scale
                and m == 1
            )
        elif gs_numel == m:
            per_row_gs = True
        else:
            raise ValueError(
                f"Fused RMSNorm NVFP4 global_scale must have 1 or m={m} elements, "
                f"got {gs_numel}"
            )

    if dynamic_gs:
        assert global_scale_out is not None
        if global_scale_out.dtype != torch.float32:
            raise TypeError(
                f"Fused RMSNorm NVFP4 requires float32 global_scale_out, "
                f"got {global_scale_out.dtype}"
            )
        if (
            global_scale_out.ndim != 1
            or int(global_scale_out.shape[0]) != m
            or not global_scale_out.is_contiguous()
            or global_scale_out.device != x.device
            or int(global_scale_out.data_ptr()) % 4 != 0
        ):
            raise ValueError(
                f"Fused RMSNorm NVFP4 requires 4-byte aligned contiguous 1D "
                f"global_scale_out of length {m} on {x.device}"
            )

    for opt_name, opt_t in (
        ("residual", residual),
        ("residual_out", eff_res_out),
        ("normed_out", normed_out),
    ):
        if opt_t is None:
            continue
        if opt_t.dtype != torch.bfloat16:
            raise TypeError(
                f"Fused RMSNorm NVFP4 requires bfloat16 {opt_name}, got {opt_t.dtype}"
            )
        if (
            tuple(opt_t.shape) != (m, k)
            or not opt_t.is_contiguous()
            or opt_t.device != x.device
            or int(opt_t.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                f"Fused RMSNorm NVFP4 requires 16-byte aligned contiguous {opt_name} "
                f"of shape {(m, k)} on {x.device}"
            )

    if fp4_out.dtype != torch.uint8:
        raise TypeError(
            f"Fused RMSNorm NVFP4 requires uint8 fp4_out, got {fp4_out.dtype}"
        )
    if (
        tuple(fp4_out.shape) != (m, k // 2)
        or not fp4_out.is_contiguous()
        or fp4_out.device != x.device
        or int(fp4_out.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires 16-byte aligned contiguous fp4_out "
            f"of shape {(m, k // 2)} on {x.device}"
        )

    if scale_out.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError(
            f"Fused RMSNorm NVFP4 requires uint8 or float8_e4m3fn scale_out, "
            f"got {scale_out.dtype}"
        )
    exp_scale_shape = fused_rmsnorm_nvfp4_scale_shape(m, k, scale_layout=scale_layout)
    exp_scale_numel = exp_scale_shape[0] * exp_scale_shape[1]
    scale_shape_ok = tuple(scale_out.shape) == exp_scale_shape or (
        scale_out.ndim == 1 and int(scale_out.shape[0]) == exp_scale_numel
    )
    if (
        not scale_shape_ok
        or not scale_out.is_contiguous()
        or scale_out.device != x.device
        or int(scale_out.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires 16-byte aligned contiguous scale_out "
            f"of shape {exp_scale_shape} (or flat {exp_scale_numel}) on {x.device}, "
            f"got {tuple(scale_out.shape)}"
        )

    has_weight_offset = off_f != 0.0
    if compiled is not None:
        if not isinstance(compiled, _FusedRmsNormNvfp4Bundle):
            raise TypeError(
                "Fused RMSNorm NVFP4 compiled must be a bundle returned by "
                "compile_fused_rmsnorm_nvfp4()"
            )
        if int(compiled.k) != k or str(compiled.scale_layout) != str(scale_layout):
            raise ValueError(
                f"Fused RMSNorm NVFP4 compiled bundle (k={compiled.k}, "
                f"scale_layout={compiled.scale_layout!r}) does not match "
                f"(k={k}, scale_layout={scale_layout!r})"
            )
        if compiled.weight_dtype != weight.dtype:
            raise TypeError(
                f"Fused RMSNorm NVFP4 compiled bundle weight_dtype={compiled.weight_dtype} "
                f"does not match invocation {weight.dtype}"
            )
        if (
            bool(compiled.fuse_residual) != fuse_residual
            or bool(compiled.emit_normed) != emit_normed
            or bool(compiled.dynamic_global_scale) != dynamic_gs
            or bool(compiled.per_row_global_scale) != per_row_gs
            or bool(compiled.has_weight_offset) != has_weight_offset
            or bool(compiled.fast_math) != bool(fast_math)
        ):
            raise ValueError(
                "Fused RMSNorm NVFP4 compiled bundle mode flags do not match invocation"
            )
        if x.device.type == "cuda" and int(compiled.device_ordinal) != int(
            x.device.index
        ):
            raise ValueError(
                f"Fused RMSNorm NVFP4 compiled bundle device_ordinal={compiled.device_ordinal} "
                f"does not match invocation device {x.device}"
            )
        if max_tokens is not None and int(max_tokens) != int(compiled.max_m):
            raise ValueError(
                f"Fused RMSNorm NVFP4 max_tokens={int(max_tokens)} does not match "
                f"compiled capacity {int(compiled.max_m)}"
            )
        plan_m = int(compiled.max_m)
    elif max_tokens is not None:
        if not _is_valid_int(max_tokens) or max_tokens < 1:
            raise ValueError(
                f"Fused RMSNorm NVFP4 max_tokens must be a positive int, got {max_tokens!r}"
            )
        plan_m = int(max_tokens)
    else:
        plan_m = m

    if m == 0:
        return fp4_out, scale_out

    if m > plan_m:
        raise ValueError(
            f"Fused RMSNorm NVFP4 runtime tokens {m} exceeds planned capacity {plan_m}"
        )

    # Destructive buffer aliasing checks.
    # Exact in-place residual_out == residual is explicitly supported; partial
    # overlap with residual or any overlap across distinct read/write buffers is rejected.
    outputs: list[tuple[str, torch.Tensor]] = [
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
    ]
    if eff_res_out is not None:
        outputs.append(("residual_out", eff_res_out))
    if normed_out is not None:
        outputs.append(("normed_out", normed_out))
    if global_scale_out is not None:
        outputs.append(("global_scale_out", global_scale_out))

    for i, (n1, t1) in enumerate(outputs):
        for n2, t2 in outputs[i + 1 :]:
            if _tensors_overlap_bytes(t1, t2):
                raise ValueError(
                    f"Fused RMSNorm NVFP4 outputs {n1} and {n2} must not overlap"
                )

    inputs: list[tuple[str, torch.Tensor]] = [("x", x), ("weight", weight)]
    if residual is not None:
        inputs.append(("residual", residual))
    if global_scale is not None:
        inputs.append(("global_scale", global_scale))

    for out_name, out_t in outputs:
        for inp_name, inp_t in inputs:
            if (
                out_name == "residual_out"
                and inp_name == "residual"
                and int(out_t.data_ptr()) == int(inp_t.data_ptr())
                and out_t.nbytes == inp_t.nbytes
            ):
                continue
            if _tensors_overlap_bytes(out_t, inp_t):
                raise ValueError(
                    f"Fused RMSNorm NVFP4 output {out_name} must not overlap input {inp_name}"
                )

    if x.device.type != "cuda":
        raise ValueError(
            f"Fused RMSNorm NVFP4 requires CUDA tensors, got x.device={x.device}"
        )

    device_ctx = torch.cuda.device(x.device)
    with device_ctx:
        if compiled is None:
            bundle = compile_fused_rmsnorm_nvfp4(
                max_m=plan_m,
                k=k,
                scale_layout=scale_layout,
                weight_dtype=weight.dtype,
                fuse_residual=fuse_residual,
                emit_normed=emit_normed,
                dynamic_global_scale=dynamic_gs,
                per_row_global_scale=per_row_gs,
                has_weight_offset=has_weight_offset,
                fast_math=fast_math,
                device_ordinal=x.device.index,
            )
        else:
            bundle = compiled

        (c_kernel,) = bundle
        stream = current_cuda_stream()
        gmem = cute.AddressSpace.gmem
        c_w = Float32 if weight.dtype == torch.float32 else BFloat16

        x_ptr = int(x.data_ptr())
        res_in_ptr = int(residual.data_ptr()) if residual is not None else x_ptr
        res_out_ptr = int(eff_res_out.data_ptr()) if eff_res_out is not None else x_ptr
        norm_out_ptr = int(normed_out.data_ptr()) if normed_out is not None else x_ptr
        gs_in_ptr = (
            int(global_scale.data_ptr())
            if global_scale is not None
            else int(global_scale_out.data_ptr())  # type: ignore[union-attr]
        )
        gs_out_ptr = (
            int(global_scale_out.data_ptr())
            if global_scale_out is not None
            else gs_in_ptr
        )
        rows_padded = exp_scale_shape[0]

        run_compiled(
            c_kernel,
            (
                make_ptr(BFloat16, x_ptr, gmem, assumed_align=16),
                make_ptr(BFloat16, res_in_ptr, gmem, assumed_align=16),
                make_ptr(BFloat16, res_out_ptr, gmem, assumed_align=16),
                make_ptr(c_w, int(weight.data_ptr()), gmem, assumed_align=16),
                make_ptr(Float32, gs_in_ptr, gmem, assumed_align=4),
                make_ptr(Float32, gs_out_ptr, gmem, assumed_align=4),
                make_ptr(BFloat16, norm_out_ptr, gmem, assumed_align=16),
                make_ptr(Uint8, int(fp4_out.data_ptr()), gmem, assumed_align=16),
                make_ptr(Uint8, int(scale_out.data_ptr()), gmem, assumed_align=16),
                Float32(eps_f),
                Float32(off_f),
                Int32(m),
                Int32(rows_padded),
                stream,
            ),
        )
    return fp4_out, scale_out


__all__ = [
    "FUSED_RMSNORM_NVFP4_MAX_GRID_CTAS",
    "FUSED_RMSNORM_NVFP4_MAX_K",
    "FUSED_RMSNORM_NVFP4_MIN_K",
    "FUSED_RMSNORM_NVFP4_SCALE_LAYOUTS",
    "FUSED_RMSNORM_NVFP4_THREADS",
    "FUSED_RMSNORM_NVFP4_WARPS",
    "FusedRmsNormNvfp4Kernel",
    "compile_fused_rmsnorm_nvfp4",
    "fused_rmsnorm_nvfp4_scale_shape",
    "fused_rmsnorm_nvfp4_supported",
    "launch_fused_rmsnorm_nvfp4",
]
