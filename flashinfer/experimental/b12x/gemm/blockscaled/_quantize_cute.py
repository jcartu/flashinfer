"""Vectorized SM120 CuTe-DSL blockscaled activation quantizer."""

from __future__ import annotations

from typing import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    cvt_f32x4_to_e4m3x4,
    fp8_e4m3_to_f32,
)
from b12x._lib.intrinsics.math import (
    cvt_f32_to_bf16_bits,
    div_rn_f32,
    fmax_f32,
    fmin_f32,
)
from b12x._lib.intrinsics.memory import (
    ld_global_b16,
    ld_global_f32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_THREADS = 128
_QUADS_PER_CTA = _THREADS // 4


@dsl_user_op
def _ptr_to_i64(ptr: cute.Pointer, *, loc=None, ip=None) -> Int64:
    return Int64(llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _f32_as_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; "
        "cvt.f32.bf16 $0, lo; cvt.f32.bf16 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _cvt_bf16x2_to_f32x2_scaled(packed: Uint32, scale: Float32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            Uint32(packed).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 lo, hi; .reg .f32 flo, fhi; "
        "mov.b32 {lo, hi}, $2; cvt.f32.bf16 flo, lo; "
        "cvt.f32.bf16 fhi, hi; mul.rn.f32 $0, flo, $3; "
        "mul.rn.f32 $1, fhi, $3; }",
        "=f,=f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _canonicalize_fp4_zero_signs(packed: Uint32) -> Uint32:
    """Clear sign bits on E2M1 nibbles whose magnitude rounded to zero."""
    magnitude = packed & Uint32(0x77777777)
    nonzero = magnitude | (magnitude >> Uint32(1)) | (magnitude >> Uint32(2))
    nonzero = nonzero & Uint32(0x11111111)
    return packed & (Uint32(0x77777777) | (nonzero << Uint32(3)))


@cute.jit
def _ue8m0_scale_and_inv(amax: Float32, fmt_max: Float32):
    """Exact power-of-two ceil(log2(amax / fmt_max)) UE8M0 byte and inverse."""
    sf_byte = Uint32(127)
    inv_scale = Float32(1.0)
    if amax > Float32(0.0):
        ratio = div_rn_f32(amax, fmt_max)
        bits = _f32_as_u32(ratio)
        if bits <= Uint32(0x00400000):
            sf_byte = Uint32(0)
        else:
            biased = (bits + Uint32(0x007FFFFF)) >> Uint32(23)
            sf_byte = Uint32(254) if biased > Uint32(254) else biased
        if sf_byte == Uint32(254):
            inv_scale = u32_as_f32(Uint32(0x00400000))
        else:
            inv_scale = u32_as_f32((Uint32(254) - sf_byte) << Uint32(23))
    return sf_byte, inv_scale


@cute.jit
def _load_8_bf16_packed(
    base_ptr: Int64,
    vec_loads: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(vec_loads):
        return ld_global_v4_u32(base_ptr)
    b0 = ld_global_b16(base_ptr)
    b1 = ld_global_b16(base_ptr + Int64(2))
    b2 = ld_global_b16(base_ptr + Int64(4))
    b3 = ld_global_b16(base_ptr + Int64(6))
    b4 = ld_global_b16(base_ptr + Int64(8))
    b5 = ld_global_b16(base_ptr + Int64(10))
    b6 = ld_global_b16(base_ptr + Int64(12))
    b7 = ld_global_b16(base_ptr + Int64(14))
    return (
        b0 | (b1 << Uint32(16)),
        b2 | (b3 << Uint32(16)),
        b4 | (b5 << Uint32(16)),
        b6 | (b7 << Uint32(16)),
    )


@cute.jit
def _max_abs_packed_4(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32) -> Float32:
    m0 = fmax_f32(
        u32_as_f32((w0 << Uint32(16)) & Uint32(0x7FFF0000)),
        u32_as_f32(w0 & Uint32(0x7FFF0000)),
    )
    m1 = fmax_f32(
        u32_as_f32((w1 << Uint32(16)) & Uint32(0x7FFF0000)),
        u32_as_f32(w1 & Uint32(0x7FFF0000)),
    )
    m2 = fmax_f32(
        u32_as_f32((w2 << Uint32(16)) & Uint32(0x7FFF0000)),
        u32_as_f32(w2 & Uint32(0x7FFF0000)),
    )
    m3 = fmax_f32(
        u32_as_f32((w3 << Uint32(16)) & Uint32(0x7FFF0000)),
        u32_as_f32(w3 & Uint32(0x7FFF0000)),
    )
    return fmax_f32(fmax_f32(m0, m1), fmax_f32(m2, m3))


@cute.jit
def _swiglu_bf16_scalar_bits(
    gate: Float32, up: Float32, swiglu_limit, round_silu
) -> Uint32:
    if cutlass.const_expr(swiglu_limit is not None):
        limit = Float32(swiglu_limit)
        gate = fmin_f32(gate, limit)
        up = fmin_f32(fmax_f32(up, -limit), limit)
    sig = div_rn_f32(Float32(1.0), Float32(1.0) + cute.math.exp(-gate, fastmath=False))
    activated = _mul_rn_f32(gate, sig)
    if cutlass.const_expr(round_silu):
        activated = u32_as_f32(cvt_f32_to_bf16_bits(activated) << Uint32(16))
    return cvt_f32_to_bf16_bits(_mul_rn_f32(activated, up))


@cute.jit
def _swiglu_bf16_pair_packed(
    gate_w: Uint32, up_w: Uint32, swiglu_limit, round_silu
) -> Uint32:
    g0, g1 = _cvt_bf16x2_to_f32x2(gate_w)
    u0, u1 = _cvt_bf16x2_to_f32x2(up_w)
    y0 = _swiglu_bf16_scalar_bits(g0, u0, swiglu_limit, round_silu)
    y1 = _swiglu_bf16_scalar_bits(g1, u1, swiglu_limit, round_silu)
    return y0 | (y1 << Uint32(16))


@cute.jit
def _scale_quad_byte_offset(row: Int64, tile_k: Int64, k_tiles: Int64) -> Int64:
    return (
        ((row >> Int64(7)) * k_tiles + tile_k) * Int64(512)
        + (row & Int64(31)) * Int64(16)
        + ((row >> Int64(5)) & Int64(3)) * Int64(4)
    )


class BlockscaledQuantizeLaunch:
    """Vectorized SM120 CuTe-DSL quantizer for blockscaled dense GEMM inputs."""

    def __init__(
        self,
        *,
        input_k: int,
        k: int,
        fp4: bool,
        reciprocal: bool,
        group: int,
        swiglu: bool,
        pad_scale_rows: bool,
        vec_loads: bool,
        release_dependents: bool,
        swiglu_limit: float | None = None,
        round_silu: bool = True,
    ) -> None:
        self.input_k = int(input_k)
        self.k = int(k)
        self.fp4 = bool(fp4)
        self.reciprocal = bool(reciprocal)
        self.group = int(group)
        self.swiglu = bool(swiglu)
        self.pad_scale_rows = bool(pad_scale_rows)
        self.vec_loads = bool(vec_loads)
        self.release_dependents = bool(release_dependents)
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.round_silu = bool(round_silu)
        self.groups = self.k // self.group
        self.k_tiles = (self.groups + 3) // 4
        self.is_nvfp4 = self.fp4 and self.group == 16
        self.has_k_pad = self.input_k < self.k
        self.pad_byte = 0 if self.is_nvfp4 else 127
        self.pad_word = 0x00000000 if self.is_nvfp4 else 0x7F7F7F7F

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        ag_ptr: cute.Pointer,
        wg_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        m64 = Int64(m)
        total_quads = m64 * Int64(self.k_tiles)
        quant_blocks = (total_quads + Int64(_QUADS_PER_CTA - 1)) // Int64(
            _QUADS_PER_CTA
        )
        pad_blocks = Int64(0)
        if cutlass.const_expr(self.pad_scale_rows):
            padded_m = ((m64 + Int64(127)) // Int64(128)) * Int64(128)
            pad_quads = (padded_m - m64) * Int64(self.k_tiles)
            pad_blocks = (pad_quads + Int64(_THREADS - 1)) // Int64(_THREADS)
        grid_x = quant_blocks + pad_blocks
        self.kernel(
            x_ptr,
            q_ptr,
            s_ptr,
            ag_ptr,
            wg_ptr,
            alpha_ptr,
            m,
            quant_blocks,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _load_chunk_packed(
        self,
        x_base: Int64,
        row: Int64,
        chunk_col: Int64,
    ):
        w0 = Uint32(0)
        w1 = Uint32(0)
        w2 = Uint32(0)
        w3 = Uint32(0)
        in_bounds = True
        if cutlass.const_expr(self.has_k_pad):
            in_bounds = chunk_col < Int64(self.input_k)
        if in_bounds:
            if cutlass.const_expr(self.swiglu):
                row_off = row * Int64(2 * self.input_k)
                gate_ptr = x_base + (row_off + chunk_col) * Int64(2)
                up_ptr = x_base + (row_off + Int64(self.input_k) + chunk_col) * Int64(2)
                g0, g1, g2, g3 = _load_8_bf16_packed(gate_ptr, self.vec_loads)
                u0, u1, u2, u3 = _load_8_bf16_packed(up_ptr, self.vec_loads)
                w0 = _swiglu_bf16_pair_packed(
                    g0, u0, self.swiglu_limit, self.round_silu
                )
                w1 = _swiglu_bf16_pair_packed(
                    g1, u1, self.swiglu_limit, self.round_silu
                )
                w2 = _swiglu_bf16_pair_packed(
                    g2, u2, self.swiglu_limit, self.round_silu
                )
                w3 = _swiglu_bf16_pair_packed(
                    g3, u3, self.swiglu_limit, self.round_silu
                )
            else:
                src_ptr = x_base + (row * Int64(self.input_k) + chunk_col) * Int64(2)
                w0, w1, w2, w3 = _load_8_bf16_packed(src_ptr, self.vec_loads)
        return w0, w1, w2, w3

    @cute.jit
    def _quantize_cta(
        self,
        x_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        s_base: Int64,
        ag_ptr: cute.Pointer,
        wg_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        bidx: Int64,
        tidx: Int32,
        m64: Int64,
        k_tiles: Int64,
    ) -> None:
        x_base = _ptr_to_i64(x_ptr)
        q_base = _ptr_to_i64(q_ptr)
        ag_base = _ptr_to_i64(ag_ptr)
        wg_base = _ptr_to_i64(wg_ptr)
        alpha_base = _ptr_to_i64(alpha_ptr)

        g_scale = Float32(1.0)
        inv_g_scale = Float32(1.0)
        if cutlass.const_expr(self.is_nvfp4):
            g_scale = ld_global_f32(ag_base)
            inv_g_scale = Float32(0.0)
            if g_scale != Float32(0.0):
                inv_g_scale = div_rn_f32(Float32(1.0), g_scale)

        if bidx == Int64(0) and tidx == Int32(0):
            if cutlass.const_expr(self.is_nvfp4):
                alpha_val = Float32(0.0)
                if g_scale != Float32(0.0):
                    w_scale = ld_global_f32(wg_base)
                    if cutlass.const_expr(self.reciprocal):
                        w_scale = div_rn_f32(Float32(1.0), w_scale)
                    alpha_val = div_rn_f32(w_scale, g_scale)
                st_global_f32(alpha_base, alpha_val)
            else:
                st_global_f32(alpha_base, Float32(1.0))

        total_quads = m64 * k_tiles
        qidx = bidx * Int64(_QUADS_PER_CTA) + Int64(tidx >> Int32(2))
        k4 = tidx & Int32(3)
        valid_quad = qidx < total_quads
        row = qidx // k_tiles
        tile_k = qidx % k_tiles
        group_idx = tile_k * Int64(4) + Int64(k4)
        valid_group = valid_quad and (group_idx < Int64(self.groups))

        sf_byte = Uint32(self.pad_byte)

        if valid_group:
            col0 = group_idx * Int64(self.group)
            if cutlass.const_expr(self.is_nvfp4):
                w0, w1, w2, w3 = self._load_chunk_packed(x_base, row, col0)
                w4, w5, w6, w7 = self._load_chunk_packed(x_base, row, col0 + Int64(8))
                amax = fmax_f32(
                    Float32(0.0),
                    fmax_f32(
                        _max_abs_packed_4(w0, w1, w2, w3),
                        _max_abs_packed_4(w4, w5, w6, w7),
                    ),
                )
                sf_byte = Uint32(0)
                inv_scale = Float32(0.0)
                if g_scale != Float32(0.0):
                    scaled_amax = _mul_rn_f32(
                        _mul_rn_f32(amax, Float32(1.0 / 6.0)), g_scale
                    )
                    sf_byte = cvt_f32_to_e4m3(
                        fmin_f32(scaled_amax, Float32(448.0))
                    ) & Uint32(0xFF)
                    scale_f32 = fp8_e4m3_to_f32(sf_byte)
                    eff_scale = _mul_rn_f32(scale_f32, inv_g_scale)
                    if eff_scale != Float32(0.0):
                        inv_scale = div_rn_f32(Float32(1.0), eff_scale)
                p64 = Uint64(0)
                if inv_scale != Float32(0.0):
                    q0, q1 = _cvt_bf16x2_to_f32x2_scaled(w0, inv_scale)
                    q2, q3 = _cvt_bf16x2_to_f32x2_scaled(w1, inv_scale)
                    q4, q5 = _cvt_bf16x2_to_f32x2_scaled(w2, inv_scale)
                    q6, q7 = _cvt_bf16x2_to_f32x2_scaled(w3, inv_scale)
                    lo = _canonicalize_fp4_zero_signs(
                        cvt_e2m1x8_f32(q0, q1, q2, q3, q4, q5, q6, q7)
                    )
                    q8, q9 = _cvt_bf16x2_to_f32x2_scaled(w4, inv_scale)
                    q10, q11 = _cvt_bf16x2_to_f32x2_scaled(w5, inv_scale)
                    q12, q13 = _cvt_bf16x2_to_f32x2_scaled(w6, inv_scale)
                    q14, q15 = _cvt_bf16x2_to_f32x2_scaled(w7, inv_scale)
                    hi = _canonicalize_fp4_zero_signs(
                        cvt_e2m1x8_f32(q8, q9, q10, q11, q12, q13, q14, q15)
                    )
                    p64 = (Uint64(hi) << Uint64(32)) | Uint64(lo)
                q_off = row * Int64(self.k // 2) + group_idx * Int64(8)
                st_global_u64(q_base + q_off, p64)
            elif cutlass.const_expr(self.fp4):
                w0, w1, w2, w3 = self._load_chunk_packed(x_base, row, col0)
                w4, w5, w6, w7 = self._load_chunk_packed(x_base, row, col0 + Int64(8))
                w8, w9, w10, w11 = self._load_chunk_packed(
                    x_base, row, col0 + Int64(16)
                )
                w12, w13, w14, w15 = self._load_chunk_packed(
                    x_base, row, col0 + Int64(24)
                )
                amax = fmax_f32(
                    Float32(0.0),
                    fmax_f32(
                        fmax_f32(
                            _max_abs_packed_4(w0, w1, w2, w3),
                            _max_abs_packed_4(w4, w5, w6, w7),
                        ),
                        fmax_f32(
                            _max_abs_packed_4(w8, w9, w10, w11),
                            _max_abs_packed_4(w12, w13, w14, w15),
                        ),
                    ),
                )
                sf_byte, inv_scale = _ue8m0_scale_and_inv(amax, Float32(6.0))
                a0, a1 = _cvt_bf16x2_to_f32x2_scaled(w0, inv_scale)
                a2, a3 = _cvt_bf16x2_to_f32x2_scaled(w1, inv_scale)
                a4, a5 = _cvt_bf16x2_to_f32x2_scaled(w2, inv_scale)
                a6, a7 = _cvt_bf16x2_to_f32x2_scaled(w3, inv_scale)
                p0 = _canonicalize_fp4_zero_signs(
                    cvt_e2m1x8_f32(a0, a1, a2, a3, a4, a5, a6, a7)
                )
                b0, b1 = _cvt_bf16x2_to_f32x2_scaled(w4, inv_scale)
                b2, b3 = _cvt_bf16x2_to_f32x2_scaled(w5, inv_scale)
                b4, b5 = _cvt_bf16x2_to_f32x2_scaled(w6, inv_scale)
                b6, b7 = _cvt_bf16x2_to_f32x2_scaled(w7, inv_scale)
                p1 = _canonicalize_fp4_zero_signs(
                    cvt_e2m1x8_f32(b0, b1, b2, b3, b4, b5, b6, b7)
                )
                c0, c1 = _cvt_bf16x2_to_f32x2_scaled(w8, inv_scale)
                c2, c3 = _cvt_bf16x2_to_f32x2_scaled(w9, inv_scale)
                c4, c5 = _cvt_bf16x2_to_f32x2_scaled(w10, inv_scale)
                c6, c7 = _cvt_bf16x2_to_f32x2_scaled(w11, inv_scale)
                p2 = _canonicalize_fp4_zero_signs(
                    cvt_e2m1x8_f32(c0, c1, c2, c3, c4, c5, c6, c7)
                )
                d0, d1 = _cvt_bf16x2_to_f32x2_scaled(w12, inv_scale)
                d2, d3 = _cvt_bf16x2_to_f32x2_scaled(w13, inv_scale)
                d4, d5 = _cvt_bf16x2_to_f32x2_scaled(w14, inv_scale)
                d6, d7 = _cvt_bf16x2_to_f32x2_scaled(w15, inv_scale)
                p3 = _canonicalize_fp4_zero_signs(
                    cvt_e2m1x8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
                )
                q_off = row * Int64(self.k // 2) + group_idx * Int64(16)
                st_global_v4_u32(q_base + q_off, p0, p1, p2, p3)
            else:
                w0, w1, w2, w3 = self._load_chunk_packed(x_base, row, col0)
                w4, w5, w6, w7 = self._load_chunk_packed(x_base, row, col0 + Int64(8))
                w8, w9, w10, w11 = self._load_chunk_packed(
                    x_base, row, col0 + Int64(16)
                )
                w12, w13, w14, w15 = self._load_chunk_packed(
                    x_base, row, col0 + Int64(24)
                )
                amax = fmax_f32(
                    Float32(0.0),
                    fmax_f32(
                        fmax_f32(
                            _max_abs_packed_4(w0, w1, w2, w3),
                            _max_abs_packed_4(w4, w5, w6, w7),
                        ),
                        fmax_f32(
                            _max_abs_packed_4(w8, w9, w10, w11),
                            _max_abs_packed_4(w12, w13, w14, w15),
                        ),
                    ),
                )
                sf_byte, inv_scale = _ue8m0_scale_and_inv(amax, Float32(448.0))
                a0, a1 = _cvt_bf16x2_to_f32x2_scaled(w0, inv_scale)
                a2, a3 = _cvt_bf16x2_to_f32x2_scaled(w1, inv_scale)
                p0 = cvt_f32x4_to_e4m3x4(a0, a1, a2, a3)
                a4, a5 = _cvt_bf16x2_to_f32x2_scaled(w2, inv_scale)
                a6, a7 = _cvt_bf16x2_to_f32x2_scaled(w3, inv_scale)
                p1 = cvt_f32x4_to_e4m3x4(a4, a5, a6, a7)
                b0, b1 = _cvt_bf16x2_to_f32x2_scaled(w4, inv_scale)
                b2, b3 = _cvt_bf16x2_to_f32x2_scaled(w5, inv_scale)
                p2 = cvt_f32x4_to_e4m3x4(b0, b1, b2, b3)
                b4, b5 = _cvt_bf16x2_to_f32x2_scaled(w6, inv_scale)
                b6, b7 = _cvt_bf16x2_to_f32x2_scaled(w7, inv_scale)
                p3 = cvt_f32x4_to_e4m3x4(b4, b5, b6, b7)
                q_off = row * Int64(self.k) + col0
                st_global_v4_u32(q_base + q_off, p0, p1, p2, p3)

                c0, c1 = _cvt_bf16x2_to_f32x2_scaled(w8, inv_scale)
                c2, c3 = _cvt_bf16x2_to_f32x2_scaled(w9, inv_scale)
                p4 = cvt_f32x4_to_e4m3x4(c0, c1, c2, c3)
                c4, c5 = _cvt_bf16x2_to_f32x2_scaled(w10, inv_scale)
                c6, c7 = _cvt_bf16x2_to_f32x2_scaled(w11, inv_scale)
                p5 = cvt_f32x4_to_e4m3x4(c4, c5, c6, c7)
                d0, d1 = _cvt_bf16x2_to_f32x2_scaled(w12, inv_scale)
                d2, d3 = _cvt_bf16x2_to_f32x2_scaled(w13, inv_scale)
                p6 = cvt_f32x4_to_e4m3x4(d0, d1, d2, d3)
                d4, d5 = _cvt_bf16x2_to_f32x2_scaled(w14, inv_scale)
                d6, d7 = _cvt_bf16x2_to_f32x2_scaled(w15, inv_scale)
                p7 = cvt_f32x4_to_e4m3x4(d4, d5, d6, d7)
                st_global_v4_u32(q_base + q_off + Int64(16), p4, p5, p6, p7)

        s1 = cute.arch.shuffle_sync_bfly(sf_byte, offset=1)
        s2 = cute.arch.shuffle_sync_bfly(sf_byte, offset=2)
        s3 = cute.arch.shuffle_sync_bfly(s1, offset=2)
        if valid_quad and k4 == Int32(0):
            packed_sf = (
                sf_byte | (s1 << Uint32(8)) | (s2 << Uint32(16)) | (s3 << Uint32(24))
            )
            sf_off = _scale_quad_byte_offset(row, tile_k, k_tiles)
            st_global_u32(s_base + sf_off, packed_sf)

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        q_ptr: cute.Pointer,
        s_ptr: cute.Pointer,
        ag_ptr: cute.Pointer,
        wg_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        m: Int32,
        quant_blocks: Int64,
    ) -> None:
        if cutlass.const_expr(self.release_dependents):
            cute.arch.griddepcontrol_launch_dependents()

        bidx = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        m64 = Int64(m)
        k_tiles = Int64(self.k_tiles)
        s_base = _ptr_to_i64(s_ptr)

        if cutlass.const_expr(self.pad_scale_rows):
            if bidx >= quant_blocks:
                padded_m = ((m64 + Int64(127)) // Int64(128)) * Int64(128)
                pad_quads = (padded_m - m64) * k_tiles
                pad_idx = (bidx - quant_blocks) * Int64(_THREADS) + Int64(tidx)
                if pad_idx < pad_quads:
                    pad_row = m64 + pad_idx // k_tiles
                    pad_tile_k = pad_idx % k_tiles
                    sf_off = _scale_quad_byte_offset(pad_row, pad_tile_k, k_tiles)
                    st_global_u32(s_base + sf_off, Uint32(self.pad_word))
            else:
                self._quantize_cta(
                    x_ptr,
                    q_ptr,
                    s_base,
                    ag_ptr,
                    wg_ptr,
                    alpha_ptr,
                    bidx,
                    tidx,
                    m64,
                    k_tiles,
                )
        else:
            self._quantize_cta(
                x_ptr,
                q_ptr,
                s_base,
                ag_ptr,
                wg_ptr,
                alpha_ptr,
                bidx,
                tidx,
                m64,
                k_tiles,
            )


@program_cache
def compile_blockscaled_quantize(
    input_k: int,
    k: int,
    fp4: bool,
    reciprocal: bool,
    group: int,
    swiglu: bool,
    pad_scale_rows: bool,
    vec_loads: bool,
    release_dependents: bool,
    device_ordinal: int,
    swiglu_limit: float | None = None,
    round_silu: bool = True,
) -> Callable:
    """Compile and cache the SM120 CuTe-DSL blockscaled activation quantizer."""
    input_k = int(input_k)
    k = int(k)
    fp4 = bool(fp4)
    reciprocal = bool(reciprocal)
    group = int(group)
    swiglu = bool(swiglu)
    pad_scale_rows = bool(pad_scale_rows)
    vec_loads = bool(vec_loads)
    release_dependents = bool(release_dependents)
    device_ordinal = int(device_ordinal)
    swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
    round_silu = bool(round_silu)

    if input_k <= 0 or input_k > k or (input_k % 8) != 0:
        raise ValueError(
            f"blockscaled quantize requires 0 < input_k <= k and input_k % 8 == 0, got {input_k}, {k}"
        )
    if group not in (16, 32) or (k % group) != 0:
        raise ValueError(
            f"blockscaled quantize requires group in (16, 32) dividing k, got {group}, {k}"
        )
    if not fp4 and group != 32:
        raise ValueError("MXFP8 blockscaled quantize requires group=32")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "blockscaled quantizer must be prewarmed before CUDA graph capture"
        )

    launch_obj = BlockscaledQuantizeLaunch(
        input_k=input_k,
        k=k,
        fp4=fp4,
        reciprocal=reciprocal,
        group=group,
        swiglu=swiglu,
        pad_scale_rows=pad_scale_rows,
        vec_loads=vec_loads,
        release_dependents=release_dependents,
        swiglu_limit=swiglu_limit,
        round_silu=round_silu,
    )
    cache_key = (
        input_k,
        k,
        fp4,
        reciprocal,
        group,
        swiglu,
        pad_scale_rows,
        vec_loads,
        release_dependents,
        swiglu_limit,
        round_silu,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch_obj,
        cache_key=cache_key,
    )
    src_align = 16 if vec_loads else 2
    with torch.cuda.device(device_ordinal):
        raw = b12x_compile(
            launch_obj,
            make_ptr(
                cutlass.BFloat16,
                src_align,
                cute.AddressSpace.gmem,
                assumed_align=src_align,
            ),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
            1,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.quantize_cute",
                2,
                cache_key,
                labels=(
                    "input_k",
                    "k",
                    "fp4",
                    "reciprocal",
                    "group",
                    "swiglu",
                    "pad_scale_rows",
                    "vec_loads",
                    "release_dependents",
                    "swiglu_limit",
                    "round_silu",
                ),
            ),
        )

    def run(
        source: torch.Tensor,
        packed_values: torch.Tensor,
        packed_scales: torch.Tensor,
        ag: torch.Tensor,
        wg: torch.Tensor,
        alpha: torch.Tensor,
        m: int,
    ) -> None:
        m = int(m)
        if m <= 0:
            return
        if source.data_ptr() % src_align != 0:
            raise ValueError(
                f"blockscaled quantizer source must be {src_align}-byte aligned"
            )
        if packed_values.data_ptr() % 16 != 0:
            raise ValueError(
                "blockscaled quantizer packed_values must be 16-byte aligned"
            )
        if packed_scales.data_ptr() % 16 != 0:
            raise ValueError(
                "blockscaled quantizer packed_scales must be 16-byte aligned"
            )
        if (
            ag.data_ptr() % 4 != 0
            or wg.data_ptr() % 4 != 0
            or alpha.data_ptr() % 4 != 0
        ):
            raise ValueError(
                "blockscaled quantizer scale pointers must be 4-byte aligned"
            )
        raw(
            make_ptr(
                cutlass.BFloat16,
                source.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=src_align,
            ),
            make_ptr(
                cutlass.Uint8,
                packed_values.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Uint8,
                packed_scales.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float32,
                ag.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Float32,
                wg.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                cutlass.Float32,
                alpha.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            int(m),
            current_cuda_stream(),
        )

    attach_programs(run, raw)
    return run
