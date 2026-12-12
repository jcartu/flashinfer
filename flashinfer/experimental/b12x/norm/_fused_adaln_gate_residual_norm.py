"""Single-launch gated residual join and optional next-sublayer AdaLN norm."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
    planning,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import block_reduce, warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

_THREADS = 256
_MAX_WIDTH = 16384
_WARPS = _THREADS // 32
_PDL_ENV_VAR = "B12X_FUSED_ADALN_GATE_RESIDUAL_NORM_PDL"
_LOCK = RLock()
_PROGRAM_CACHE: dict[tuple[object, ...], _Carrier] = {}
_WARM_CACHE: dict[tuple[object, ...], _Carrier] = {}
register_program_cache(_PROGRAM_CACHE, mirrors=(_WARM_CACHE,), lock=_LOCK)
_DEVICE_RE = re.compile(r"cuda(?::(0|[1-9][0-9]{0,2}))?\Z")
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_CUTE_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
}
_DTYPE_ELEM_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
}


@dsl_user_op
def _f32_as_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    """Bitcast Float32 to raw Uint32 bits via PTX mov.b32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _sum_block(value: Float32, reduction: cute.Tensor) -> Float32:
    return block_reduce(warp_reduce(value, _add), _add, reduction, Float32(0.0))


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


@cute.jit
def _welford_combine(
    ca: Float32,
    ma: Float32,
    m2a: Float32,
    cb: Float32,
    mb: Float32,
    m2b: Float32,
    fast_math: cutlass.Constexpr[bool],
):
    """Exact Chan parallel Welford merge with empty-lane guard."""
    total = ca + cb
    both = (ca > Float32(0.0)) & (cb > Float32(0.0))
    only_b = (ca <= Float32(0.0)) & (cb > Float32(0.0))
    safe_total = Float32(cutlass.select_(both, total, Float32(1.0)))
    delta = mb - ma
    if cutlass.const_expr(fast_math):
        ratio = cb / safe_total
    else:
        ratio = div_rn_f32(cb, safe_total)
    comb_mean = ma + delta * ratio
    comb_m2 = m2a + m2b + delta * delta * (ca * ratio)
    out_m = Float32(cutlass.select_(both, comb_mean, cutlass.select_(only_b, mb, ma)))
    out_m2 = Float32(cutlass.select_(both, comb_m2, cutlass.select_(only_b, m2b, m2a)))
    return total, out_m, out_m2


class _Kernel:
    def __init__(
        self,
        width: int,
        dtype_name: str,
        norm_mode: str,
        use_pdl: bool,
        fast_math: bool,
        has_bias: bool,
        bias_1d: bool,
        has_weight: bool,
        has_norm_bias: bool,
        modulate: bool,
        vec_width: int,
    ) -> None:
        self.width = width
        self.dtype_name = dtype_name
        self.elem_bytes = _DTYPE_ELEM_BYTES[dtype_name]
        self.norm_mode = norm_mode
        self.use_pdl = use_pdl
        self.fast_math = fast_math
        self.has_bias = has_bias
        self.bias_1d = bias_1d
        self.has_weight = has_weight
        self.has_norm_bias = has_norm_bias
        self.modulate = modulate
        self.vec_width = vec_width
        self.num_vecs = width // vec_width
        self.vec_items = (self.num_vecs + _THREADS - 1) // _THREADS
        self.items = (width + _THREADS - 1) // _THREADS

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        sublayer: cute.Pointer,
        gate: cute.Pointer,
        bias: cute.Pointer,
        residual_out: cute.Pointer,
        weight: cute.Pointer,
        norm_bias: cute.Pointer,
        next_scale: cute.Pointer,
        next_shift: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        gate_rows: Int32,
        scale_rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _flat(residual),
            _flat(sublayer),
            _flat(gate),
            _flat(bias),
            _flat(residual_out),
            _flat(weight),
            _flat(norm_bias),
            _flat(next_scale),
            _flat(next_shift),
            _flat(out),
            rows,
            gate_rows,
            scale_rows,
            eps,
        ).launch(
            grid=(rows, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _unpack_vec8(self, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32):
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            return _unpack_bf16x8(w0, w1, w2, w3)
        return _unpack_fp16x8(w0, w1, w2, w3)

    @cute.jit
    def _pack_pair_u32(self, v_lo: Float32, v_hi: Float32) -> Uint32:
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            return pack_f32x2_to_bf16x2(v_lo, v_hi)
        return pack_f32x2_to_f16x2(v_lo, v_hi)

    @cute.jit
    def _blend_pair_u32(
        self,
        raw_res_pair: Uint32,
        z_lo: Boolean,
        z_hi: Boolean,
        v_lo: Float32,
        v_hi: Float32,
    ) -> Uint32:
        packed = self._pack_pair_u32(v_lo, v_hi)
        lo = Uint32(
            cutlass.select_(
                z_lo,
                raw_res_pair & Uint32(0x0000FFFF),
                packed & Uint32(0x0000FFFF),
            )
        )
        hi = Uint32(
            cutlass.select_(
                z_hi,
                raw_res_pair & Uint32(0xFFFF0000),
                packed & Uint32(0xFFFF0000),
            )
        )
        return lo | hi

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
    ) -> None:
        st_global_v4_u32(
            addr,
            self._pack_pair_u32(v0, v1),
            self._pack_pair_u32(v2, v3),
            self._pack_pair_u32(v4, v5),
            self._pack_pair_u32(v6, v7),
        )

    @cute.jit
    def _store_scalar(self, tensor: cute.Tensor, off: Int64, val: Float32) -> None:
        if cutlass.const_expr(self.dtype_name == "bfloat16"):
            tensor[off] = BFloat16(val)
        elif cutlass.const_expr(self.dtype_name == "float16"):
            tensor[off] = Float16(val)
        else:
            tensor[off] = Float32(val)

    @cute.jit
    def _norm_elem(
        self,
        value: Float32,
        anchor: Float32,
        row_mean: Float32,
        inverse: Float32,
    ) -> Float32:
        if cutlass.const_expr(self.norm_mode == "rms"):
            return value * inverse
        return ((value - anchor) - row_mean) * inverse

    @cute.jit
    def _anchor(
        self,
        residual: cute.Tensor,
        sublayer: cute.Tensor,
        gate: cute.Tensor,
        bias: cute.Tensor,
        base: Int64,
        gate_base: Int64,
    ) -> Float32:
        residual_value = Float32(residual[base])
        gate_value = Float32(gate[gate_base])
        value = residual_value
        if gate_value != Float32(0.0):
            sublayer_value = Float32(sublayer[base])
            if cutlass.const_expr(self.has_bias):
                bias_off = Int64(0) if cutlass.const_expr(self.bias_1d) else base
                sublayer_value += Float32(bias[bias_off])
            value = residual_value + gate_value * sublayer_value
        return value

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        sublayer: cute.Tensor,
        gate: cute.Tensor,
        bias: cute.Tensor,
        residual_out: cute.Tensor,
        weight: cute.Tensor,
        norm_bias: cute.Tensor,
        next_scale: cute.Tensor,
        next_shift: cute.Tensor,
        out: cute.Tensor,
        rows: Int32,
        gate_rows: Int32,
        scale_rows: Int32,
        eps: Float32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        row_i = Int32(row)
        thread_i = Int32(thread)
        lane = thread_i & Int32(31)
        warp = thread_i >> Int32(5)
        base = Int64(row_i) * Int64(self.width)
        gate_row = row_i // (rows // gate_rows)
        gate_base = Int64(gate_row) * Int64(self.width)
        scale_row = row_i
        if cutlass.const_expr(self.modulate):
            scale_row = row_i // (rows // scale_rows)
        scale_base = Int64(scale_row) * Int64(self.width)

        allocator = cutlass.memory.SmemAllocator()
        if cutlass.const_expr(self.norm_mode == "rms"):
            reduction = allocator.allocate_tensor(
                Float32, cute.make_layout((1, _WARPS)), byte_alignment=16
            )
        if cutlass.const_expr(self.norm_mode == "layer"):
            s_anchor = allocator.allocate_tensor(
                Float32, cute.make_layout((1,)), byte_alignment=16
            )
            counts = allocator.allocate_tensor(
                Float32, cute.make_layout((_WARPS,)), byte_alignment=16
            )
            means = allocator.allocate_tensor(
                Float32, cute.make_layout((_WARPS,)), byte_alignment=16
            )
            m2s = allocator.allocate_tensor(
                Float32, cute.make_layout((_WARPS,)), byte_alignment=16
            )

        # In layer mode, thread 0 computes the row anchor before any thread writes
        # residual_out so in-place residual_out == residual is race-free.
        anchor = Float32(0.0)
        if cutlass.const_expr(self.norm_mode == "layer"):
            if thread_i == Int32(0):
                s_anchor[0] = self._anchor(
                    residual, sublayer, gate, bias, base, gate_base
                )
            cute.arch.sync_threads()
            anchor = Float32(s_anchor[0])

        count = Float32(0.0)
        mean = Float32(0.0)
        m2 = Float32(0.0)
        square_sum = Float32(0.0)

        elem_bytes_i64 = Int64(self.elem_bytes)
        res_base_addr = get_ptr_as_int64(residual, Int64(0)) + base * elem_bytes_i64
        sub_base_addr = get_ptr_as_int64(sublayer, Int64(0)) + base * elem_bytes_i64
        gate_base_addr = get_ptr_as_int64(gate, Int64(0)) + gate_base * elem_bytes_i64
        res_out_base_addr = (
            get_ptr_as_int64(residual_out, Int64(0)) + base * elem_bytes_i64
        )
        bias_base_addr = get_ptr_as_int64(bias, Int64(0))
        if cutlass.const_expr(self.has_bias and not self.bias_1d):
            bias_base_addr = bias_base_addr + base * elem_bytes_i64

        if cutlass.const_expr(self.vec_width == 8):
            if cutlass.const_expr(self.norm_mode != "none"):
                values = cute.make_rmem_tensor((self.vec_items * 8,), Float32)
            for item in cutlass.range_constexpr(self.vec_items):
                vec_idx = thread_i + Int32(item * _THREADS)
                if vec_idx < Int32(self.num_vecs):
                    voff = Int64(vec_idx) * Int64(16)
                    rw0, rw1, rw2, rw3 = ld_global_v4_u32(res_base_addr + voff)
                    r0, r1, r2, r3, r4, r5, r6, r7 = self._unpack_vec8(
                        rw0, rw1, rw2, rw3
                    )
                    gw0, gw1, gw2, gw3 = ld_global_v4_u32(gate_base_addr + voff)
                    g0, g1, g2, g3, g4, g5, g6, g7 = self._unpack_vec8(
                        gw0, gw1, gw2, gw3
                    )
                    sw0, sw1, sw2, sw3 = ld_global_v4_u32(sub_base_addr + voff)
                    s0, s1, s2, s3, s4, s5, s6, s7 = self._unpack_vec8(
                        sw0, sw1, sw2, sw3
                    )
                    if cutlass.const_expr(self.has_bias):
                        bw0, bw1, bw2, bw3 = ld_global_v4_u32(bias_base_addr + voff)
                        b0, b1, b2, b3, b4, b5, b6, b7 = self._unpack_vec8(
                            bw0, bw1, bw2, bw3
                        )
                        s0 = s0 + b0
                        s1 = s1 + b1
                        s2 = s2 + b2
                        s3 = s3 + b3
                        s4 = s4 + b4
                        s5 = s5 + b5
                        s6 = s6 + b6
                        s7 = s7 + b7
                    z0 = g0 == Float32(0.0)
                    z1 = g1 == Float32(0.0)
                    z2 = g2 == Float32(0.0)
                    z3 = g3 == Float32(0.0)
                    z4 = g4 == Float32(0.0)
                    z5 = g5 == Float32(0.0)
                    z6 = g6 == Float32(0.0)
                    z7 = g7 == Float32(0.0)
                    v0 = Float32(cutlass.select_(z0, r0, r0 + g0 * s0))
                    v1 = Float32(cutlass.select_(z1, r1, r1 + g1 * s1))
                    v2 = Float32(cutlass.select_(z2, r2, r2 + g2 * s2))
                    v3 = Float32(cutlass.select_(z3, r3, r3 + g3 * s3))
                    v4 = Float32(cutlass.select_(z4, r4, r4 + g4 * s4))
                    v5 = Float32(cutlass.select_(z5, r5, r5 + g5 * s5))
                    v6 = Float32(cutlass.select_(z6, r6, r6 + g6 * s6))
                    v7 = Float32(cutlass.select_(z7, r7, r7 + g7 * s7))
                    st_global_v4_u32(
                        res_out_base_addr + voff,
                        self._blend_pair_u32(rw0, z0, z1, v0, v1),
                        self._blend_pair_u32(rw1, z2, z3, v2, v3),
                        self._blend_pair_u32(rw2, z4, z5, v4, v5),
                        self._blend_pair_u32(rw3, z6, z7, v6, v7),
                    )
                    if cutlass.const_expr(self.norm_mode != "none"):
                        base_r = item * 8
                        values[base_r + 0] = v0
                        values[base_r + 1] = v1
                        values[base_r + 2] = v2
                        values[base_r + 3] = v3
                        values[base_r + 4] = v4
                        values[base_r + 5] = v5
                        values[base_r + 6] = v6
                        values[base_r + 7] = v7
                    if cutlass.const_expr(self.norm_mode == "rms"):
                        square_sum += ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) + (
                            (v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7)
                        )
                    if cutlass.const_expr(self.norm_mode == "layer"):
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
                        count, mean, m2 = _welford_combine(
                            count,
                            mean,
                            m2,
                            Float32(8.0),
                            v_mean,
                            v_m2,
                            self.fast_math,
                        )
        elif cutlass.const_expr(self.vec_width == 4):
            if cutlass.const_expr(self.norm_mode != "none"):
                values = cute.make_rmem_tensor((self.vec_items * 4,), Float32)
            for item in cutlass.range_constexpr(self.vec_items):
                vec_idx = thread_i + Int32(item * _THREADS)
                if vec_idx < Int32(self.num_vecs):
                    voff = Int64(vec_idx) * Int64(16)
                    rw0, rw1, rw2, rw3 = ld_global_v4_u32(res_base_addr + voff)
                    r0 = u32_as_f32(rw0)
                    r1 = u32_as_f32(rw1)
                    r2 = u32_as_f32(rw2)
                    r3 = u32_as_f32(rw3)
                    g0, g1, g2, g3 = ld_global_v4_f32(gate_base_addr + voff)
                    s0, s1, s2, s3 = ld_global_v4_f32(sub_base_addr + voff)
                    if cutlass.const_expr(self.has_bias):
                        b0, b1, b2, b3 = ld_global_v4_f32(bias_base_addr + voff)
                        s0 = s0 + b0
                        s1 = s1 + b1
                        s2 = s2 + b2
                        s3 = s3 + b3
                    z0 = g0 == Float32(0.0)
                    z1 = g1 == Float32(0.0)
                    z2 = g2 == Float32(0.0)
                    z3 = g3 == Float32(0.0)
                    v0 = Float32(cutlass.select_(z0, r0, r0 + g0 * s0))
                    v1 = Float32(cutlass.select_(z1, r1, r1 + g1 * s1))
                    v2 = Float32(cutlass.select_(z2, r2, r2 + g2 * s2))
                    v3 = Float32(cutlass.select_(z3, r3, r3 + g3 * s3))
                    st_global_v4_u32(
                        res_out_base_addr + voff,
                        Uint32(cutlass.select_(z0, rw0, _f32_as_u32(v0))),
                        Uint32(cutlass.select_(z1, rw1, _f32_as_u32(v1))),
                        Uint32(cutlass.select_(z2, rw2, _f32_as_u32(v2))),
                        Uint32(cutlass.select_(z3, rw3, _f32_as_u32(v3))),
                    )
                    if cutlass.const_expr(self.norm_mode != "none"):
                        base_r = item * 4
                        values[base_r + 0] = v0
                        values[base_r + 1] = v1
                        values[base_r + 2] = v2
                        values[base_r + 3] = v3
                    if cutlass.const_expr(self.norm_mode == "rms"):
                        square_sum += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)
                    if cutlass.const_expr(self.norm_mode == "layer"):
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
                        count, mean, m2 = _welford_combine(
                            count,
                            mean,
                            m2,
                            Float32(4.0),
                            v_mean,
                            v_m2,
                            self.fast_math,
                        )
        else:
            if cutlass.const_expr(self.norm_mode != "none"):
                values = cute.make_rmem_tensor((self.items,), Float32)
            for item in cutlass.range_constexpr(self.items):
                column = thread_i + Int32(item * _THREADS)
                if column < Int32(self.width):
                    offset = base + Int64(column)
                    residual_value = residual[offset]
                    gate_value = Float32(gate[gate_base + Int64(column)])
                    value = Float32(residual_value)
                    if gate_value == Float32(0.0):
                        residual_out[offset] = residual_value
                    else:
                        sublayer_value = Float32(sublayer[offset])
                        if cutlass.const_expr(self.has_bias):
                            bias_off = (
                                Int64(column)
                                if cutlass.const_expr(self.bias_1d)
                                else offset
                            )
                            sublayer_value += Float32(bias[bias_off])
                        value = Float32(residual_value) + gate_value * sublayer_value
                        self._store_scalar(residual_out, offset, value)
                    if cutlass.const_expr(self.norm_mode != "none"):
                        values[item] = value
                    if cutlass.const_expr(self.norm_mode == "rms"):
                        square_sum += value * value
                    if cutlass.const_expr(self.norm_mode == "layer"):
                        shifted = value - anchor
                        new_count = count + Float32(1.0)
                        delta = shifted - mean
                        if cutlass.const_expr(self.fast_math):
                            mean += delta / new_count
                        else:
                            mean += div_rn_f32(delta, new_count)
                        m2 += delta * (shifted - mean)
                        count = new_count

        inverse = Float32(0.0)
        row_mean = Float32(0.0)
        if cutlass.const_expr(self.norm_mode == "rms"):
            total = _sum_block(square_sum, reduction)
            mean_square = div_rn_f32(total, Float32(self.width))
            if cutlass.const_expr(self.fast_math):
                inverse = cute.math.rsqrt(mean_square + eps, fastmath=True)
            else:
                inverse = div_rn_f32(
                    Float32(1.0), cute.math.sqrt(mean_square + eps, fastmath=False)
                )
        if cutlass.const_expr(self.norm_mode == "layer"):
            for stage in cutlass.range_constexpr(5):
                offset_s = 16 >> stage
                other_count = Float32(
                    cute.arch.shuffle_sync_bfly(count, offset=offset_s)
                )
                other_mean = Float32(cute.arch.shuffle_sync_bfly(mean, offset=offset_s))
                other_m2 = Float32(cute.arch.shuffle_sync_bfly(m2, offset=offset_s))
                count, mean, m2 = _welford_combine(
                    count, mean, m2, other_count, other_mean, other_m2, self.fast_math
                )
            if lane == Int32(0):
                counts[warp] = count
                means[warp] = mean
                m2s[warp] = m2
            cute.arch.sync_threads()
            count = Float32(counts[0])
            mean = Float32(means[0])
            m2 = Float32(m2s[0])
            for other_warp in cutlass.range_constexpr(1, _WARPS):
                other_count = Float32(counts[other_warp])
                other_mean = Float32(means[other_warp])
                other_m2 = Float32(m2s[other_warp])
                count, mean, m2 = _welford_combine(
                    count, mean, m2, other_count, other_mean, other_m2, self.fast_math
                )
            row_mean = mean
            variance = fmax_f32(div_rn_f32(m2, Float32(self.width)), Float32(0.0))
            if cutlass.const_expr(self.fast_math):
                inverse = cute.math.rsqrt(variance + eps, fastmath=True)
            else:
                inverse = div_rn_f32(
                    Float32(1.0), cute.math.sqrt(variance + eps, fastmath=False)
                )

        if cutlass.const_expr(self.norm_mode != "none"):
            out_base_addr = get_ptr_as_int64(out, Int64(0)) + base * elem_bytes_i64
            weight_base_addr = get_ptr_as_int64(weight, Int64(0))
            nbias_base_addr = get_ptr_as_int64(norm_bias, Int64(0))
            scale_base_addr = (
                get_ptr_as_int64(next_scale, Int64(0)) + scale_base * elem_bytes_i64
            )
            shift_base_addr = (
                get_ptr_as_int64(next_shift, Int64(0)) + scale_base * elem_bytes_i64
            )

            if cutlass.const_expr(self.vec_width == 8):
                for item in cutlass.range_constexpr(self.vec_items):
                    vec_idx = thread_i + Int32(item * _THREADS)
                    if vec_idx < Int32(self.num_vecs):
                        voff = Int64(vec_idx) * Int64(16)
                        base_r = item * 8
                        y0 = self._norm_elem(
                            Float32(values[base_r + 0]), anchor, row_mean, inverse
                        )
                        y1 = self._norm_elem(
                            Float32(values[base_r + 1]), anchor, row_mean, inverse
                        )
                        y2 = self._norm_elem(
                            Float32(values[base_r + 2]), anchor, row_mean, inverse
                        )
                        y3 = self._norm_elem(
                            Float32(values[base_r + 3]), anchor, row_mean, inverse
                        )
                        y4 = self._norm_elem(
                            Float32(values[base_r + 4]), anchor, row_mean, inverse
                        )
                        y5 = self._norm_elem(
                            Float32(values[base_r + 5]), anchor, row_mean, inverse
                        )
                        y6 = self._norm_elem(
                            Float32(values[base_r + 6]), anchor, row_mean, inverse
                        )
                        y7 = self._norm_elem(
                            Float32(values[base_r + 7]), anchor, row_mean, inverse
                        )
                        if cutlass.const_expr(self.has_weight):
                            ww0, ww1, ww2, ww3 = ld_global_v4_u32(
                                weight_base_addr + voff
                            )
                            w0, w1, w2, w3, w4, w5, w6, w7 = self._unpack_vec8(
                                ww0, ww1, ww2, ww3
                            )
                            y0 = y0 * w0
                            y1 = y1 * w1
                            y2 = y2 * w2
                            y3 = y3 * w3
                            y4 = y4 * w4
                            y5 = y5 * w5
                            y6 = y6 * w6
                            y7 = y7 * w7
                        if cutlass.const_expr(self.has_norm_bias):
                            nb0, nb1, nb2, nb3 = ld_global_v4_u32(
                                nbias_base_addr + voff
                            )
                            b0, b1, b2, b3, b4, b5, b6, b7 = self._unpack_vec8(
                                nb0, nb1, nb2, nb3
                            )
                            y0 = y0 + b0
                            y1 = y1 + b1
                            y2 = y2 + b2
                            y3 = y3 + b3
                            y4 = y4 + b4
                            y5 = y5 + b5
                            y6 = y6 + b6
                            y7 = y7 + b7
                        if cutlass.const_expr(self.modulate):
                            sc0, sc1, sc2, sc3 = ld_global_v4_u32(
                                scale_base_addr + voff
                            )
                            m0, m1, m2_, m3, m4, m5, m6, m7 = self._unpack_vec8(
                                sc0, sc1, sc2, sc3
                            )
                            sh0, sh1, sh2, sh3 = ld_global_v4_u32(
                                shift_base_addr + voff
                            )
                            t0, t1, t2, t3, t4, t5, t6, t7 = self._unpack_vec8(
                                sh0, sh1, sh2, sh3
                            )
                            y0 = y0 * (Float32(1.0) + m0) + t0
                            y1 = y1 * (Float32(1.0) + m1) + t1
                            y2 = y2 * (Float32(1.0) + m2_) + t2
                            y3 = y3 * (Float32(1.0) + m3) + t3
                            y4 = y4 * (Float32(1.0) + m4) + t4
                            y5 = y5 * (Float32(1.0) + m5) + t5
                            y6 = y6 * (Float32(1.0) + m6) + t6
                            y7 = y7 * (Float32(1.0) + m7) + t7
                        self._store_vec8_f32(
                            out_base_addr + voff, y0, y1, y2, y3, y4, y5, y6, y7
                        )
            elif cutlass.const_expr(self.vec_width == 4):
                for item in cutlass.range_constexpr(self.vec_items):
                    vec_idx = thread_i + Int32(item * _THREADS)
                    if vec_idx < Int32(self.num_vecs):
                        voff = Int64(vec_idx) * Int64(16)
                        base_r = item * 4
                        y0 = self._norm_elem(
                            Float32(values[base_r + 0]), anchor, row_mean, inverse
                        )
                        y1 = self._norm_elem(
                            Float32(values[base_r + 1]), anchor, row_mean, inverse
                        )
                        y2 = self._norm_elem(
                            Float32(values[base_r + 2]), anchor, row_mean, inverse
                        )
                        y3 = self._norm_elem(
                            Float32(values[base_r + 3]), anchor, row_mean, inverse
                        )
                        if cutlass.const_expr(self.has_weight):
                            w0, w1, w2, w3 = ld_global_v4_f32(weight_base_addr + voff)
                            y0 = y0 * w0
                            y1 = y1 * w1
                            y2 = y2 * w2
                            y3 = y3 * w3
                        if cutlass.const_expr(self.has_norm_bias):
                            b0, b1, b2, b3 = ld_global_v4_f32(nbias_base_addr + voff)
                            y0 = y0 + b0
                            y1 = y1 + b1
                            y2 = y2 + b2
                            y3 = y3 + b3
                        if cutlass.const_expr(self.modulate):
                            m0, m1, m2_, m3 = ld_global_v4_f32(scale_base_addr + voff)
                            t0, t1, t2, t3 = ld_global_v4_f32(shift_base_addr + voff)
                            y0 = y0 * (Float32(1.0) + m0) + t0
                            y1 = y1 * (Float32(1.0) + m1) + t1
                            y2 = y2 * (Float32(1.0) + m2_) + t2
                            y3 = y3 * (Float32(1.0) + m3) + t3
                        st_global_v4_f32(out_base_addr + voff, y0, y1, y2, y3)
            else:
                for item in cutlass.range_constexpr(self.items):
                    column = thread_i + Int32(item * _THREADS)
                    if column < Int32(self.width):
                        value = self._norm_elem(
                            Float32(values[item]), anchor, row_mean, inverse
                        )
                        if cutlass.const_expr(self.has_weight):
                            value *= Float32(weight[Int64(column)])
                        if cutlass.const_expr(self.has_norm_bias):
                            value += Float32(norm_bias[Int64(column)])
                        if cutlass.const_expr(self.modulate):
                            scale = Float32(next_scale[scale_base + Int64(column)])
                            shift = Float32(next_shift[scale_base + Int64(column)])
                            value = value * (Float32(1.0) + scale) + shift
                        self._store_scalar(out, base + Int64(column), value)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True)
class _Carrier:
    raw: object


def _validate_device(device) -> torch.device | None:
    if device is None:
        return None
    if type(device) is int:
        if not 0 <= device < 128:
            raise ValueError("CUDA device ordinal must be in [0, 128)")
        return torch.device("cuda", device)
    if isinstance(device, str):
        match = _DEVICE_RE.fullmatch(device)
        if match is None:
            raise ValueError("device must be cuda or cuda:N with a canonical ordinal")
        if match.group(1) is not None and int(match.group(1)) >= 128:
            raise ValueError("CUDA device ordinal must be in [0, 128)")
        device = torch.device(device)
    if not isinstance(device, torch.device) or device.type != "cuda":
        raise ValueError("device must be a CUDA device")
    if device.index is not None and not 0 <= device.index < 128:
        raise ValueError("CUDA device ordinal must be in [0, 128)")
    return device


def is_supported(device=None) -> bool:
    """Return support through the standard gate, rejecting malformed devices."""
    try:
        validated = _validate_device(device)
        return default_is_supported(validated)
    except (TypeError, ValueError, RuntimeError):
        return False


def _same_exact_buffer(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.data_ptr() == right.data_ptr()
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.stride() == right.stride()
    )


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.nbytes == 0 or right.nbytes == 0:
        return False
    a, b = left.data_ptr(), right.data_ptr()
    return a < b + right.nbytes and b < a + left.nbytes


def _reject_aliases(
    inputs: tuple[tuple[str, torch.Tensor], ...],
    outputs: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    """Reject output-vs-output and illegal output-vs-input storage overlaps.

    Read-only input-to-input aliasing is allowed. Exact-buffer in-place
    ``residual_out == residual`` (same dtype, shape, stride, and data_ptr) is
    also permitted; all other output overlaps are rejected.
    """
    for index, (left_name, left) in enumerate(outputs):
        for right_name, right in outputs[index + 1 :]:
            if _tensors_overlap(left, right):
                raise ValueError(f"{left_name} and {right_name} must not overlap")
    for out_name, out_tensor in outputs:
        for in_name, in_tensor in inputs:
            if not _tensors_overlap(out_tensor, in_tensor):
                continue
            if (
                out_name == "residual_out"
                and in_name == "residual"
                and _same_exact_buffer(out_tensor, in_tensor)
            ):
                continue
            raise ValueError(f"{in_name} and {out_name} must not overlap")


def _compile_spec(key: tuple[object, ...]) -> KernelCompileSpec:
    return KernelCompileSpec.from_key("norm.fused_adaln_gate_residual", 1, key[1:])


class FusedAdaLnGateResidualNormKernel:
    """Fuse a gated residual join with optional RMSNorm or LayerNorm and AdaLN."""

    def __init__(
        self,
        width: int,
        dtype: torch.dtype,
        *,
        norm_mode: str = "rms",
        eps: float = 1.0e-6,
        use_pdl: bool | None = None,
        fast_math: bool = False,
        device=None,
    ) -> None:
        if type(width) is not int or not 0 < width <= _MAX_WIDTH:
            raise ValueError(
                f"width must be an int in [1, {_MAX_WIDTH}], excluding bool"
            )
        if dtype not in _DTYPES:
            raise TypeError("dtype must be BF16, FP16, or FP32")
        if norm_mode not in ("none", "rms", "layer"):
            raise ValueError("norm_mode must be none, rms, or layer")
        if use_pdl is not None and type(use_pdl) is not bool:
            raise TypeError("use_pdl must be bool or None")
        if type(fast_math) is not bool:
            raise TypeError("fast_math must be bool")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError("eps must be a real scalar")
        if (
            not math.isfinite(eps)
            or not 2.0**-126 <= eps <= torch.finfo(torch.float32).max
        ):
            raise ValueError("eps must be a positive normal FP32 value")
        self.width = width
        self.dtype = dtype
        self.norm_mode = norm_mode
        self.eps = float(eps)
        self.use_pdl = use_pdl
        self.fast_math = fast_math
        self.device = _validate_device(device)

    def _resolve_use_pdl(self, ordinal: int) -> bool:
        if self.use_pdl is not None:
            return self.use_pdl
        return sm120_consumer_pdl_enabled(
            ordinal,
            env_var=_PDL_ENV_VAR,
            default=False,
        )

    def _select_vec_width(self, active_tensors: tuple[torch.Tensor, ...]) -> int:
        max_vec = 16 // self.dtype.itemsize
        if self.width % max_vec != 0:
            return 1
        if all(tensor.data_ptr() % 16 == 0 for tensor in active_tensors):
            return max_vec
        return 1

    def _compile_device(self, key: tuple[object, ...]):
        (
            ordinal,
            width,
            dtype_name,
            norm_mode,
            use_pdl,
            fast_math,
            has_bias,
            bias_1d,
            has_weight,
            has_norm_bias,
            modulate,
            vec_width,
        ) = key
        deferred = planning() or compile_only_launches_enabled()
        if not deferred and not is_supported(ordinal):
            raise RuntimeError(
                f"FusedAdaLnGateResidualNormKernel requires an SM12x (SM120/SM121) CUDA device (got cuda:{ordinal})"
            )
        entry = _Kernel(
            width,
            dtype_name,
            norm_mode,
            use_pdl,
            fast_math,
            has_bias,
            bias_1d,
            has_weight,
            has_norm_bias,
            modulate,
            vec_width,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
        dtype = _CUTE_DTYPES[getattr(torch, dtype_name)]
        align = 16 if vec_width > 1 else dtype.width // 8
        pointers = tuple(
            make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)
            for _ in range(10)
        )
        with torch.cuda.device(ordinal):
            return compile_cute(
                entry,
                *pointers,
                Int32(1),
                Int32(1),
                Int32(1),
                Float32(self.eps),
                current_cuda_stream(),
                compile_spec=_compile_spec(key),
            )

    def _key(
        self,
        ordinal: int,
        has_bias: bool,
        has_weight: bool,
        has_norm_bias: bool,
        modulate: bool,
        *,
        bias_1d: bool = False,
        vec_width: int | None = None,
    ) -> tuple[object, ...]:
        if vec_width is None:
            max_vec = 16 // self.dtype.itemsize
            vec_width = max_vec if self.width % max_vec == 0 else 1
        return (
            ordinal,
            self.width,
            str(self.dtype).removeprefix("torch."),
            self.norm_mode,
            self._resolve_use_pdl(ordinal),
            self.fast_math,
            has_bias,
            bias_1d if has_bias else False,
            has_weight,
            has_norm_bias,
            modulate,
            vec_width,
        )

    @staticmethod
    def _observe(carrier: _Carrier) -> None:
        for program in carrier.__b12x_programs__:
            record_program(program, carrier.raw)
        retain_program_carriers(carrier)

    def _resolve_program(self, key: tuple[object, ...]) -> _Carrier:
        if planning() or compile_only_launches_enabled():
            raw = self._compile_device(key)
            carrier = attach_programs(_Carrier(raw), raw)
            retain_program_carriers(carrier)
            return carrier
        with _LOCK:
            carrier = _PROGRAM_CACHE.get(key)
            if carrier is not None:
                self._observe(carrier)
                return carrier
            raw = self._compile_device(key)
            carrier = attach_programs(_Carrier(raw), raw)
            _PROGRAM_CACHE[key] = carrier
            self._observe(carrier)
            return carrier

    def __call__(
        self,
        residual: torch.Tensor,
        sublayer: torch.Tensor,
        gate: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
        norm_bias: torch.Tensor | None = None,
        next_scale: torch.Tensor | None = None,
        next_shift: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ):
        if residual.ndim != 2 or residual.shape[1] != self.width:
            raise ValueError("residual must be a rank-2 tensor of the configured width")
        rows = residual.shape[0]
        if not 0 <= rows < 2**31 or rows * self.width * self.dtype.itemsize >= 2**63:
            raise ValueError("residual shape exceeds signed launch or offset limits")
        if residual.dtype != self.dtype or not residual.is_cuda:
            raise TypeError("residual must be a CUDA tensor of the configured dtype")
        if self.device is not None and self.device.index is not None:
            if residual.device.index != self.device.index:
                raise ValueError("residual is on a different CUDA device")
        tensors = [residual, sublayer, gate]
        if any(
            tensor.dtype != self.dtype
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != residual.device
            for tensor in tensors
        ):
            raise ValueError(
                "inputs must be contiguous same-device native-dtype CUDA tensors"
            )
        if sublayer.shape != residual.shape or gate.ndim != 2:
            raise ValueError("sublayer must match residual and gate must be rank 2")
        gate_rows = gate.shape[0]
        if gate.shape[1] != self.width:
            raise ValueError("gate must have shape [B, D] or [M, D]")
        if rows == 0:
            if gate_rows not in (0, 1):
                raise ValueError("gate must have 0 or 1 rows when residual is empty")
        else:
            if not 0 < gate_rows <= rows:
                raise ValueError("gate must have shape [B, D] or [M, D]")
            if gate_rows not in (1, rows) and rows % gate_rows:
                raise ValueError("gate batch rows must divide residual rows")
        optional = {
            "bias": bias,
            "weight": weight,
            "norm_bias": norm_bias,
            "next_scale": next_scale,
            "next_shift": next_shift,
        }
        if self.norm_mode == "none" and any(
            optional[name] is not None
            for name in ("weight", "norm_bias", "next_scale", "next_shift")
        ):
            raise ValueError("norm parameters and modulation require a norm mode")
        if (next_scale is None) != (next_shift is None):
            raise ValueError("next_scale and next_shift must be supplied together")
        bias_1d = False
        for name, tensor in optional.items():
            if tensor is None:
                continue
            if name == "bias":
                if tensor.shape == (self.width,):
                    bias_1d = True
                elif tensor.shape == residual.shape:
                    bias_1d = False
                else:
                    raise ValueError("bias must have shape [D] or [M, D]")
            elif name in ("weight", "norm_bias"):
                if tensor.shape != (self.width,):
                    raise ValueError(f"{name} has an incompatible shape")
            else:
                if tensor.ndim != 2 or tensor.shape[1] != self.width:
                    raise ValueError("modulation must have shape [B, D] or [M, D]")
                if rows == 0:
                    if tensor.shape[0] not in (0, 1):
                        raise ValueError(
                            "modulation must have 0 or 1 rows when residual is empty"
                        )
                elif not 0 < tensor.shape[0] <= rows or (
                    tensor.shape[0] != rows and rows % tensor.shape[0]
                ):
                    raise ValueError("modulation batch rows must divide residual rows")
            if (
                tensor.dtype != self.dtype
                or not tensor.is_cuda
                or not tensor.is_contiguous()
                or tensor.device != residual.device
            ):
                raise ValueError(f"{name} must be contiguous same-device native dtype")
        if self.norm_mode == "none" and out is not None:
            raise ValueError("out is unused with norm_mode none")

        if residual_out is None:
            residual_out = torch.empty_like(residual)
        if self.norm_mode != "none" and out is None:
            out = torch.empty_like(residual)
        output_pairs = (
            (("residual_out", residual_out),)
            if out is None
            else (("residual_out", residual_out), ("out", out))
        )
        for name, tensor in output_pairs:
            if (
                tensor.shape != residual.shape
                or tensor.dtype != self.dtype
                or not tensor.is_cuda
                or not tensor.is_contiguous()
                or tensor.device != residual.device
            ):
                raise ValueError(f"{name} must match residual shape, dtype, and device")

        input_pairs = [("residual", residual), ("sublayer", sublayer), ("gate", gate)]
        input_pairs.extend(
            (name, tensor) for name, tensor in optional.items() if tensor is not None
        )
        _reject_aliases(tuple(input_pairs), output_pairs)

        scale_rows = rows if next_scale is None else next_scale.shape[0]
        if next_shift is not None and next_shift.shape[0] != scale_rows:
            raise ValueError("next_scale and next_shift must have matching rows")

        if rows == 0:
            return residual_out, out

        active_tensors = tuple(t for _, t in input_pairs) + tuple(
            t for _, t in output_pairs
        )
        vec_width = self._select_vec_width(active_tensors)
        key = self._key(
            residual.device.index,
            bias is not None,
            weight is not None,
            norm_bias is not None,
            next_scale is not None,
            bias_1d=bias_1d,
            vec_width=vec_width,
        )
        if planning() or compile_only_launches_enabled():
            self._resolve_program(key)
            return residual_out, out
        with torch.cuda.device(residual.device):
            capturing = torch.cuda.is_current_stream_capturing()
            with _LOCK:
                carrier = _WARM_CACHE.get(key)
            if carrier is not None:
                self._observe(carrier)
            elif capturing:
                raise RuntimeError(
                    "compile and warm the kernel before CUDA graph capture"
                )
            else:
                carrier = self._resolve_program(key)
                load_programs(carrier)
            dtype = _CUTE_DTYPES[self.dtype]
            align = 16 if vec_width > 1 else self.dtype.itemsize
            dummy = residual
            launch_tensors = (
                residual,
                sublayer,
                gate,
                bias if bias is not None else dummy,
                residual_out,
                weight if weight is not None else dummy,
                norm_bias if norm_bias is not None else dummy,
                next_scale if next_scale is not None else dummy,
                next_shift if next_shift is not None else dummy,
                out if out is not None else residual_out,
            )
            pointers = tuple(
                make_ptr(
                    dtype,
                    tensor.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=align,
                )
                for tensor in launch_tensors
            )
            run_compiled(
                carrier.raw,
                (
                    *pointers,
                    Int32(rows),
                    Int32(gate_rows),
                    Int32(scale_rows),
                    Float32(self.eps),
                    current_cuda_stream(),
                ),
            )
        if not capturing:
            with _LOCK:
                if _PROGRAM_CACHE.get(key) is carrier:
                    _WARM_CACHE[key] = carrier
        return residual_out, out


__all__ = ["FusedAdaLnGateResidualNormKernel", "is_supported"]
