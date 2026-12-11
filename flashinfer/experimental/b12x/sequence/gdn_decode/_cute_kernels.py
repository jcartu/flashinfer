"""CuTeDSL launches for Qwen GDN decode stages.

Vectorized SM120 CuTe-DSL kernels for packed Qwen GDN recurrence and gated
RMSNorm with opt-out SM120 Programmatic Dependent Launch (PDL) chaining.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.memory import (
    ld_global_v2_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

from ._impl import Binding


_KEY_DIM = 128
_VALUE_DIM = 128
_VALUE_ROWS_PER_CTA = 32
_KEY_LANES_PER_ROW = 8
_MAX_WORK_CTAS = 1536
_KEYS_PER_THREAD = _KEY_DIM // _KEY_LANES_PER_ROW
_THREADS = _VALUE_ROWS_PER_CTA * _KEY_LANES_PER_ROW
_WARPS_PER_CTA = _THREADS // 32
_NORM_THREADS = 256
_NORM_WARPS_PER_CTA = _NORM_THREADS // 32
_NORM_MAX_CTAS = 192
_GROUPED_VALUE_HEADS = 2

_KERNEL_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: set[tuple[object, ...]] = set()
_NORM_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_NORM_WARMED: set[tuple[object, ...]] = set()
_NORM_TENSOR_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_KERNEL_CACHE)
register_program_cache(_NORM_CACHE)
register_program_cache(_NORM_TENSOR_CACHE)


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack two packed BF16 values from a Uint32 to exact Float32 via bit-shift."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [packed.ir_value(loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 r_lo, r_hi;\n"
        "shl.b32 r_lo, $2, 16;\n"
        "and.b32 r_hi, $2, 0xffff0000;\n"
        "mov.b32 $0, r_lo;\n"
        "mov.b32 $1, r_hi;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo_f32 = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    hi_f32 = llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    return Float32(lo_f32), Float32(hi_f32)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


def _pdl_enabled(device_index: int | None) -> bool:
    return sm120_consumer_pdl_enabled(
        device_index, env_var="B12X_GDN_DECODE_PDL", default=True
    )


def _numeric_type(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float32:
        return Float32
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    raise TypeError(f"unsupported CuTe GDN dtype {dtype}")


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


class _GatedRmsNormKernel:
    def __init__(
        self,
        *,
        max_tokens: int,
        value_heads: int,
        sigmoid_gate: bool,
        norm_weight_type: type[cutlass.Numeric],
        norm_fp32: bool,
        use_pdl: bool = False,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.value_heads = int(value_heads)
        self.sigmoid_gate = bool(sigmoid_gate)
        self.norm_weight_type = norm_weight_type
        self.norm_fp32 = bool(norm_fp32)
        self.use_pdl = bool(use_pdl)
        total_rows = self.max_tokens * self.value_heads
        natural_grid = (total_rows + _NORM_WARPS_PER_CTA - 1) // _NORM_WARPS_PER_CTA
        self.grid_ctas = max(1, min(_NORM_MAX_CTAS, natural_grid))

    @cute.jit
    def __call__(
        self,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        num_tokens: cute.Pointer,
        token_capacity: Int32,
        output_token_stride: Int64,
        output_head_stride: Int64,
        z_token_stride: Int64,
        z_head_stride: Int64,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            output,
            z,
            norm_weight,
            num_tokens,
            token_capacity,
            output_token_stride,
            output_head_stride,
            z_token_stride,
            z_head_stride,
            eps,
        ).launch(
            grid=(self.grid_ctas, 1, 1),
            block=(_NORM_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        output: cute.Pointer,
        z: cute.Pointer,
        norm_weight: cute.Pointer,
        num_tokens: cute.Pointer,
        token_capacity: Int32,
        output_token_stride: Int64,
        output_head_stride: Int64,
        z_token_stride: Int64,
        z_head_stride: Int64,
        eps: Float32,
    ):
        block, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        grid, _, _ = cute.arch.grid_dim()
        warp = Int32(thread) // Int32(32)
        lane = Int32(thread) % Int32(32)
        col0 = lane * Int32(4)

        out_base_ptr = Int64(output.toint())
        z_base_ptr = Int64(z.toint())
        w_base_ptr = Int64(norm_weight.toint())
        out_aligned = (
            ((out_base_ptr & Int64(7)) == Int64(0))
            & ((output_token_stride & Int64(3)) == Int64(0))
            & ((output_head_stride & Int64(3)) == Int64(0))
        )
        z_aligned = (
            ((z_base_ptr & Int64(7)) == Int64(0))
            & ((z_token_stride & Int64(3)) == Int64(0))
            & ((z_head_stride & Int64(3)) == Int64(0))
        )

        # Prefetch norm_weight, num_tokens, and the first row z BEFORE griddepcontrol_wait()
        # so independent HBM loads overlap with the tail of _PackedRecurrentQwenKernel.
        nw0, nw1, nw2, nw3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if cutlass.const_expr(self.norm_weight_type is Float32):
            if (w_base_ptr & Int64(15)) == Int64(0):
                nw0, nw1, nw2, nw3 = ld_global_v4_f32(
                    w_base_ptr + col0.to(Int64) * Int64(4)
                )
            else:
                nw0 = Float32(norm_weight[col0 + Int32(0)])
                nw1 = Float32(norm_weight[col0 + Int32(1)])
                nw2 = Float32(norm_weight[col0 + Int32(2)])
                nw3 = Float32(norm_weight[col0 + Int32(3)])
        else:
            if (w_base_ptr & Int64(7)) == Int64(0):
                w_lo, w_hi = ld_global_v2_u32(w_base_ptr + col0.to(Int64) * Int64(2))
                nw0, nw1 = _bf16x2_to_f32x2(w_lo)
                nw2, nw3 = _bf16x2_to_f32x2(w_hi)
            else:
                nw0 = Float32(norm_weight[col0 + Int32(0)])
                nw1 = Float32(norm_weight[col0 + Int32(1)])
                nw2 = Float32(norm_weight[col0 + Int32(2)])
                nw3 = Float32(norm_weight[col0 + Int32(3)])

        token_value_head = (Int32(block) * Int32(_NORM_WARPS_PER_CTA) + warp).to(Int64)
        row_stride = (Int32(grid) * Int32(_NORM_WARPS_PER_CTA)).to(Int64)
        clamped_cap = cutlass.max(Int32(0), token_capacity)
        total_rows = clamped_cap.to(Int64) * Int64(self.value_heads)
        live_tokens = num_tokens[Int32(0)].to(Int32)
        bounded_tokens = cutlass.max(Int32(0), cutlass.min(live_tokens, clamped_cap))

        pz0, pz1, pz2, pz3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if token_value_head < total_rows:
            first_token = (token_value_head // Int64(self.value_heads)).to(Int32)
            first_head = (token_value_head % Int64(self.value_heads)).to(Int32)
            if first_token < bounded_tokens:
                first_z_off = (
                    first_token.to(Int64) * z_token_stride
                    + first_head.to(Int64) * z_head_stride
                    + col0.to(Int64)
                )
                if z_aligned:
                    zl, zh = ld_global_v2_u32(z_base_ptr + first_z_off * Int64(2))
                    pz0, pz1 = _bf16x2_to_f32x2(zl)
                    pz2, pz3 = _bf16x2_to_f32x2(zh)
                else:
                    pz0 = Float32(z[first_z_off + Int64(0)])
                    pz1 = Float32(z[first_z_off + Int64(1)])
                    pz2 = Float32(z[first_z_off + Int64(2)])
                    pz3 = Float32(z[first_z_off + Int64(3)])

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        is_first = Int32(1)
        while token_value_head < total_rows:
            token = (token_value_head // Int64(self.value_heads)).to(Int32)
            value_head = (token_value_head % Int64(self.value_heads)).to(Int32)
            out_off = (
                token.to(Int64) * output_token_stride
                + value_head.to(Int64) * output_head_stride
                + col0.to(Int64)
            )
            if token >= bounded_tokens:
                if out_aligned:
                    st_global_v2_u32(
                        out_base_ptr + out_off * Int64(2), Uint32(0), Uint32(0)
                    )
                else:
                    output[out_off + Int64(0)] = BFloat16(0.0)
                    output[out_off + Int64(1)] = BFloat16(0.0)
                    output[out_off + Int64(2)] = BFloat16(0.0)
                    output[out_off + Int64(3)] = BFloat16(0.0)
            else:
                v0, v1, v2, v3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if out_aligned:
                    ol, oh = ld_global_v2_u32(out_base_ptr + out_off * Int64(2))
                    v0, v1 = _bf16x2_to_f32x2(ol)
                    v2, v3 = _bf16x2_to_f32x2(oh)
                else:
                    v0 = Float32(output[out_off + Int64(0)])
                    v1 = Float32(output[out_off + Int64(1)])
                    v2 = Float32(output[out_off + Int64(2)])
                    v3 = Float32(output[out_off + Int64(3)])

                z0, z1, z2, z3 = pz0, pz1, pz2, pz3
                if is_first == Int32(0):
                    z_off = (
                        token.to(Int64) * z_token_stride
                        + value_head.to(Int64) * z_head_stride
                        + col0.to(Int64)
                    )
                    if z_aligned:
                        zl, zh = ld_global_v2_u32(z_base_ptr + z_off * Int64(2))
                        z0, z1 = _bf16x2_to_f32x2(zl)
                        z2, z3 = _bf16x2_to_f32x2(zh)
                    else:
                        z0 = Float32(z[z_off + Int64(0)])
                        z1 = Float32(z[z_off + Int64(1)])
                        z2 = Float32(z[z_off + Int64(2)])
                        z3 = Float32(z[z_off + Int64(3)])

                square_sum = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                square_sum = warp_reduce(square_sum, _add)
                inv_rms = cute.math.rsqrt(
                    square_sum / Float32(_VALUE_DIM) + eps,
                    fastmath=False,
                )

                vals = cute.make_rmem_tensor((4,), Float32)
                weights = cute.make_rmem_tensor((4,), Float32)
                gates = cute.make_rmem_tensor((4,), Float32)
                vals[0], vals[1], vals[2], vals[3] = v0, v1, v2, v3
                weights[0], weights[1], weights[2], weights[3] = nw0, nw1, nw2, nw3
                gates[0], gates[1], gates[2], gates[3] = z0, z1, z2, z3

                outs = cute.make_rmem_tensor((4,), Float32)
                for e in cutlass.range_constexpr(4):
                    normalized = vals[e] * inv_rms
                    weighted = Float32(0.0)
                    if cutlass.const_expr(self.norm_fp32):
                        weighted = normalized * weights[e]
                    else:
                        normalized_bf16 = BFloat16(normalized)
                        if cutlass.const_expr(self.norm_weight_type is Float32):
                            weighted = Float32(normalized_bf16) * weights[e]
                        else:
                            weighted = Float32(
                                BFloat16(normalized_bf16 * BFloat16(weights[e]))
                            )
                    gate_input = gates[e]
                    gate = cute.arch.rcp_approx(
                        Float32(1.0) + cute.math.exp(-gate_input, fastmath=False)
                    )
                    if cutlass.const_expr(not self.sigmoid_gate):
                        gate *= gate_input
                    outs[e] = weighted * gate

                if out_aligned:
                    st_global_v2_u32(
                        out_base_ptr + out_off * Int64(2),
                        pack_f32x2_to_bf16x2(outs[0], outs[1]),
                        pack_f32x2_to_bf16x2(outs[2], outs[3]),
                    )
                else:
                    output[out_off + Int64(0)] = BFloat16(outs[0])
                    output[out_off + Int64(1)] = BFloat16(outs[1])
                    output[out_off + Int64(2)] = BFloat16(outs[2])
                    output[out_off + Int64(3)] = BFloat16(outs[3])

            is_first = Int32(0)
            token_value_head += row_stride


class _PackedRecurrentQwenKernel:
    def __init__(
        self,
        *,
        max_seqs: int,
        state_index_columns: int,
        key_heads: int,
        value_heads: int,
        qk_l2norm: bool,
        null_state_index: int | None,
        state_type: type[cutlass.Numeric],
        use_pdl: bool = False,
    ) -> None:
        self.max_seqs = int(max_seqs)
        self.state_index_columns = int(state_index_columns)
        self.key_heads = int(key_heads)
        self.value_heads = int(value_heads)
        self.head_ratio = self.value_heads // self.key_heads
        if self.value_heads % self.key_heads != 0 or self.head_ratio not in (2, 3):
            raise ValueError(
                "CuTe Qwen GDN requires two or three value heads per key head"
            )
        self.work_ctas = min(
            _MAX_WORK_CTAS,
            self.max_seqs * self.value_heads * (_VALUE_DIM // _VALUE_ROWS_PER_CTA),
        )
        self.packed_qkv_width = (
            2 * self.key_heads * _KEY_DIM + self.value_heads * _VALUE_DIM
        )
        self.qk_l2norm = bool(qk_l2norm)
        self.has_null_state_index = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)
        self.state_type = state_type
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        mixed_qkv: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        recurrent_state: cute.Pointer,
        query_start_loc: cute.Pointer,
        num_accepted_tokens: cute.Pointer,
        state_indices: cute.Pointer,
        num_seqs: cute.Pointer,
        output: cute.Pointer,
        state_slot_stride: Int64,
        mixed_token_stride: Int64,
        a_token_stride: Int64,
        b_token_stride: Int64,
        output_token_stride: Int64,
        state_index_request_stride: Int64,
        state_index_column_stride: Int64,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            recurrent_state,
            query_start_loc,
            num_accepted_tokens,
            state_indices,
            num_seqs,
            output,
            state_slot_stride,
            mixed_token_stride,
            a_token_stride,
            b_token_stride,
            output_token_stride,
            state_index_request_stride,
            state_index_column_stride,
            scale,
        ).launch(
            # Stage 1 is the PDL producer (signals griddepcontrol_launch_dependents
            # for Stage 2); intentionally omit use_pdl=True here because Stage 1 has
            # no griddepcontrol_wait() and must not overlap with upstream kernels.
            grid=(self.work_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _load_state_row(
        self,
        recurrent_state: cute.Pointer,
        state_base_ptr: Int64,
        state_base: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state,
    ):
        if cutlass.const_expr(self.state_type is BFloat16):
            if state_aligned:
                row_bytes = state_base_ptr + state_base * Int64(2)
                for chunk in cutlass.range_constexpr(2):
                    col0 = key_lane * Int32(8) + Int32(chunk * 64)
                    w0, w1, w2, w3 = ld_global_v4_u32(
                        row_bytes + col0.to(Int64) * Int64(2)
                    )
                    f0, f1 = _bf16x2_to_f32x2(w0)
                    f2, f3 = _bf16x2_to_f32x2(w1)
                    f4, f5 = _bf16x2_to_f32x2(w2)
                    f6, f7 = _bf16x2_to_f32x2(w3)
                    state[chunk * 8 + 0] = f0
                    state[chunk * 8 + 1] = f1
                    state[chunk * 8 + 2] = f2
                    state[chunk * 8 + 3] = f3
                    state[chunk * 8 + 4] = f4
                    state[chunk * 8 + 5] = f5
                    state[chunk * 8 + 6] = f6
                    state[chunk * 8 + 7] = f7
            else:
                for chunk in cutlass.range_constexpr(2):
                    col0 = key_lane * Int32(8) + Int32(chunk * 64)
                    for e in cutlass.range_constexpr(8):
                        state[chunk * 8 + e] = Float32(
                            recurrent_state[state_base + (col0 + Int32(e)).to(Int64)]
                        )
        else:
            if state_aligned:
                row_bytes = state_base_ptr + state_base * Int64(4)
                for chunk in cutlass.range_constexpr(4):
                    col0 = key_lane * Int32(4) + Int32(chunk * 32)
                    v0, v1, v2, v3 = ld_global_v4_f32(
                        row_bytes + col0.to(Int64) * Int64(4)
                    )
                    state[chunk * 4 + 0] = v0
                    state[chunk * 4 + 1] = v1
                    state[chunk * 4 + 2] = v2
                    state[chunk * 4 + 3] = v3
            else:
                for chunk in cutlass.range_constexpr(4):
                    col0 = key_lane * Int32(4) + Int32(chunk * 32)
                    for e in cutlass.range_constexpr(4):
                        state[chunk * 4 + e] = Float32(
                            recurrent_state[state_base + (col0 + Int32(e)).to(Int64)]
                        )

    @cute.jit
    def _store_state_row(
        self,
        recurrent_state: cute.Pointer,
        state_base_ptr: Int64,
        destination_base: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state,
    ):
        if cutlass.const_expr(self.state_type is BFloat16):
            if state_aligned:
                row_bytes = state_base_ptr + destination_base * Int64(2)
                for chunk in cutlass.range_constexpr(2):
                    col0 = key_lane * Int32(8) + Int32(chunk * 64)
                    st_global_v4_u32(
                        row_bytes + col0.to(Int64) * Int64(2),
                        pack_f32x2_to_bf16x2(
                            state[chunk * 8 + 0], state[chunk * 8 + 1]
                        ),
                        pack_f32x2_to_bf16x2(
                            state[chunk * 8 + 2], state[chunk * 8 + 3]
                        ),
                        pack_f32x2_to_bf16x2(
                            state[chunk * 8 + 4], state[chunk * 8 + 5]
                        ),
                        pack_f32x2_to_bf16x2(
                            state[chunk * 8 + 6], state[chunk * 8 + 7]
                        ),
                    )
            else:
                for chunk in cutlass.range_constexpr(2):
                    col0 = key_lane * Int32(8) + Int32(chunk * 64)
                    for e in cutlass.range_constexpr(8):
                        recurrent_state[
                            destination_base + (col0 + Int32(e)).to(Int64)
                        ] = BFloat16(state[chunk * 8 + e])
        else:
            if state_aligned:
                row_bytes = state_base_ptr + destination_base * Int64(4)
                for chunk in cutlass.range_constexpr(4):
                    col0 = key_lane * Int32(4) + Int32(chunk * 32)
                    st_global_v4_f32(
                        row_bytes + col0.to(Int64) * Int64(4),
                        state[chunk * 4 + 0],
                        state[chunk * 4 + 1],
                        state[chunk * 4 + 2],
                        state[chunk * 4 + 3],
                    )
            else:
                for chunk in cutlass.range_constexpr(4):
                    col0 = key_lane * Int32(4) + Int32(chunk * 32)
                    for e in cutlass.range_constexpr(4):
                        recurrent_state[
                            destination_base + (col0 + Int32(e)).to(Int64)
                        ] = state[chunk * 4 + e]

    @cute.jit
    def _stage_qk_warp0(
        self,
        mixed_qkv: cute.Pointer,
        mixed_base_ptr: Int64,
        mixed_aligned: Boolean,
        q_base: Int64,
        k_base: Int64,
        shared_q,
        shared_k,
        shared_offset: Int32,
        lane: Int32,
        scale: Float32,
    ):
        col0 = lane * Int32(4)
        q0, q1, q2, q3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        k0, k1, k2, k3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if mixed_aligned:
            ql, qh = ld_global_v2_u32(
                mixed_base_ptr + (q_base + col0.to(Int64)) * Int64(2)
            )
            q0, q1 = _bf16x2_to_f32x2(ql)
            q2, q3 = _bf16x2_to_f32x2(qh)
            kl, kh = ld_global_v2_u32(
                mixed_base_ptr + (k_base + col0.to(Int64)) * Int64(2)
            )
            k0, k1 = _bf16x2_to_f32x2(kl)
            k2, k3 = _bf16x2_to_f32x2(kh)
        else:
            q0 = Float32(mixed_qkv[q_base + (col0 + Int32(0)).to(Int64)])
            q1 = Float32(mixed_qkv[q_base + (col0 + Int32(1)).to(Int64)])
            q2 = Float32(mixed_qkv[q_base + (col0 + Int32(2)).to(Int64)])
            q3 = Float32(mixed_qkv[q_base + (col0 + Int32(3)).to(Int64)])
            k0 = Float32(mixed_qkv[k_base + (col0 + Int32(0)).to(Int64)])
            k1 = Float32(mixed_qkv[k_base + (col0 + Int32(1)).to(Int64)])
            k2 = Float32(mixed_qkv[k_base + (col0 + Int32(2)).to(Int64)])
            k3 = Float32(mixed_qkv[k_base + (col0 + Int32(3)).to(Int64)])

        if cutlass.const_expr(self.qk_l2norm):
            q_square_sum = warp_reduce(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, _add)
            k_square_sum = warp_reduce(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3, _add)
            q_scale = (
                cute.math.rsqrt(q_square_sum + Float32(1.0e-6), fastmath=False) * scale
            )
            k_inv_norm = cute.math.rsqrt(k_square_sum + Float32(1.0e-6), fastmath=False)
            shared_q[shared_offset + col0 + Int32(0)] = q0 * q_scale
            shared_q[shared_offset + col0 + Int32(1)] = q1 * q_scale
            shared_q[shared_offset + col0 + Int32(2)] = q2 * q_scale
            shared_q[shared_offset + col0 + Int32(3)] = q3 * q_scale
            shared_k[shared_offset + col0 + Int32(0)] = k0 * k_inv_norm
            shared_k[shared_offset + col0 + Int32(1)] = k1 * k_inv_norm
            shared_k[shared_offset + col0 + Int32(2)] = k2 * k_inv_norm
            shared_k[shared_offset + col0 + Int32(3)] = k3 * k_inv_norm
        else:
            shared_q[shared_offset + col0 + Int32(0)] = q0 * scale
            shared_q[shared_offset + col0 + Int32(1)] = q1 * scale
            shared_q[shared_offset + col0 + Int32(2)] = q2 * scale
            shared_q[shared_offset + col0 + Int32(3)] = q3 * scale
            shared_k[shared_offset + col0 + Int32(0)] = k0
            shared_k[shared_offset + col0 + Int32(1)] = k1
            shared_k[shared_offset + col0 + Int32(2)] = k2
            shared_k[shared_offset + col0 + Int32(3)] = k3

    @cute.jit
    def _zero_request(
        self,
        output: cute.Pointer,
        start: Int32,
        end: Int32,
        value_head: Int32,
        value_row: Int32,
        output_token_stride: Int64,
    ):
        for relative_token in cutlass.range_constexpr(self.state_index_columns):
            if Int32(relative_token) < end - start:
                token = start + Int32(relative_token)
                output_offset = (
                    token.to(Int64) * output_token_stride
                    + value_head.to(Int64) * Int64(_VALUE_DIM)
                    + value_row.to(Int64)
                )
                output[output_offset] = BFloat16(0.0)

    @cute.jit
    def _run_request(
        self,
        mixed_qkv: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        recurrent_state: cute.Pointer,
        state_indices: cute.Pointer,
        output: cute.Pointer,
        request: Int32,
        value_head: Int32,
        key_head: Int32,
        value_row: Int32,
        start: Int32,
        end: Int32,
        source_index: Int64,
        state_slot_stride: Int64,
        mixed_token_stride: Int64,
        a_token_stride: Int64,
        b_token_stride: Int64,
        output_token_stride: Int64,
        state_index_request_stride: Int64,
        state_index_column_stride: Int64,
        scale: Float32,
        state_base_ptr: Int64,
        state_aligned: Boolean,
        mixed_base_ptr: Int64,
        mixed_aligned: Boolean,
    ):
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        lane = Int32(cute.arch.lane_idx())
        key_lane = thread % Int32(_KEY_LANES_PER_ROW)
        row_leader = lane - key_lane

        # All pool-scaled products are widened before multiplication. A valid
        # recycled slot can place the first live state element past 2^31.
        state_base = (
            source_index * state_slot_stride
            + value_head.to(Int64) * Int64(_VALUE_DIM * _KEY_DIM)
            + value_row.to(Int64) * Int64(_KEY_DIM)
        )
        state = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
        self._load_state_row(
            recurrent_state, state_base_ptr, state_base, key_lane, state_aligned, state
        )

        allocator = cutlass.utils.SmemAllocator()
        shared_q = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((_KEY_DIM,), stride=(1,)),
            byte_alignment=16,
        )
        shared_k = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((_KEY_DIM,), stride=(1,)),
            byte_alignment=16,
        )
        shared_params = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((2,), stride=(1,)),
            byte_alignment=8,
        )
        a_log_scale = Float32(0.0)
        dt_bias_value = Float32(0.0)
        if thread == Int32(0):
            a_log_scale = cute.math.exp(Float32(A_log[value_head]), fastmath=False)
            dt_bias_value = Float32(dt_bias[value_head])

        for relative_token in cutlass.range_constexpr(self.state_index_columns):
            if Int32(relative_token) < end - start:
                token = start + Int32(relative_token)
                token_base = token.to(Int64) * mixed_token_stride
                q_base = token_base + key_head.to(Int64) * Int64(_KEY_DIM)
                k_base = (
                    token_base
                    + Int64(self.key_heads * _KEY_DIM)
                    + key_head.to(Int64) * Int64(_KEY_DIM)
                )

                if thread < Int32(32):
                    self._stage_qk_warp0(
                        mixed_qkv,
                        mixed_base_ptr,
                        mixed_aligned,
                        q_base,
                        k_base,
                        shared_q,
                        shared_k,
                        Int32(0),
                        lane,
                        scale,
                    )
                if thread == Int32(0):
                    a_offset = token.to(Int64) * a_token_stride + value_head.to(Int64)
                    b_offset = token.to(Int64) * b_token_stride + value_head.to(Int64)
                    softplus_input = Float32(a[a_offset]) + dt_bias_value
                    softplus = softplus_input
                    if softplus_input <= Float32(20.0):
                        softplus = cute.math.log1p(
                            cute.math.exp(softplus_input, fastmath=False),
                            fastmath=False,
                        )
                    shared_params[Int32(0)] = cute.math.exp(
                        -a_log_scale * softplus,
                        fastmath=False,
                    )
                    beta = cute.arch.rcp_approx(
                        Float32(1.0)
                        + cute.math.exp(-Float32(b[b_offset]), fastmath=False)
                    )
                    # Qwen rounds beta through BF16 before the state update.
                    shared_params[Int32(1)] = Float32(BFloat16(beta))
                cute.arch.sync_threads()

                decay = Float32(shared_params[Int32(0)])
                beta = Float32(shared_params[Int32(1)])
                value = Float32(0.0)
                if key_lane == Int32(0):
                    value_offset = (
                        token_base
                        + Int64(2 * self.key_heads * _KEY_DIM)
                        + value_head.to(Int64) * Int64(_VALUE_DIM)
                        + value_row.to(Int64)
                    )
                    value = Float32(mixed_qkv[value_offset])
                value = Float32(cute.arch.shuffle_sync(value, row_leader))

                state_dot_k = Float32(0.0)
                if cutlass.const_expr(self.state_type is BFloat16):
                    for chunk in cutlass.range_constexpr(2):
                        col0 = key_lane * Int32(8) + Int32(chunk * 64)
                        for e in cutlass.range_constexpr(8):
                            state_value = state[chunk * 8 + e] * decay
                            state[chunk * 8 + e] = state_value
                            state_dot_k += state_value * Float32(
                                shared_k[col0 + Int32(e)]
                            )
                else:
                    for chunk in cutlass.range_constexpr(4):
                        col0 = key_lane * Int32(4) + Int32(chunk * 32)
                        for e in cutlass.range_constexpr(4):
                            state_value = state[chunk * 4 + e] * decay
                            state[chunk * 4 + e] = state_value
                            state_dot_k += state_value * Float32(
                                shared_k[col0 + Int32(e)]
                            )
                state_dot_k = warp_reduce(state_dot_k, _add, _KEY_LANES_PER_ROW)
                delta = (value - state_dot_k) * beta
                decoded = Float32(0.0)
                if cutlass.const_expr(self.state_type is BFloat16):
                    for chunk in cutlass.range_constexpr(2):
                        col0 = key_lane * Int32(8) + Int32(chunk * 64)
                        for e in cutlass.range_constexpr(8):
                            state_value = state[chunk * 8 + e] + delta * Float32(
                                shared_k[col0 + Int32(e)]
                            )
                            state[chunk * 8 + e] = state_value
                            decoded += state_value * Float32(shared_q[col0 + Int32(e)])
                else:
                    for chunk in cutlass.range_constexpr(4):
                        col0 = key_lane * Int32(4) + Int32(chunk * 32)
                        for e in cutlass.range_constexpr(4):
                            state_value = state[chunk * 4 + e] + delta * Float32(
                                shared_k[col0 + Int32(e)]
                            )
                            state[chunk * 4 + e] = state_value
                            decoded += state_value * Float32(shared_q[col0 + Int32(e)])
                decoded = warp_reduce(decoded, _add, _KEY_LANES_PER_ROW)

                if key_lane == Int32(0):
                    output_offset = (
                        token.to(Int64) * output_token_stride
                        + value_head.to(Int64) * Int64(_VALUE_DIM)
                        + value_row.to(Int64)
                    )
                    output[output_offset] = BFloat16(decoded)
                destination_index_offset = (
                    request.to(Int64) * state_index_request_stride
                    + Int64(relative_token) * state_index_column_stride
                )
                destination_index = state_indices[destination_index_offset].to(Int64)
                if cutlass.const_expr(self.has_null_state_index):
                    if destination_index != Int64(self.null_state_index):
                        destination_base = (
                            destination_index * state_slot_stride
                            + value_head.to(Int64) * Int64(_VALUE_DIM * _KEY_DIM)
                            + value_row.to(Int64) * Int64(_KEY_DIM)
                        )
                        self._store_state_row(
                            recurrent_state,
                            state_base_ptr,
                            destination_base,
                            key_lane,
                            state_aligned,
                            state,
                        )
                else:
                    destination_base = (
                        destination_index * state_slot_stride
                        + value_head.to(Int64) * Int64(_VALUE_DIM * _KEY_DIM)
                        + value_row.to(Int64) * Int64(_KEY_DIM)
                    )
                    self._store_state_row(
                        recurrent_state,
                        state_base_ptr,
                        destination_base,
                        key_lane,
                        state_aligned,
                        state,
                    )
                if Int32(relative_token + 1) < end - start:
                    cute.arch.sync_threads()

    @cute.jit
    def _run_grouped_request(
        self,
        mixed_qkv: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        recurrent_state: cute.Pointer,
        state_indices: cute.Pointer,
        output: cute.Pointer,
        request: Int32,
        key_head: Int32,
        value_row: Int32,
        start: Int32,
        end: Int32,
        source_index: Int64,
        state_slot_stride: Int64,
        mixed_token_stride: Int64,
        a_token_stride: Int64,
        b_token_stride: Int64,
        output_token_stride: Int64,
        state_index_request_stride: Int64,
        state_index_column_stride: Int64,
        scale: Float32,
        state_base_ptr: Int64,
        state_aligned: Boolean,
        mixed_base_ptr: Int64,
        mixed_aligned: Boolean,
    ):
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        lane = Int32(cute.arch.lane_idx())
        key_lane = thread % Int32(_KEY_LANES_PER_ROW)
        row_leader = lane - key_lane

        allocator = cutlass.utils.SmemAllocator()
        shared_q = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (self.state_index_columns * _KEY_DIM,), stride=(1,)
            ),
            byte_alignment=16,
        )
        shared_k = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (self.state_index_columns * _KEY_DIM,), stride=(1,)
            ),
            byte_alignment=16,
        )
        shared_params = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (_GROUPED_VALUE_HEADS * self.state_index_columns * 2,),
                stride=(1,),
            ),
            byte_alignment=16,
        )

        a_log_scales = cute.make_rmem_tensor((_GROUPED_VALUE_HEADS,), Float32)
        dt_bias_values = cute.make_rmem_tensor((_GROUPED_VALUE_HEADS,), Float32)
        for value_head_offset in cutlass.range_constexpr(_GROUPED_VALUE_HEADS):
            a_log_scales[value_head_offset] = Float32(0.0)
            dt_bias_values[value_head_offset] = Float32(0.0)
        if thread == Int32(0):
            for value_head_offset in cutlass.range_constexpr(_GROUPED_VALUE_HEADS):
                value_head = key_head * Int32(self.head_ratio) + Int32(
                    value_head_offset
                )
                a_log_scales[value_head_offset] = cute.math.exp(
                    Float32(A_log[value_head]), fastmath=False
                )
                dt_bias_values[value_head_offset] = Float32(dt_bias[value_head])

        for relative_token in cutlass.range_constexpr(self.state_index_columns):
            if Int32(relative_token) < end - start:
                token = start + Int32(relative_token)
                token_base = token.to(Int64) * mixed_token_stride
                q_base = token_base + key_head.to(Int64) * Int64(_KEY_DIM)
                k_base = (
                    token_base
                    + Int64(self.key_heads * _KEY_DIM)
                    + key_head.to(Int64) * Int64(_KEY_DIM)
                )
                shared_token_base = Int32(relative_token * _KEY_DIM)

                if thread < Int32(32):
                    self._stage_qk_warp0(
                        mixed_qkv,
                        mixed_base_ptr,
                        mixed_aligned,
                        q_base,
                        k_base,
                        shared_q,
                        shared_k,
                        shared_token_base,
                        lane,
                        scale,
                    )
                if thread == Int32(0):
                    for value_head_offset in cutlass.range_constexpr(
                        _GROUPED_VALUE_HEADS
                    ):
                        value_head = key_head * Int32(self.head_ratio) + Int32(
                            value_head_offset
                        )
                        a_offset = token.to(Int64) * a_token_stride + value_head.to(
                            Int64
                        )
                        b_offset = token.to(Int64) * b_token_stride + value_head.to(
                            Int64
                        )
                        softplus_input = (
                            Float32(a[a_offset]) + dt_bias_values[value_head_offset]
                        )
                        softplus = softplus_input
                        if softplus_input <= Float32(20.0):
                            softplus = cute.math.log1p(
                                cute.math.exp(softplus_input, fastmath=False),
                                fastmath=False,
                            )
                        param_offset = Int32(
                            (
                                value_head_offset * self.state_index_columns
                                + relative_token
                            )
                            * 2
                        )
                        shared_params[param_offset] = cute.math.exp(
                            -a_log_scales[value_head_offset] * softplus,
                            fastmath=False,
                        )
                        beta = cute.arch.rcp_approx(
                            Float32(1.0)
                            + cute.math.exp(-Float32(b[b_offset]), fastmath=False)
                        )
                        shared_params[param_offset + Int32(1)] = Float32(BFloat16(beta))
        cute.arch.sync_threads()

        for value_head_offset in cutlass.range(Int32(_GROUPED_VALUE_HEADS), unroll=1):
            value_head = key_head * Int32(self.head_ratio) + value_head_offset
            state_base = (
                source_index * state_slot_stride
                + value_head.to(Int64) * Int64(_VALUE_DIM * _KEY_DIM)
                + value_row.to(Int64) * Int64(_KEY_DIM)
            )
            state = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
            self._load_state_row(
                recurrent_state,
                state_base_ptr,
                state_base,
                key_lane,
                state_aligned,
                state,
            )

            for relative_token in cutlass.range_constexpr(self.state_index_columns):
                if Int32(relative_token) < end - start:
                    token = start + Int32(relative_token)
                    token_base = token.to(Int64) * mixed_token_stride
                    param_offset = (
                        value_head_offset * Int32(self.state_index_columns)
                        + Int32(relative_token)
                    ) * Int32(2)
                    decay = Float32(shared_params[param_offset])
                    beta = Float32(shared_params[param_offset + Int32(1)])
                    value = Float32(0.0)
                    if key_lane == Int32(0):
                        value_offset = (
                            token_base
                            + Int64(2 * self.key_heads * _KEY_DIM)
                            + value_head.to(Int64) * Int64(_VALUE_DIM)
                            + value_row.to(Int64)
                        )
                        value = Float32(mixed_qkv[value_offset])
                    value = Float32(cute.arch.shuffle_sync(value, row_leader))

                    shared_token_base = Int32(relative_token * _KEY_DIM)
                    state_dot_k = Float32(0.0)
                    if cutlass.const_expr(self.state_type is BFloat16):
                        for chunk in cutlass.range_constexpr(2):
                            col0 = key_lane * Int32(8) + Int32(chunk * 64)
                            for e in cutlass.range_constexpr(8):
                                state_value = state[chunk * 8 + e] * decay
                                state[chunk * 8 + e] = state_value
                                state_dot_k += state_value * Float32(
                                    shared_k[shared_token_base + col0 + Int32(e)]
                                )
                    else:
                        for chunk in cutlass.range_constexpr(4):
                            col0 = key_lane * Int32(4) + Int32(chunk * 32)
                            for e in cutlass.range_constexpr(4):
                                state_value = state[chunk * 4 + e] * decay
                                state[chunk * 4 + e] = state_value
                                state_dot_k += state_value * Float32(
                                    shared_k[shared_token_base + col0 + Int32(e)]
                                )
                    state_dot_k = warp_reduce(state_dot_k, _add, _KEY_LANES_PER_ROW)
                    delta = (value - state_dot_k) * beta
                    decoded = Float32(0.0)
                    if cutlass.const_expr(self.state_type is BFloat16):
                        for chunk in cutlass.range_constexpr(2):
                            col0 = key_lane * Int32(8) + Int32(chunk * 64)
                            for e in cutlass.range_constexpr(8):
                                state_value = state[chunk * 8 + e] + delta * Float32(
                                    shared_k[shared_token_base + col0 + Int32(e)]
                                )
                                state[chunk * 8 + e] = state_value
                                decoded += state_value * Float32(
                                    shared_q[shared_token_base + col0 + Int32(e)]
                                )
                    else:
                        for chunk in cutlass.range_constexpr(4):
                            col0 = key_lane * Int32(4) + Int32(chunk * 32)
                            for e in cutlass.range_constexpr(4):
                                state_value = state[chunk * 4 + e] + delta * Float32(
                                    shared_k[shared_token_base + col0 + Int32(e)]
                                )
                                state[chunk * 4 + e] = state_value
                                decoded += state_value * Float32(
                                    shared_q[shared_token_base + col0 + Int32(e)]
                                )
                    decoded = warp_reduce(decoded, _add, _KEY_LANES_PER_ROW)

                    if key_lane == Int32(0):
                        output_offset = (
                            token.to(Int64) * output_token_stride
                            + value_head.to(Int64) * Int64(_VALUE_DIM)
                            + value_row.to(Int64)
                        )
                        output[output_offset] = BFloat16(decoded)
                    destination_index_offset = (
                        request.to(Int64) * state_index_request_stride
                        + Int64(relative_token) * state_index_column_stride
                    )
                    destination_index = state_indices[destination_index_offset].to(
                        Int64
                    )
                    if cutlass.const_expr(self.has_null_state_index):
                        if destination_index != Int64(self.null_state_index):
                            destination_base = (
                                destination_index * state_slot_stride
                                + value_head.to(Int64) * Int64(_VALUE_DIM * _KEY_DIM)
                                + value_row.to(Int64) * Int64(_KEY_DIM)
                            )
                            self._store_state_row(
                                recurrent_state,
                                state_base_ptr,
                                destination_base,
                                key_lane,
                                state_aligned,
                                state,
                            )
                    else:
                        destination_base = (
                            destination_index * state_slot_stride
                            + value_head.to(Int64) * Int64(_VALUE_DIM * _KEY_DIM)
                            + value_row.to(Int64) * Int64(_KEY_DIM)
                        )
                        self._store_state_row(
                            recurrent_state,
                            state_base_ptr,
                            destination_base,
                            key_lane,
                            state_aligned,
                            state,
                        )

    @cute.kernel
    def kernel(
        self,
        mixed_qkv: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        recurrent_state: cute.Pointer,
        query_start_loc: cute.Pointer,
        num_accepted_tokens: cute.Pointer,
        state_indices: cute.Pointer,
        num_seqs: cute.Pointer,
        output: cute.Pointer,
        state_slot_stride: Int64,
        mixed_token_stride: Int64,
        a_token_stride: Int64,
        b_token_stride: Int64,
        output_token_stride: Int64,
        state_index_request_stride: Int64,
        state_index_column_stride: Int64,
        scale: Float32,
    ):
        work_block, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        work_block = Int32(work_block)

        state_base_ptr = Int64(recurrent_state.toint())
        if cutlass.const_expr(self.state_type is BFloat16):
            state_aligned = ((state_base_ptr & Int64(15)) == Int64(0)) & (
                (state_slot_stride & Int64(7)) == Int64(0)
            )
        else:
            state_aligned = ((state_base_ptr & Int64(15)) == Int64(0)) & (
                (state_slot_stride & Int64(3)) == Int64(0)
            )
        mixed_base_ptr = Int64(mixed_qkv.toint())
        mixed_aligned = ((mixed_base_ptr & Int64(7)) == Int64(0)) & (
            (mixed_token_stride & Int64(3)) == Int64(0)
        )

        live_seqs = num_seqs[Int32(0)].to(Int32)
        bounded_seqs = cutlass.max(
            Int32(0), cutlass.min(live_seqs, Int32(self.max_seqs))
        )
        value_tiles = Int32(_VALUE_DIM // _VALUE_ROWS_PER_CTA)
        total_work = bounded_seqs * Int32(self.value_heads) * value_tiles
        work_iterations = cutlass.max(
            Int32(0),
            (total_work - work_block + Int32(self.work_ctas - 1))
            // Int32(self.work_ctas),
        )
        for work_iteration in cutlass.range(work_iterations, unroll=1):
            # Warp 0 and thread 0 rewrite the shared q/k, decay and beta for
            # subsequent work items; wait until every warp is done with the last one.
            if work_iteration > Int32(0):
                cute.arch.sync_threads()
            work = work_block + work_iteration * Int32(self.work_ctas)
            value_tile = work % value_tiles
            request_value_head = work // value_tiles
            value_head = request_value_head % Int32(self.value_heads)
            request = request_value_head // Int32(self.value_heads)
            key_head = value_head // Int32(self.head_ratio)
            value_row = value_tile * Int32(_VALUE_ROWS_PER_CTA) + Int32(lane) // Int32(
                _KEY_LANES_PER_ROW
            )
            start = query_start_loc[request].to(Int32)
            end = query_start_loc[request + Int32(1)].to(Int32)
            if end > start:
                accepted_column = num_accepted_tokens[request].to(Int32) - Int32(1)
                source_index_offset = (
                    request.to(Int64) * state_index_request_stride
                    + accepted_column.to(Int64) * state_index_column_stride
                )
                source_index = state_indices[source_index_offset].to(Int64)
                grouped_heads = (end - start > Int32(1)) & (bounded_seqs > Int32(1))
                value_head_in_group = value_head % Int32(self.head_ratio)
                group_leader = value_head_in_group == Int32(0)
                ungrouped_tail = value_head_in_group == Int32(_GROUPED_VALUE_HEADS)
                if cutlass.const_expr(self.has_null_state_index):
                    if source_index == Int64(self.null_state_index):
                        if Int32(lane) % Int32(_KEY_LANES_PER_ROW) == Int32(0):
                            if grouped_heads:
                                if group_leader:
                                    for value_head_offset in cutlass.range_constexpr(
                                        _GROUPED_VALUE_HEADS
                                    ):
                                        self._zero_request(
                                            output,
                                            start,
                                            end,
                                            value_head + Int32(value_head_offset),
                                            value_row,
                                            output_token_stride,
                                        )
                                elif ungrouped_tail:
                                    self._zero_request(
                                        output,
                                        start,
                                        end,
                                        value_head,
                                        value_row,
                                        output_token_stride,
                                    )
                            else:
                                self._zero_request(
                                    output,
                                    start,
                                    end,
                                    value_head,
                                    value_row,
                                    output_token_stride,
                                )
                    else:
                        if grouped_heads:
                            if group_leader:
                                self._run_grouped_request(
                                    mixed_qkv,
                                    a,
                                    b,
                                    A_log,
                                    dt_bias,
                                    recurrent_state,
                                    state_indices,
                                    output,
                                    request,
                                    key_head,
                                    value_row,
                                    start,
                                    end,
                                    source_index,
                                    state_slot_stride,
                                    mixed_token_stride,
                                    a_token_stride,
                                    b_token_stride,
                                    output_token_stride,
                                    state_index_request_stride,
                                    state_index_column_stride,
                                    scale,
                                    state_base_ptr,
                                    state_aligned,
                                    mixed_base_ptr,
                                    mixed_aligned,
                                )
                            elif ungrouped_tail:
                                self._run_request(
                                    mixed_qkv,
                                    a,
                                    b,
                                    A_log,
                                    dt_bias,
                                    recurrent_state,
                                    state_indices,
                                    output,
                                    request,
                                    value_head,
                                    key_head,
                                    value_row,
                                    start,
                                    end,
                                    source_index,
                                    state_slot_stride,
                                    mixed_token_stride,
                                    a_token_stride,
                                    b_token_stride,
                                    output_token_stride,
                                    state_index_request_stride,
                                    state_index_column_stride,
                                    scale,
                                    state_base_ptr,
                                    state_aligned,
                                    mixed_base_ptr,
                                    mixed_aligned,
                                )
                        else:
                            self._run_request(
                                mixed_qkv,
                                a,
                                b,
                                A_log,
                                dt_bias,
                                recurrent_state,
                                state_indices,
                                output,
                                request,
                                value_head,
                                key_head,
                                value_row,
                                start,
                                end,
                                source_index,
                                state_slot_stride,
                                mixed_token_stride,
                                a_token_stride,
                                b_token_stride,
                                output_token_stride,
                                state_index_request_stride,
                                state_index_column_stride,
                                scale,
                                state_base_ptr,
                                state_aligned,
                                mixed_base_ptr,
                                mixed_aligned,
                            )
                else:
                    if grouped_heads:
                        if group_leader:
                            self._run_grouped_request(
                                mixed_qkv,
                                a,
                                b,
                                A_log,
                                dt_bias,
                                recurrent_state,
                                state_indices,
                                output,
                                request,
                                key_head,
                                value_row,
                                start,
                                end,
                                source_index,
                                state_slot_stride,
                                mixed_token_stride,
                                a_token_stride,
                                b_token_stride,
                                output_token_stride,
                                state_index_request_stride,
                                state_index_column_stride,
                                scale,
                                state_base_ptr,
                                state_aligned,
                                mixed_base_ptr,
                                mixed_aligned,
                            )
                        elif ungrouped_tail:
                            self._run_request(
                                mixed_qkv,
                                a,
                                b,
                                A_log,
                                dt_bias,
                                recurrent_state,
                                state_indices,
                                output,
                                request,
                                value_head,
                                key_head,
                                value_row,
                                start,
                                end,
                                source_index,
                                state_slot_stride,
                                mixed_token_stride,
                                a_token_stride,
                                b_token_stride,
                                output_token_stride,
                                state_index_request_stride,
                                state_index_column_stride,
                                scale,
                                state_base_ptr,
                                state_aligned,
                                mixed_base_ptr,
                                mixed_aligned,
                            )
                    else:
                        self._run_request(
                            mixed_qkv,
                            a,
                            b,
                            A_log,
                            dt_bias,
                            recurrent_state,
                            state_indices,
                            output,
                            request,
                            value_head,
                            key_head,
                            value_row,
                            start,
                            end,
                            source_index,
                            state_slot_stride,
                            mixed_token_stride,
                            a_token_stride,
                            b_token_stride,
                            output_token_stride,
                            state_index_request_stride,
                            state_index_column_stride,
                            scale,
                            state_base_ptr,
                            state_aligned,
                            mixed_base_ptr,
                            mixed_aligned,
                        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def _binding_key(
    binding: Binding, *, use_pdl: bool | None = None
) -> tuple[object, ...]:
    if not isinstance(binding, Binding):
        raise TypeError(f"binding must be GDN Binding, got {type(binding)!r}")
    caps = binding._state.caps
    if caps.key_head_dim != _KEY_DIM or caps.value_head_dim != _VALUE_DIM:
        raise ValueError("CuTe Qwen GDN requires key/value head dimensions of 128")
    if tuple(binding.recurrent_state.stride()[1:]) != (
        _VALUE_DIM * _KEY_DIM,
        _KEY_DIM,
        1,
    ):
        raise ValueError("recurrent state must be contiguous within each slot")
    pdl = (
        _pdl_enabled(binding.output.device.index) if use_pdl is None else bool(use_pdl)
    )
    return (
        binding.output.device.index,
        caps.max_seqs,
        caps.state_index_columns,
        caps.key_heads,
        caps.value_heads,
        caps.qk_l2norm,
        caps.null_state_index,
        binding.recurrent_state.dtype,
        binding.state_indices.dtype,
        binding.A_log.dtype,
        binding.dt_bias.dtype,
        pdl,
    )


def _compile(
    binding: Binding, *, use_pdl: bool | None = None
) -> tuple[tuple[object, ...], Callable[..., None]]:
    pdl = (
        _pdl_enabled(binding.output.device.index) if use_pdl is None else bool(use_pdl)
    )
    key = _binding_key(binding, use_pdl=pdl)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return key, cached

    caps = binding._state.caps
    state_type = _numeric_type(binding.recurrent_state.dtype)
    index_type = _numeric_type(binding.state_indices.dtype)
    a_log_type = _numeric_type(binding.A_log.dtype)
    dt_bias_type = _numeric_type(binding.dt_bias.dtype)
    kernel = _PackedRecurrentQwenKernel(
        max_seqs=caps.max_seqs,
        state_index_columns=caps.state_index_columns,
        key_heads=caps.key_heads,
        value_heads=caps.value_heads,
        qk_l2norm=caps.qk_l2norm,
        null_state_index=caps.null_state_index,
        state_type=state_type,
        use_pdl=pdl,
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=kernel,
        cache_key=key,
    )

    raw = b12x_compile(
        kernel,
        _fake_pointer(BFloat16),
        _fake_pointer(BFloat16),
        _fake_pointer(BFloat16),
        _fake_pointer(a_log_type),
        _fake_pointer(dt_bias_type),
        _fake_pointer(state_type),
        _fake_pointer(Int32),
        _fake_pointer(Int32),
        _fake_pointer(index_type),
        _fake_pointer(Int32),
        _fake_pointer(BFloat16),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Float32(1.0),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "sequence.gdn_decode.packed_recurrent_qwen",
            4,
            key[1:],
        ),
    )

    def launch(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        recurrent_state,
        query_start_loc,
        num_accepted_tokens,
        state_indices,
        num_seqs,
        output,
        scale,
    ) -> None:
        raw(
            _pointer(mixed_qkv, BFloat16),
            _pointer(a, BFloat16),
            _pointer(b, BFloat16),
            _pointer(A_log, a_log_type),
            _pointer(dt_bias, dt_bias_type),
            _pointer(recurrent_state, state_type),
            _pointer(query_start_loc, Int32),
            _pointer(num_accepted_tokens, Int32),
            _pointer(state_indices, index_type),
            _pointer(num_seqs, Int32),
            _pointer(output, BFloat16),
            int(recurrent_state.stride(0)),
            int(mixed_qkv.stride(0)),
            int(a.stride(0)),
            int(b.stride(0)),
            int(output.stride(0)),
            int(state_indices.stride(0)),
            int(state_indices.stride(1)),
            float(scale),
            current_cuda_stream(),
        )

    attach_programs(launch, raw)
    _KERNEL_CACHE[key] = launch
    return key, launch


def precompile_packed_recurrent_qwen(binding: Binding) -> None:
    """Compile the binding specialization without mutating runtime tensors."""
    with torch.cuda.device(binding.output.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CuTe GDN compilation is forbidden during CUDA capture")
        _compile(binding)


def run_packed_recurrent_qwen(
    binding: Binding,
    *,
    scale: float | None = None,
) -> None:
    """Launch the Qwen recurrent stage without the output norm.

    A normal-stream launch is required before capture so both compilation and
    CUDA module loading have completed. This function has no fallback path.
    """
    caps = binding._state.caps
    scale_value = caps.key_head_dim**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale_value) or scale_value <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale_value}")
    with torch.cuda.device(binding.output.device):
        key = _binding_key(binding)
        capturing = torch.cuda.is_current_stream_capturing()
        launch = _KERNEL_CACHE.get(key)
        if capturing and (launch is None or key not in _WARMED):
            raise RuntimeError(
                "CuTe GDN recurrent must be compiled and warm-run before capture"
            )
        if launch is None:
            key, launch = _compile(binding)
        launch(
            binding.mixed_qkv,
            binding.a,
            binding.b,
            binding.A_log,
            binding.dt_bias,
            binding.recurrent_state,
            binding.query_start_loc,
            binding.num_accepted_tokens,
            binding.state_indices,
            binding.num_seqs,
            binding.output,
            scale_value,
        )
        if not capturing:
            _WARMED.add(key)


def _norm_tensor_key(
    *,
    device_index: int | None,
    max_tokens: int,
    value_heads: int,
    gate_activation: str,
    norm_weight_dtype: torch.dtype,
    norm_fp32: bool,
    use_pdl: bool,
) -> tuple[object, ...]:
    return (
        device_index,
        int(max_tokens),
        int(value_heads),
        gate_activation,
        norm_weight_dtype,
        bool(norm_fp32),
        bool(use_pdl),
    )


def _norm_key(
    binding: Binding, *, norm_fp32: bool, use_pdl: bool = False
) -> tuple[object, ...]:
    caps = binding._state.caps
    return _norm_tensor_key(
        device_index=binding.output.device.index,
        max_tokens=caps.max_tokens,
        value_heads=caps.value_heads,
        gate_activation=caps.gate_activation,
        norm_weight_dtype=binding.norm_weight.dtype,
        norm_fp32=norm_fp32,
        use_pdl=use_pdl,
    )


def _compile_norm_tensors(
    *,
    device_index: int | None,
    max_tokens: int,
    value_heads: int,
    gate_activation: str,
    norm_weight_dtype: torch.dtype,
    norm_fp32: bool,
    use_pdl: bool,
) -> tuple[tuple[object, ...], Callable[..., None]]:
    key = _norm_tensor_key(
        device_index=device_index,
        max_tokens=max_tokens,
        value_heads=value_heads,
        gate_activation=gate_activation,
        norm_weight_dtype=norm_weight_dtype,
        norm_fp32=norm_fp32,
        use_pdl=use_pdl,
    )
    cached = _NORM_TENSOR_CACHE.get(key)
    if cached is not None:
        return key, cached
    norm_weight_type = _numeric_type(norm_weight_dtype)
    kernel = _GatedRmsNormKernel(
        max_tokens=max_tokens,
        value_heads=value_heads,
        sigmoid_gate=gate_activation == "sigmoid",
        norm_weight_type=norm_weight_type,
        norm_fp32=norm_fp32,
        use_pdl=use_pdl,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    raw = b12x_compile(
        kernel,
        _fake_pointer(BFloat16),
        _fake_pointer(BFloat16),
        _fake_pointer(norm_weight_type),
        _fake_pointer(Int32),
        Int32(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Int64(1),
        Float32(1.0e-6),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "sequence.gdn_decode.gated_rmsnorm", 3, key[1:]
        ),
    )

    def launch(output, z, norm_weight, num_tokens, eps: float) -> None:
        # b12x_compile eagerly compiles and loads the CuTe cubin during
        # preparation prior to graph capture. Validate inner-dim contiguity
        # and shape parity defensively for any direct caller.
        if output.shape != z.shape:
            raise ValueError(
                f"GDN gated RMSNorm requires output and z shapes to match, got {output.shape} vs {z.shape}"
            )
        if output.stride(-1) != 1 or z.stride(-1) != 1 or norm_weight.stride(0) != 1:
            raise ValueError(
                "GDN gated RMSNorm requires unit inner stride for output, z, and norm_weight"
            )
        if output.shape[0] == 0:
            return
        raw(
            _pointer(output, BFloat16),
            _pointer(z, BFloat16),
            _pointer(norm_weight, norm_weight_type),
            _pointer(num_tokens, Int32),
            int(output.shape[0]),
            int(output.stride(0)),
            int(output.stride(1)),
            int(z.stride(0)),
            int(z.stride(1)),
            float(eps),
            current_cuda_stream(),
        )

    attach_programs(launch, raw)
    _NORM_TENSOR_CACHE[key] = launch
    return key, launch


def _compile_norm(
    binding: Binding, *, norm_fp32: bool, use_pdl: bool = False
) -> tuple[tuple[object, ...], Callable[[Binding, float], None]]:
    pdl = bool(use_pdl)
    key = _norm_key(binding, norm_fp32=norm_fp32, use_pdl=pdl)
    cached = _NORM_CACHE.get(key)
    if cached is not None:
        return key, cached
    caps = binding._state.caps
    _, tensor_launch = _compile_norm_tensors(
        device_index=binding.output.device.index,
        max_tokens=caps.max_tokens,
        value_heads=caps.value_heads,
        gate_activation=caps.gate_activation,
        norm_weight_dtype=binding.norm_weight.dtype,
        norm_fp32=norm_fp32,
        use_pdl=pdl,
    )

    def launch(active_binding: Binding, eps: float) -> None:
        if _norm_key(active_binding, norm_fp32=norm_fp32, use_pdl=pdl) != key:
            raise ValueError("compiled CuTe GDN RMSNorm does not match the binding")
        tensor_launch(
            active_binding.output,
            active_binding.z,
            active_binding.norm_weight,
            active_binding.num_tokens,
            eps,
        )

    attach_programs(launch, tensor_launch)
    _NORM_CACHE[key] = launch
    return key, launch


def run_gated_rmsnorm(binding: Binding, *, eps: float, norm_fp32: bool = False) -> None:
    """Apply the graph-safe gated RMSNorm to the bound output rows."""
    with torch.cuda.device(binding.output.device):
        key = _norm_key(binding, norm_fp32=norm_fp32)
        capturing = torch.cuda.is_current_stream_capturing()
        launch = _NORM_CACHE.get(key)
        if capturing and (launch is None or key not in _NORM_WARMED):
            raise RuntimeError(
                "CuTe GDN RMSNorm must be compiled and warm-run before capture"
            )
        if launch is None:
            key, launch = _compile_norm(binding, norm_fp32=norm_fp32)
        launch(binding, eps)
        if not capturing:
            _NORM_WARMED.add(key)


def clear_packed_recurrent_qwen_cache() -> None:
    """Clear process-local launcher state for focused tests."""
    _KERNEL_CACHE.clear()
    _WARMED.clear()
    _NORM_CACHE.clear()
    _NORM_WARMED.clear()
    _NORM_TENSOR_CACHE.clear()


__all__ = [
    "clear_packed_recurrent_qwen_cache",
    "precompile_packed_recurrent_qwen",
    "run_gated_rmsnorm",
    "run_packed_recurrent_qwen",
]
