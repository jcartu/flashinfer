"""Native projected CSA pair pooling, BF16-rounding and ordinary RMSNorm.

Math follows DeepSeek-V4.1-Flash inference/model.py:429-485 (snapshot
fb2764a5cf321eaa5070ca8f9e892818f477c16d). This is not the vLLM V4 C4
(overlap/APE) or C128 (paged ring-state) compressor: those fuse RoPE/cache
packing, whereas CSA2 must expose the unrotated BF16 latent for indexer K.
Reduction and pointer/compiler handling reuse b12x helpers.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.math import fabs_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    st_global_u64,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import block_reduce, warp_reduce
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_small_grid_pdl_enabled
from b12x._lib.utils.pointers import make_ptr


def _add(a, b):
    return a + b


class _Compress:
    def __init__(
        self,
        ratio: int,
        max_tokens: int,
        max_requests: int,
        max_states: int,
        *,
        use_pdl: bool = False,
    ):
        self.ratio = ratio
        self.max_tokens = max_tokens
        self.max_requests = max_requests
        self.max_states = max_states
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        values: cute.Pointer,
        gates: cute.Pointer,
        weight: cute.Pointer,
        starts: cute.Pointer,
        positions: cute.Pointer,
        state_ids: cute.Pointer,
        slots: cute.Pointer,
        counts: cute.Pointer,
        pending_values: cute.Pointer,
        pending_gates: cute.Pointer,
        pending_position: cute.Pointer,
        out: cute.Pointer,
        emitted: cute.Pointer,
        emitted_slots: cute.Pointer,
        val_row_stride: Int32,
        gate_row_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            values,
            gates,
            weight,
            starts,
            positions,
            state_ids,
            slots,
            counts,
            pending_values,
            pending_gates,
            pending_position,
            out,
            emitted,
            emitted_slots,
            val_row_stride,
            gate_row_stride,
        ).launch(
            grid=(self.max_tokens, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        if cutlass.const_expr(self.ratio == 2):
            # A launch boundary is required: the first token of a request may
            # read its old carry while its last token prepares the next carry.
            self.commit(
                values,
                gates,
                starts,
                positions,
                state_ids,
                counts,
                pending_values,
                pending_gates,
                pending_position,
                val_row_stride,
                gate_row_stride,
            ).launch(
                grid=(self.max_requests, 1, 1),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        values: cute.Pointer,
        gates: cute.Pointer,
        weight: cute.Pointer,
        starts: cute.Pointer,
        positions: cute.Pointer,
        state_ids: cute.Pointer,
        slots: cute.Pointer,
        counts: cute.Pointer,
        pending_values: cute.Pointer,
        pending_gates: cute.Pointer,
        pending_position: cute.Pointer,
        out: cute.Pointer,
        emitted: cute.Pointer,
        emitted_slots: cute.Pointer,
        val_row_stride: Int32,
        gate_row_stride: Int32,
    ):
        token, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        valid = Boolean(False)
        use_pending = Boolean(False)
        state_id = Int64(0)
        first = Int32(0)
        position = Int64(-1)
        nt = Int32(counts[0])
        nr = Int32(counts[1])
        if nt >= 0 and nt <= self.max_tokens and nr > 0 and nr <= self.max_requests:
            if token < nt:
                # upper_bound handles empty request rows without selecting one.
                low = Int32(0)
                high = nr
                while low < high:
                    mid = low + (high - low) // 2
                    if Int32(starts[mid + 1]) <= token:
                        low = mid + 1
                    else:
                        high = mid
                if low < nr:
                    first = Int32(starts[low])
                    end = Int32(starts[low + 1])
                    state_id = Int64(state_ids[low])
                    start_position = Int64(positions[low])
                    if first >= 0 and first <= token and end <= nt and token < end:
                        span = Int64(end - first - 1)
                        if (
                            state_id >= 0
                            and state_id < Int64(self.max_states)
                            and start_position >= 0
                            and start_position <= Int64(9223372036854775807) - span
                        ):
                            position = start_position + Int64(token - first)
                            valid = Boolean(True)
        if cutlass.const_expr(self.ratio == 2):
            valid = valid and position % Int64(2) == Int64(1)
            if valid and token == first:
                use_pending = Boolean(True)
                valid = Int64(pending_position[state_id]) == position - Int64(1)

        allocator = cutlass.utils.SmemAllocator()
        reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((1, 4)), byte_alignment=16
        )
        sq_buf = allocator.allocate_tensor(
            Float32, cute.make_layout((512,)), byte_alignment=16
        )
        if not valid:
            out_addr = Int64(out.toint())
            if (out_addr & Int64(15)) == Int64(0):
                if tid < Int32(64):
                    st_global_v4_u32(
                        out_addr + Int64(token) * Int64(1024) + Int64(tid) * Int64(16),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                        Uint32(0),
                    )
            else:
                for item in cutlass.range_constexpr(4):
                    out[Int64(token) * Int64(512) + Int64(tid + item * 128)] = BFloat16(
                        0.0
                    )
            if tid == 0:
                emitted[token] = Boolean(False)
                emitted_slots[token] = Int64(-1)
        else:
            rounded = cute.make_rmem_tensor((4,), Float32)
            square_sum = Float32(0.0)
            val_addr = Int64(values.toint())
            gate_addr = Int64(gates.toint())
            pv_addr = Int64(pending_values.toint())
            pg_addr = Int64(pending_gates.toint())
            w_addr = Int64(weight.toint())
            out_addr = Int64(out.toint())
            val_stride = Int64(val_row_stride)
            gate_stride = Int64(gate_row_stride)
            val_stride_b = val_stride * Int64(4)
            gate_stride_b = gate_stride * Int64(4)
            vec_ok = cutlass.const_expr(self.ratio == 2) and (
                (
                    val_addr
                    | gate_addr
                    | val_stride_b
                    | gate_stride_b
                    | pv_addr
                    | pg_addr
                    | w_addr
                    | out_addr
                )
                & Int64(15)
            ) == Int64(0)
            if vec_ok:
                tid_off_b = Int64(tid) * Int64(16)
                val_row_off_b = Int64(token) * val_stride_b + tid_off_b
                gate_row_off_b = Int64(token) * gate_stride_b + tid_off_b
                if cutlass.const_expr(self.use_pdl):
                    v1_0, v1_1, v1_2, v1_3 = ld_global_v4_u32(val_addr + val_row_off_b)
                    g1_0, g1_1, g1_2, g1_3 = ld_global_v4_u32(
                        gate_addr + gate_row_off_b
                    )
                else:
                    v1_0, v1_1, v1_2, v1_3 = ld_global_nc_v4_u32(
                        val_addr + val_row_off_b
                    )
                    g1_0, g1_1, g1_2, g1_3 = ld_global_nc_v4_u32(
                        gate_addr + gate_row_off_b
                    )
                v0_0 = Uint32(0)
                v0_1 = Uint32(0)
                v0_2 = Uint32(0)
                v0_3 = Uint32(0)
                g0_0 = Uint32(0)
                g0_1 = Uint32(0)
                g0_2 = Uint32(0)
                g0_3 = Uint32(0)
                if use_pending:
                    old_off_b = state_id * Int64(2048) + tid_off_b
                    if cutlass.const_expr(self.use_pdl):
                        v0_0, v0_1, v0_2, v0_3 = ld_global_v4_u32(pv_addr + old_off_b)
                        g0_0, g0_1, g0_2, g0_3 = ld_global_v4_u32(pg_addr + old_off_b)
                    else:
                        v0_0, v0_1, v0_2, v0_3 = ld_global_nc_v4_u32(
                            pv_addr + old_off_b
                        )
                        g0_0, g0_1, g0_2, g0_3 = ld_global_nc_v4_u32(
                            pg_addr + old_off_b
                        )
                else:
                    if cutlass.const_expr(self.use_pdl):
                        v0_0, v0_1, v0_2, v0_3 = ld_global_v4_u32(
                            val_addr + val_row_off_b - val_stride_b
                        )
                        g0_0, g0_1, g0_2, g0_3 = ld_global_v4_u32(
                            gate_addr + gate_row_off_b - gate_stride_b
                        )
                    else:
                        v0_0, v0_1, v0_2, v0_3 = ld_global_nc_v4_u32(
                            val_addr + val_row_off_b - val_stride_b
                        )
                        g0_0, g0_1, g0_2, g0_3 = ld_global_nc_v4_u32(
                            gate_addr + gate_row_off_b - gate_stride_b
                        )
                for item in cutlass.range_constexpr(4):
                    if cutlass.const_expr(item == 0):
                        val1, gt1, val0, gt0 = (
                            u32_as_f32(v1_0),
                            u32_as_f32(g1_0),
                            u32_as_f32(v0_0),
                            u32_as_f32(g0_0),
                        )
                    elif cutlass.const_expr(item == 1):
                        val1, gt1, val0, gt0 = (
                            u32_as_f32(v1_1),
                            u32_as_f32(g1_1),
                            u32_as_f32(v0_1),
                            u32_as_f32(g0_1),
                        )
                    elif cutlass.const_expr(item == 2):
                        val1, gt1, val0, gt0 = (
                            u32_as_f32(v1_2),
                            u32_as_f32(g1_2),
                            u32_as_f32(v0_2),
                            u32_as_f32(g0_2),
                        )
                    else:
                        val1, gt1, val0, gt0 = (
                            u32_as_f32(v1_3),
                            u32_as_f32(g1_3),
                            u32_as_f32(v0_3),
                            u32_as_f32(g0_3),
                        )
                    e_small = cute.math.exp(
                        Float32(0.0) - fabs_f32(gt0 - gt1), fastmath=True
                    )
                    inv_denom = rcp_approx_ftz(Float32(1.0) + e_small)
                    w_small = e_small * inv_denom
                    w0 = w_small
                    w1 = inv_denom
                    if gt0 >= gt1:
                        w0 = inv_denom
                        w1 = w_small
                    val = Float32(BFloat16(val0 * w0 + val1 * w1))
                    rounded[item] = val
                    sq_buf[Int32(tid * 4 + item)] = val * val
                cute.arch.sync_threads()
                for item in cutlass.range_constexpr(4):
                    square_sum += Float32(sq_buf[Int32(tid + item * 128)])
                total = block_reduce(
                    warp_reduce(square_sum, _add), _add, reduction, Float32(0.0)
                )
                inverse = cute.math.rsqrt(
                    total / Float32(512.0) + Float32(1e-20), fastmath=True
                )
                if cutlass.const_expr(self.use_pdl):
                    w0, w1, w2, w3 = ld_global_v4_u32(w_addr + Int64(tid) * Int64(16))
                else:
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(
                        w_addr + Int64(tid) * Int64(16)
                    )
                n0 = rounded[0] * inverse * u32_as_f32(w0)
                n1 = rounded[1] * inverse * u32_as_f32(w1)
                n2 = rounded[2] * inverse * u32_as_f32(w2)
                n3 = rounded[3] * inverse * u32_as_f32(w3)
                p01 = pack_f32x2_to_bf16x2(n0, n1)
                p23 = pack_f32x2_to_bf16x2(n2, n3)
                packed64 = Uint64(p01) | (Uint64(p23) << Uint64(32))
                st_global_u64(
                    out_addr + Int64(token) * Int64(1024) + Int64(tid) * Int64(8),
                    packed64,
                )
            else:
                for item in cutlass.range_constexpr(4):
                    col = Int64(tid + item * 128)
                    val_offset = Int64(token) * val_stride + col
                    value = Float32(values[val_offset])
                    if cutlass.const_expr(self.ratio == 2):
                        gate_offset = Int64(token) * gate_stride + col
                        gate1 = Float32(gates[gate_offset])
                        value0 = Float32(0.0)
                        gate0 = Float32(0.0)
                        if use_pending:
                            old_offset = state_id * Int64(512) + col
                            value0 = Float32(pending_values[old_offset])
                            gate0 = Float32(pending_gates[old_offset])
                        else:
                            value0 = Float32(values[val_offset - val_stride])
                            gate0 = Float32(gates[gate_offset - gate_stride])
                        e_small = cute.math.exp(
                            Float32(0.0) - fabs_f32(gate0 - gate1), fastmath=True
                        )
                        inv_denom = rcp_approx_ftz(Float32(1.0) + e_small)
                        w_small = e_small * inv_denom
                        w0 = w_small
                        w1 = inv_denom
                        if gate0 >= gate1:
                            w0 = inv_denom
                            w1 = w_small
                        value = value0 * w0 + value * w1
                    # The reference rounds the pooled vector BEFORE computing RMS.
                    value = Float32(BFloat16(value))
                    rounded[item] = value
                    square_sum += value * value
                total = block_reduce(
                    warp_reduce(square_sum, _add), _add, reduction, Float32(0.0)
                )
                inverse = cute.math.rsqrt(
                    total / Float32(512.0) + Float32(1e-20), fastmath=True
                )
                for item in cutlass.range_constexpr(4):
                    col = Int64(tid + item * 128)
                    normalized = rounded[item] * inverse * Float32(weight[col])
                    out[Int64(token) * Int64(512) + col] = BFloat16(normalized)
            if tid == 0:
                emitted[token] = Boolean(True)
                emitted_slots[token] = Int64(slots[token])
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def commit(
        self,
        values: cute.Pointer,
        gates: cute.Pointer,
        starts: cute.Pointer,
        positions: cute.Pointer,
        state_ids: cute.Pointer,
        counts: cute.Pointer,
        pending_values: cute.Pointer,
        pending_gates: cute.Pointer,
        pending_position: cute.Pointer,
        val_row_stride: Int32,
        gate_row_stride: Int32,
    ):
        request, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        nt = Int32(counts[0])
        nr = Int32(counts[1])
        if nr > 0 and nr <= self.max_requests and nt >= 0 and nt <= self.max_tokens:
            if request < nr:
                first = Int32(starts[request])
                end = Int32(starts[request + 1])
                sid = Int64(state_ids[request])
                start_position = Int64(positions[request])
                if first >= 0 and end > first and end <= nt:
                    span = Int64(end - first - 1)
                    if (
                        sid >= 0
                        and sid < Int64(self.max_states)
                        and start_position >= 0
                        and start_position <= Int64(9223372036854775807) - span
                    ):
                        last_position = start_position + span
                        tag = Int64(-1)
                        if last_position % Int64(2) == 0:
                            tag = last_position
                            val_stride = Int64(val_row_stride)
                            gate_stride = Int64(gate_row_stride)
                            val_addr = Int64(values.toint())
                            gate_addr = Int64(gates.toint())
                            pv_addr = Int64(pending_values.toint())
                            pg_addr = Int64(pending_gates.toint())
                            val_stride_b = val_stride * Int64(4)
                            gate_stride_b = gate_stride * Int64(4)
                            vec_ok = (
                                (
                                    val_addr
                                    | gate_addr
                                    | pv_addr
                                    | pg_addr
                                    | val_stride_b
                                    | gate_stride_b
                                )
                                & Int64(15)
                            ) == Int64(0)
                            if vec_ok:
                                tid_off_b = Int64(tid) * Int64(16)
                                src_row = Int64(end - 1)
                                if cutlass.const_expr(self.use_pdl):
                                    v0, v1, v2, v3 = ld_global_v4_u32(
                                        val_addr + src_row * val_stride_b + tid_off_b
                                    )
                                    g0, g1, g2, g3 = ld_global_v4_u32(
                                        gate_addr + src_row * gate_stride_b + tid_off_b
                                    )
                                else:
                                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                        val_addr + src_row * val_stride_b + tid_off_b
                                    )
                                    g0, g1, g2, g3 = ld_global_nc_v4_u32(
                                        gate_addr + src_row * gate_stride_b + tid_off_b
                                    )
                                dst_off_b = sid * Int64(2048) + tid_off_b
                                st_global_v4_u32(pv_addr + dst_off_b, v0, v1, v2, v3)
                                st_global_v4_u32(pg_addr + dst_off_b, g0, g1, g2, g3)
                            else:
                                for item in cutlass.range_constexpr(4):
                                    col = Int64(tid + item * 128)
                                    val_src = Int64(end - 1) * val_stride + col
                                    gate_src = Int64(end - 1) * gate_stride + col
                                    dst = sid * Int64(512) + col
                                    pending_values[dst] = values[val_src]
                                    pending_gates[dst] = gates[gate_src]
                        if tid == 0:
                            pending_position[sid] = tag
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


_DTYPES = (
    Float32,
    Float32,
    Float32,
    Int32,
    Int64,
    Int64,
    Int64,
    Int32,
    Float32,
    Float32,
    Int64,
    BFloat16,
    Boolean,
    Int64,
)


def pointers(tensors):
    dtypes = {
        torch.float32: Float32,
        torch.bfloat16: BFloat16,
        torch.int32: Int32,
        torch.int64: Int64,
        torch.bool: Boolean,
    }
    return tuple(
        make_ptr(
            dtypes[t.dtype],
            t.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=t.element_size(),
        )
        for t in tensors
    )


class _CompressNoCommit(_Compress):
    """Ratio-2 CSA compressor launcher executing Compress::kernel without Compress::commit."""

    @cute.jit
    def __call__(
        self,
        values: cute.Pointer,
        gates: cute.Pointer,
        weight: cute.Pointer,
        starts: cute.Pointer,
        positions: cute.Pointer,
        state_ids: cute.Pointer,
        slots: cute.Pointer,
        counts: cute.Pointer,
        pending_values: cute.Pointer,
        pending_gates: cute.Pointer,
        pending_position: cute.Pointer,
        out: cute.Pointer,
        emitted: cute.Pointer,
        emitted_slots: cute.Pointer,
        val_row_stride: Int32,
        gate_row_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            values,
            gates,
            weight,
            starts,
            positions,
            state_ids,
            slots,
            counts,
            pending_values,
            pending_gates,
            pending_position,
            out,
            emitted,
            emitted_slots,
            val_row_stride,
            gate_row_stride,
        ).launch(
            grid=(self.max_tokens, 1, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


class _CompiledCompressPair:
    """Carries both full (kernel+commit) and kernel-only (no-commit) compiled programs."""

    def __init__(self, full, no_commit):
        from b12x._lib.compile_plan import program_keys

        self.full = full
        self.no_commit = no_commit
        self.__b12x_dependencies__ = (full, no_commit)
        self.__b12x_programs__ = program_keys(self.__b12x_dependencies__)

    def resolve(self) -> None:
        from b12x._lib.compile_plan import DeferredCuTeKernel, load_programs

        load_programs(self)
        if isinstance(self.full, DeferredCuTeKernel):
            self.full = self.full._load()
        if isinstance(self.no_commit, DeferredCuTeKernel):
            self.no_commit = self.no_commit._load()
        self.__b12x_dependencies__ = (self.full, self.no_commit)

    def __call__(self, *args, **kwargs):
        return run_compiled(self.full, args)


def _compress_pdl_key(ratio, max_tokens, max_requests, max_states, device_index):
    del ratio, max_requests, max_states
    return (sm120_small_grid_pdl_enabled(device_index, num_tokens=max_tokens),)


@program_cache(context_key=_compress_pdl_key)
def _compile_compress_no_commit(
    ratio, max_tokens, max_requests, max_states, device_index
):
    use_pdl = sm120_small_grid_pdl_enabled(device_index, num_tokens=max_tokens)
    key = (ratio, max_tokens, max_requests, max_states, int(use_pdl))
    entry = _CompressNoCommit(
        ratio, max_tokens, max_requests, max_states, use_pdl=use_pdl
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=entry, cache_key=("no_commit", *key)
    )
    types = list(_DTYPES)
    if ratio == 1:
        types[0] = BFloat16
    fake = tuple(
        make_ptr(
            dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8)
        )
        for dtype in types
    )
    with torch.cuda.device(device_index):
        return compile_cute(
            entry,
            *fake,
            Int32(512),
            Int32(512),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.mla_compress.cute_no_commit", 4, key
            ),
        )


@program_cache(context_key=_compress_pdl_key)
def compile_compress(ratio, max_tokens, max_requests, max_states, device_index):
    use_pdl = sm120_small_grid_pdl_enabled(device_index, num_tokens=max_tokens)
    key = (ratio, max_tokens, max_requests, max_states, int(use_pdl))
    entry = _Compress(ratio, max_tokens, max_requests, max_states, use_pdl=use_pdl)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
    types = list(_DTYPES)
    if ratio == 1:
        types[0] = BFloat16
    fake = tuple(
        make_ptr(
            dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8)
        )
        for dtype in types
    )
    with torch.cuda.device(device_index):
        full = compile_cute(
            entry,
            *fake,
            Int32(512),
            Int32(512),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "attention.mla_compress.cute", 5, key
            ),
        )
    if ratio != 2:
        return full
    no_commit = _compile_compress_no_commit(
        ratio, max_tokens, max_requests, max_states, device_index
    )
    return _CompiledCompressPair(full, no_commit)


def launch(binding):
    with torch.cuda.device(binding._state.caps.device):
        run_compiled(
            binding._state.compiled,
            (
                *binding._pointers,
                Int32(binding.val_row_stride),
                Int32(binding.gate_row_stride),
                current_cuda_stream(),
            ),
        )
