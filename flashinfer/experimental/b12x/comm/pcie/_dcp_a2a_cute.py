"""CuTe DSL kernels for the PCIe DCP attention exchange."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from b12x._lib.compile_plan import attach_programs
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_cg_v4_u32,
    ld_global_v4_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from ._dcp_cute_common import (
    _FLAG_STRIDE,
    _load_acquire_sys_u32,
    _load_relaxed_sys_u32,
    _membar_sys,
    _store_relaxed_sys_u32,
    _threadfence_sys,
    block_pair_barrier,
)
from ._cute_intrinsics import (
    float_order_key,
    graph_epoch_arrive_serialized,
    redux_max_u32,
    ld_generic_f32,
    ld_relaxed_gpu_u32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    sync_threads_after_u32,
    unpack_bf16x2,
    unpack_f16x2,
)


_MAX_BLOCKS = 64
_MAX_RANKS = 16
_SLOT_ALIGNMENT = 256
_SELF_COUNTER_WORDS = _MAX_BLOCKS * _MAX_RANKS
# The barrier consumes only word zero of each 32-word flag record. Keep the
# graph epoch in its first two padding words so the native signal layout and
# slab capacity remain unchanged.
_GRAPH_EPOCH_INDEX = _SELF_COUNTER_WORDS + 1
_GRAPH_ARRIVED_INDEX = _SELF_COUNTER_WORDS + 2

_PREPARED_LSE_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_GATHER_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_PAIR_LAUNCHERS: set[tuple[object, ...]] = set()
_PREPARED_KIMI_TOPK_LAUNCHERS: set[int] = set()


@cute.jit
def _copy_16b(source: cute.Pointer, destination: cute.Pointer) -> None:
    values = ld_global_v4_u32(source.toint())
    st_global_v4_u32(destination.toint(), *values)


@dsl_user_op
def _ld_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _subset_pair_barrier(
    signals,
    self_signal: cute.Pointer,
    rank: int,
    peers: tuple[int, ...],
    max_blocks: int,
) -> None:
    """Per-block double-buffered barrier over a fixed rank subset (single-leader fence + acquire)."""
    cute.arch.sync_threads()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    remote_peers = tuple(p for p in peers if p != rank)
    if Int32(tidx) == Int32(0):
        _threadfence_sys()
        for i in cutlass.range_constexpr(len(remote_peers)):
            peer = remote_peers[i]
            self_index = Int64(bidx) * Int64(_MAX_RANKS) + Int64(peer)
            self_ptr = self_signal + self_index
            value = Uint32(cute.arch.load(self_ptr, Uint32)) + Uint32(1)
            cute.arch.store(self_ptr, value)
            slot = Int64(value % Uint32(2))
            common_index = Int64(max_blocks * _MAX_RANKS) + (
                (slot * Int64(max_blocks) + Int64(bidx))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            peer_index = common_index + Int64(rank * _FLAG_STRIDE)
            _store_relaxed_sys_u32(signals[peer] + peer_index, value)
        for i in cutlass.range_constexpr(len(remote_peers)):
            peer = remote_peers[i]
            self_index = Int64(bidx) * Int64(_MAX_RANKS) + Int64(peer)
            value = Uint32(cute.arch.load(self_signal + self_index, Uint32))
            slot = Int64(value % Uint32(2))
            common_index = Int64(max_blocks * _MAX_RANKS) + (
                (slot * Int64(max_blocks) + Int64(bidx))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            mine_index = common_index + Int64(peer * _FLAG_STRIDE)
            observed = _load_acquire_sys_u32(self_signal + mine_index)
            while observed != value:
                observed = _load_acquire_sys_u32(self_signal + mine_index)
    cute.arch.sync_threads()


@cute.jit
def _pair_signal_arrive(
    signals, self_signal: cute.Pointer, rank: int, partner: int, max_blocks: int
) -> Uint32:
    """Post per-block arrival to one cross-switch partner without waiting yet."""
    cute.arch.sync_threads()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    value = Uint32(0)
    if Int32(tidx) == Int32(0):
        _threadfence_sys()
        self_index = Int64(bidx) * Int64(_MAX_RANKS) + Int64(partner)
        self_ptr = self_signal + self_index
        value = Uint32(cute.arch.load(self_ptr, Uint32)) + Uint32(1)
        cute.arch.store(self_ptr, value)
        slot = Int64(value % Uint32(2))
        common_index = Int64(max_blocks * _MAX_RANKS) + (
            (slot * Int64(max_blocks) + Int64(bidx)) * Int64(_MAX_RANKS * _FLAG_STRIDE)
        )
        peer_index = common_index + Int64(rank * _FLAG_STRIDE)
        _store_relaxed_sys_u32(signals[partner] + peer_index, value)
    return value


@cute.jit
def _pair_signal_wait(
    self_signal: cute.Pointer, partner: int, value: Uint32, max_blocks: int
) -> None:
    """Complete the cross-switch pair barrier started by ``_pair_signal_arrive``."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if Int32(tidx) == Int32(0):
        slot = Int64(value % Uint32(2))
        common_index = Int64(max_blocks * _MAX_RANKS) + (
            (slot * Int64(max_blocks) + Int64(bidx)) * Int64(_MAX_RANKS * _FLAG_STRIDE)
        )
        mine_index = common_index + Int64(partner * _FLAG_STRIDE)
        observed = _load_acquire_sys_u32(self_signal + mine_index)
        while observed != value:
            observed = _load_acquire_sys_u32(self_signal + mine_index)
    cute.arch.sync_threads()


@dsl_user_op
def _select_if_eq_u32(
    lhs: Uint32,
    rhs: Uint32,
    on_equal: Uint32,
    otherwise: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """``lhs == rhs ? on_equal : otherwise`` as one predicated select."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(lhs).ir_value(loc=loc, ip=ip),
                Uint32(rhs).ir_value(loc=loc, ip=ip),
                Uint32(on_equal).ir_value(loc=loc, ip=ip),
                Uint32(otherwise).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.u32 p, $1, $2; selp.b32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _select_if_eq_u64(
    lhs: cutlass.Uint64,
    rhs: cutlass.Uint64,
    on_equal: cutlass.Uint64,
    otherwise: cutlass.Uint64,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint64:
    """``lhs == rhs ? on_equal : otherwise`` as one predicated select.

    A Python ``if`` on a runtime condition becomes a branch region. The top-16
    rounds update a register-held key array, so a divergent branch can spill the
    array to local memory. A ternary chain emits straight-line predicated code
    and lets ptxas fold repeated ``setp`` operations.
    """

    return cutlass.Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                cutlass.Uint64(lhs).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(rhs).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(on_equal).ir_value(loc=loc, ip=ip),
                cutlass.Uint64(otherwise).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.u64 p, $1, $2; selp.b64 $0, $3, $4, p; }",
            "=l,l,l,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _copy_16b_addr(source: Int64, destination: Int64) -> None:
    """Copy 16B between two byte addresses already resolved by the caller.

    The gather loops pick their source rank at runtime.  Selecting the address
    first and issuing one copy keeps a single load in flight per thread; cloning
    the copy once per peer inside a constexpr chain makes a warp that straddles
    two source ranks issue its loads in two serialised batches.
    """
    values = ld_global_v4_u32(source)
    st_global_v4_u32(destination, *values)


@dsl_user_op
def _fma_rn_f32(
    a: Float32,
    b: Float32,
    c: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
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


@dsl_user_op
def _ld_generic_v4_u32(
    address: Int64,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load one 16-byte payload through a generic/UVA address."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [index], loc=loc, ip=ip))
        for index in range(4)
    )


@dsl_user_op
def _add_u64_opaque(
    base: Int64,
    offset: Int64,
    *,
    loc=None,
    ip=None,
) -> Int64:
    """Add a payload offset without CSE into the LSE-address calculation."""

    return Int64(
        llvm.inline_asm(
            T.i64(),
            [
                Int64(base).ir_value(loc=loc, ip=ip),
                Int64(offset).ir_value(loc=loc, ip=ip),
            ],
            "add.u64 $0, $1, $2;",
            "=l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


_KIMI_NEG_INF = float("-inf")


@cute.jit
def _kimi_pack_key(score: Float32, expert: Int32) -> cutlass.Uint64:
    """Pack (score, expert) so that a plain integer max picks the winner.

    The expert index goes in complemented, so a tie on score resolves to the
    lower index -- the same order the native reference produces, without a
    second comparison at every step.
    """
    return (cutlass.Uint64(float_order_key(score)) << cutlass.Uint64(32)) | (
        cutlass.Uint64(0xFFFF) - cutlass.Uint64(expert)
    )


@cute.jit
def _kimi_key_expert(key: cutlass.Uint64) -> Int32:
    return Int32(cutlass.Uint64(0xFFFF) - (key & cutlass.Uint64(0xFFFF)))


@cute.jit
def _kimi_warp_max_key(key: cutlass.Uint64) -> cutlass.Uint64:
    """Warp-wide max of a 64-bit key in two instructions.

    Reduces the high words, then only the low words of the lanes that tied on
    the high word, which is cheaper than carrying a 64-bit value through a
    shuffle chain.
    """
    hi = cutlass.Uint32(key >> cutlass.Uint64(32))
    lo = cutlass.Uint32(key & cutlass.Uint64(0xFFFFFFFF))
    max_hi = redux_max_u32(hi)
    contribution = _select_if_eq_u32(hi, max_hi, lo, Uint32(0))
    max_lo = redux_max_u32(contribution)
    return (cutlass.Uint64(max_hi) << cutlass.Uint64(32)) | cutlass.Uint64(max_lo)


def _kimi_sort_desc(keys, count: int) -> None:
    """Descending bitonic sort over a compile-time number of packed keys.

    Every index is a Python constant, so the whole network unrolls and the
    per-round selection can just read ``keys[0]``.
    """
    width = 2
    while width <= count:
        stride = width // 2
        while stride > 0:
            for index in range(count):
                peer = index ^ stride
                if peer <= index:
                    continue
                descending = (index & width) == 0
                lower = keys[index]
                upper = keys[peer]
                if descending:
                    keys[index] = cutlass.max(lower, upper)
                    keys[peer] = cutlass.min(lower, upper)
                else:
                    keys[index] = cutlass.min(lower, upper)
                    keys[peer] = cutlass.max(lower, upper)
            stride //= 2
        width *= 2


class _DCPA2ABase:
    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int,
        device_slot_selection: bool,
    ) -> None:
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._threads = int(threads)
        self._warps_per_block = self._threads // 32
        self._device_slot_selection = bool(device_slot_selection)

    @cute.jit
    def _staging_words(self, pointer: cute.Pointer) -> cute.Pointer:
        return cute.recast_ptr(pointer.align(16), dtype=Uint32)

    @cute.jit
    def _staging_lse(
        self,
        pointer: cute.Pointer,
        lse_offset: Int64,
    ) -> cute.Pointer:
        return cute.recast_ptr((pointer + lse_offset).align(4), dtype=Float32)


class _LseReduceScatterLaunch(_DCPA2ABase):
    def __init__(
        self,
        world_size: int,
        rank: int,
        dtype_name: str,
        threads: int,
        device_slot_selection: bool,
        pairwise: bool = False,
        hier_dcp8: bool = False,
    ) -> None:
        super().__init__(
            world_size,
            rank,
            threads,
            device_slot_selection,
        )
        self._dtype_name = str(dtype_name)
        if pairwise and world_size != 4:
            raise ValueError("pairwise payloads require world size four")
        self._pairwise = bool(pairwise)
        self._hier_dcp8 = bool(
            hier_dcp8 and self._world_size == 8 and not self._pairwise
        )
        self._fast_dcp4 = bool(
            hier_dcp8 and self._world_size == 4 and not self._pairwise
        )

    @cute.jit
    def __call__(
        self,
        local_output: cute.Pointer,
        local_lse: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        lse_offset: Int64,
        batch: Int32,
        total_heads: Int32,
        head_dim: Int32,
        input_stride_batch: Int64,
        input_stride_head: Int64,
        output_stride_batch: Int64,
        output_stride_head: Int64,
        natural_log: Int32,
        slot_delta_256b: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_output,
            local_lse,
            output,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            lse_offset,
            batch,
            total_heads,
            head_dim,
            input_stride_batch,
            input_stride_head,
            output_stride_batch,
            output_stride_head,
            natural_log,
            slot_delta_256b,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            max_number_threads=(
                self._threads if (self._hier_dcp8 or self._fast_dcp4) else 512,
                1,
                1,
            ),
            min_blocks_per_mp=1,
            cluster=(8 if self._pairwise else 1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _unpack_pair(self, value: Uint32) -> tuple[Float32, Float32]:
        if cutlass.const_expr(self._dtype_name == "fp16"):
            return unpack_f16x2(value)
        return unpack_bf16x2(value)

    @cute.jit
    def _pack_pair(self, lo: Float32, hi: Float32) -> Uint32:
        if cutlass.const_expr(self._dtype_name == "fp16"):
            return pack_f32x2_to_f16x2(lo, hi)
        return pack_f32x2_to_bf16x2(lo, hi)

    @cute.jit
    def _combine4_local(
        self,
        accum0,
        accum1,
        batch_index,
        local_head,
        hg: int,
        slot_base: int,
        total_heads,
        heads_per_rank,
        packs_per_head,
        input_stride_batch,
        input_stride_head,
        local_output,
        local_lse,
        self_stg,
        lse_offset,
        natural_log,
        lane,
    ) -> Float32:
        head = Int32(hg) * heads_per_rank + local_head
        src_row = Int64(batch_index) * Int64(total_heads) + Int64(head)
        lane_lse_addr = Int64(local_lse.toint()) + src_row * Int64(4)
        for idx in cutlass.range_constexpr(3):
            inc_r = (
                Int64(batch_index) * Int64(total_heads)
                + Int64(slot_base + idx) * Int64(heads_per_rank)
                + Int64(local_head)
            )
            addr = Int64(self_stg.toint()) + lse_offset + inc_r * Int64(4)
            if lane == Int32(idx + 1):
                lane_lse_addr = addr
        lane_lse = Float32(float("-inf"))
        if lane < Int32(4):
            lane_lse = _ld_cg_f32(lane_lse_addr)
            if not cute.math.isfinite(lane_lse):
                lane_lse = Float32(float("-inf"))
        weights = cute.make_rmem_tensor((4,), Float32)
        max_lse = Float32(float("-inf"))
        for i in cutlass.range_constexpr(4):
            v = cute.arch.shuffle_sync(lane_lse, offset=i)
            weights[i] = v
            max_lse = fmax_f32(max_lse, v)
        has_finite = cute.math.isfinite(max_lse)
        if not has_finite:
            max_lse = Float32(0.0)
        wsum = Float32(0.0)
        combined_lse = Float32(float("-inf"))
        if natural_log != Int32(0):
            for i in cutlass.range_constexpr(4):
                v = weights[i]
                w = Float32(0.0)
                if cute.math.isfinite(v):
                    w = cute.math.exp(v - max_lse, fastmath=False)
                weights[i] = w
                wsum += w
            if has_finite and wsum > Float32(0.0):
                combined_lse = max_lse + cute.math.log(wsum, fastmath=False)
        else:
            for i in cutlass.range_constexpr(4):
                v = weights[i]
                w = Float32(0.0)
                if cute.math.isfinite(v):
                    w = cute.math.exp2(v - max_lse, approx=True)
                weights[i] = w
                wsum += w
            if has_finite and wsum > Float32(0.0):
                combined_lse = max_lse + cute.math.log2(wsum, fastmath=False)
        inv_w = Float32(1.0) / fmax_f32(wsum, Float32(1.0e-10))
        for e in cutlass.range_constexpr(8):
            accum0[e] = Float32(0.0)
            accum1[e] = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            nw = weights[i] * inv_w
            if nw != Float32(0.0):
                if cutlass.const_expr(i == 0):
                    baddr = Int64(local_output.toint()) + (
                        Int64(batch_index) * input_stride_batch
                        + Int64(head) * input_stride_head
                    ) * Int64(16)
                    w0 = ld_global_v4_u32(baddr + Int64(lane) * Int64(16))
                    w1 = ld_global_v4_u32(baddr + Int64(lane + Int32(32)) * Int64(16))
                else:
                    inc_r = (
                        Int64(batch_index) * Int64(total_heads)
                        + Int64(slot_base + i - 1) * Int64(heads_per_rank)
                        + Int64(local_head)
                    )
                    baddr = _add_u64_opaque(
                        self_stg.toint(), inc_r * Int64(packs_per_head) * Int64(16)
                    )
                    w0 = ld_global_cg_v4_u32(baddr + Int64(lane) * Int64(16))
                    w1 = ld_global_cg_v4_u32(
                        baddr + Int64(lane + Int32(32)) * Int64(16)
                    )
                for pair in cutlass.range_constexpr(4):
                    lo0, hi0 = self._unpack_pair(w0[pair])
                    accum0[pair * 2] = _fma_rn_f32(nw, lo0, accum0[pair * 2])
                    accum0[pair * 2 + 1] = _fma_rn_f32(nw, hi0, accum0[pair * 2 + 1])
                    lo1, hi1 = self._unpack_pair(w1[pair])
                    accum1[pair * 2] = _fma_rn_f32(nw, lo1, accum1[pair * 2])
                    accum1[pair * 2 + 1] = _fma_rn_f32(nw, hi1, accum1[pair * 2 + 1])
        return combined_lse

    @cute.jit
    def _hier_switch4_pair2_dcp8(
        self,
        local_output,
        local_lse,
        output,
        staging,
        signals,
        slot_offset,
        lse_offset,
        rows,
        total_heads,
        heads_per_rank,
        packs_per_head,
        input_stride_batch,
        input_stride_head,
        output_stride_batch,
        output_stride_head,
        natural_log,
        tidx,
        lane,
        warp_first,
        warp_stride,
    ) -> None:
        """Hierarchical Switch-4 x Pair-2 DCP8 LSE combine: 4x less cross-root traffic, 100% posted writes."""
        sw_peers = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
        partner = self._rank ^ 4

        # Phase 1: Intra-switch posted writes over the 49.6 GB/s physical PCIe switch.
        # On staging[dest], slots 0..2 receive dest's head-group from dest^(1,2,3);
        # slots 3..5 receive (dest^4)'s head-group from dest^(1,2,3). Slot 6 stays free.
        for xor_d in cutlass.range_constexpr(1, 4):
            dest = self._rank ^ xor_d
            dst_stg = staging[dest] + slot_offset
            dst_words = self._staging_words(dst_stg)
            dst_lse = self._staging_lse(dst_stg, lse_offset)
            row = warp_first
            while row < rows:
                batch_index = row // heads_per_rank
                local_head = row - batch_index * heads_per_rank
                for which in cutlass.range_constexpr(2):
                    hg = dest if which == 0 else (dest ^ 4)
                    dst_slot = (xor_d - 1) if which == 0 else (3 + xor_d - 1)
                    src_row = (
                        Int64(batch_index) * Int64(total_heads)
                        + Int64(hg) * Int64(heads_per_rank)
                        + Int64(local_head)
                    )
                    in_base = (
                        Int64(batch_index) * input_stride_batch
                        + (Int64(hg) * Int64(heads_per_rank) + Int64(local_head))
                        * input_stride_head
                    )
                    inc_row = (
                        Int64(batch_index) * Int64(total_heads)
                        + Int64(dst_slot) * Int64(heads_per_rank)
                        + Int64(local_head)
                    )
                    stg_base = inc_row * Int64(packs_per_head)
                    for k in cutlass.range_constexpr(2):
                        pack = lane + Int32(k * 32)
                        _copy_16b(
                            local_output + (in_base + Int64(pack)) * Int64(4),
                            dst_words + (stg_base + Int64(pack)) * Int64(4),
                        )
                    if lane == Int32(0):
                        cute.arch.store(
                            dst_lse + inc_row,
                            cute.arch.load(local_lse + src_row, Float32),
                        )
                row += warp_stride

        _subset_pair_barrier(
            signals, signals[self._rank], self._rank, sw_peers, _MAX_BLOCKS
        )

        # Phase 2: Combine 4 intra-switch partials for `partner` (= rank^4) from local memory
        # and push the single combined partial directly to staging[partner] slot 6 (1-to-1 pair).
        partner_stg = staging[partner] + slot_offset
        partner_words = self._staging_words(partner_stg)
        partner_lse = self._staging_lse(partner_stg, lse_offset)
        self_stg = staging[self._rank] + slot_offset
        accum0 = cute.make_rmem_tensor((8,), Float32)
        accum1 = cute.make_rmem_tensor((8,), Float32)

        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            combined_lse = self._combine4_local(
                accum0,
                accum1,
                batch_index,
                local_head,
                partner,
                3,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                local_output,
                local_lse,
                self_stg,
                lse_offset,
                natural_log,
                lane,
            )
            slot6_row = (
                Int64(batch_index) * Int64(total_heads)
                + Int64(6) * Int64(heads_per_rank)
                + Int64(local_head)
            )
            base6 = slot6_row * Int64(packs_per_head)
            st_global_v4_u32(
                (partner_words + (base6 + Int64(lane)) * Int64(4)).toint(),
                self._pack_pair(accum0[0], accum0[1]),
                self._pack_pair(accum0[2], accum0[3]),
                self._pack_pair(accum0[4], accum0[5]),
                self._pack_pair(accum0[6], accum0[7]),
            )
            st_global_v4_u32(
                (partner_words + (base6 + Int64(lane + Int32(32))) * Int64(4)).toint(),
                self._pack_pair(accum1[0], accum1[1]),
                self._pack_pair(accum1[2], accum1[3]),
                self._pack_pair(accum1[4], accum1[5]),
                self._pack_pair(accum1[6], accum1[7]),
            )
            if lane == Int32(0):
                cute.arch.store(partner_lse + slot6_row, combined_lse)
            row += warp_stride

        # Post arrival to partner, then overlap our first row's local 4-rank combine while
        # partner's cross-switch push crosses PCIe!
        tag = _pair_signal_arrive(
            signals, signals[self._rank], self._rank, partner, _MAX_BLOCKS
        )
        own_lse = Float32(float("-inf"))
        if warp_first < rows:
            bi0 = warp_first // heads_per_rank
            lh0 = warp_first - bi0 * heads_per_rank
            own_lse = self._combine4_local(
                accum0,
                accum1,
                bi0,
                lh0,
                self._rank,
                0,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                local_output,
                local_lse,
                self_stg,
                lse_offset,
                natural_log,
                lane,
            )
        _pair_signal_wait(signals[self._rank], partner, tag, _MAX_BLOCKS)

        # Phase 3: Final 2-way local combine (own switch partial + incoming cross-switch slot 6).
        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            l_own = own_lse
            if row != warp_first:
                l_own = self._combine4_local(
                    accum0,
                    accum1,
                    batch_index,
                    local_head,
                    self._rank,
                    0,
                    total_heads,
                    heads_per_rank,
                    packs_per_head,
                    input_stride_batch,
                    input_stride_head,
                    local_output,
                    local_lse,
                    self_stg,
                    lse_offset,
                    natural_log,
                    lane,
                )
            slot6_row = (
                Int64(batch_index) * Int64(total_heads)
                + Int64(6) * Int64(heads_per_rank)
                + Int64(local_head)
            )
            l_rem = Float32(float("-inf"))
            if lane == Int32(0):
                l_rem = _ld_cg_f32(
                    Int64(self_stg.toint()) + lse_offset + slot6_row * Int64(4)
                )
                if not cute.math.isfinite(l_rem):
                    l_rem = Float32(float("-inf"))
            l_rem = cute.arch.shuffle_sync(l_rem, offset=0)
            m = fmax_f32(l_own, l_rem)
            if not cute.math.isfinite(m):
                m = Float32(0.0)
            w_own = Float32(0.0)
            w_rem = Float32(0.0)
            if natural_log != Int32(0):
                if cute.math.isfinite(l_own):
                    w_own = cute.math.exp(l_own - m, fastmath=False)
                if cute.math.isfinite(l_rem):
                    w_rem = cute.math.exp(l_rem - m, fastmath=False)
            else:
                if cute.math.isfinite(l_own):
                    w_own = cute.math.exp2(l_own - m, approx=True)
                if cute.math.isfinite(l_rem):
                    w_rem = cute.math.exp2(l_rem - m, approx=True)
            inv = Float32(1.0) / fmax_f32(w_own + w_rem, Float32(1.0e-10))
            nw_o = w_own * inv
            nw_r = w_rem * inv
            out0 = cute.make_rmem_tensor((8,), Float32)
            out1 = cute.make_rmem_tensor((8,), Float32)
            for e in cutlass.range_constexpr(8):
                out0[e] = accum0[e] * nw_o
                out1[e] = accum1[e] * nw_o
            if nw_r != Float32(0.0):
                base6_addr = _add_u64_opaque(
                    self_stg.toint(), slot6_row * Int64(packs_per_head) * Int64(16)
                )
                w0 = ld_global_cg_v4_u32(base6_addr + Int64(lane) * Int64(16))
                w1 = ld_global_cg_v4_u32(
                    base6_addr + Int64(lane + Int32(32)) * Int64(16)
                )
                for pair in cutlass.range_constexpr(4):
                    lo0, hi0 = self._unpack_pair(w0[pair])
                    out0[pair * 2] = _fma_rn_f32(nw_r, lo0, out0[pair * 2])
                    out0[pair * 2 + 1] = _fma_rn_f32(nw_r, hi0, out0[pair * 2 + 1])
                    lo1, hi1 = self._unpack_pair(w1[pair])
                    out1[pair * 2] = _fma_rn_f32(nw_r, lo1, out1[pair * 2])
                    out1[pair * 2 + 1] = _fma_rn_f32(nw_r, hi1, out1[pair * 2 + 1])
            out_base = (
                Int64(batch_index) * output_stride_batch
                + Int64(local_head) * output_stride_head
            )
            st_global_v4_u32(
                (output + (out_base + Int64(lane)) * Int64(4)).toint(),
                self._pack_pair(out0[0], out0[1]),
                self._pack_pair(out0[2], out0[3]),
                self._pack_pair(out0[4], out0[5]),
                self._pack_pair(out0[6], out0[7]),
            )
            st_global_v4_u32(
                (output + (out_base + Int64(lane + Int32(32))) * Int64(4)).toint(),
                self._pack_pair(out1[0], out1[1]),
                self._pack_pair(out1[2], out1[3]),
                self._pack_pair(out1[4], out1[5]),
                self._pack_pair(out1[6], out1[7]),
            )
            row += warp_stride

    @cute.jit
    def _fast_switch4_dcp4(
        self,
        local_output,
        local_lse,
        output,
        staging,
        signals,
        slot_offset,
        lse_offset,
        rows,
        total_heads,
        heads_per_rank,
        packs_per_head,
        input_stride_batch,
        input_stride_head,
        output_stride_batch,
        output_stride_head,
        natural_log,
        tidx,
        lane,
        warp_first,
        warp_stride,
    ) -> None:
        """XOR-staggered 1-to-1 intra-switch DCP4 LSE reduce-scatter with single-leader acquire barrier."""
        sw_peers = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
        for xor_d in cutlass.range_constexpr(1, 4):
            dest = self._rank ^ xor_d
            dst_stg = staging[dest] + slot_offset
            dst_words = self._staging_words(dst_stg)
            dst_lse = self._staging_lse(dst_stg, lse_offset)
            dst_slot = xor_d - 1
            row = warp_first
            while row < rows:
                batch_index = row // heads_per_rank
                local_head = row - batch_index * heads_per_rank
                src_row = (
                    Int64(batch_index) * Int64(total_heads)
                    + Int64(dest) * Int64(heads_per_rank)
                    + Int64(local_head)
                )
                in_base = (
                    Int64(batch_index) * input_stride_batch
                    + (Int64(dest) * Int64(heads_per_rank) + Int64(local_head))
                    * input_stride_head
                )
                inc_row = (
                    Int64(batch_index) * Int64(total_heads)
                    + Int64(dst_slot) * Int64(heads_per_rank)
                    + Int64(local_head)
                )
                stg_base = inc_row * Int64(packs_per_head)
                for k in cutlass.range_constexpr(2):
                    pack = lane + Int32(k * 32)
                    _copy_16b(
                        local_output + (in_base + Int64(pack)) * Int64(4),
                        dst_words + (stg_base + Int64(pack)) * Int64(4),
                    )
                if lane == Int32(0):
                    cute.arch.store(
                        dst_lse + inc_row, cute.arch.load(local_lse + src_row, Float32)
                    )
                row += warp_stride

        _subset_pair_barrier(
            signals, signals[self._rank], self._rank, sw_peers, _MAX_BLOCKS
        )

        self_stg = staging[self._rank] + slot_offset
        accum0 = cute.make_rmem_tensor((8,), Float32)
        accum1 = cute.make_rmem_tensor((8,), Float32)
        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            self._combine4_local(
                accum0,
                accum1,
                batch_index,
                local_head,
                self._rank,
                0,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                local_output,
                local_lse,
                self_stg,
                lse_offset,
                natural_log,
                lane,
            )
            out_base = (
                Int64(batch_index) * output_stride_batch
                + Int64(local_head) * output_stride_head
            )
            st_global_v4_u32(
                (output + (out_base + Int64(lane)) * Int64(4)).toint(),
                self._pack_pair(accum0[0], accum0[1]),
                self._pack_pair(accum0[2], accum0[3]),
                self._pack_pair(accum0[4], accum0[5]),
                self._pack_pair(accum0[6], accum0[7]),
            )
            st_global_v4_u32(
                (output + (out_base + Int64(lane + Int32(32))) * Int64(4)).toint(),
                self._pack_pair(accum1[0], accum1[1]),
                self._pack_pair(accum1[2], accum1[3]),
                self._pack_pair(accum1[4], accum1[5]),
                self._pack_pair(accum1[6], accum1[7]),
            )
            row += warp_stride

    @cute.jit
    def _push_destination(
        self,
        destination: cutlass.Constexpr,
        batch_index,
        local_head,
        total_heads,
        heads_per_rank,
        input_stride_batch,
        input_stride_head,
        staging,
        slot_offset,
        lse_offset,
        packs_per_head,
        lane,
        local_output,
        local_lse,
        local_stage_words,
        local_stage_lse,
    ):
        if cutlass.const_expr(destination != self._rank):
            source_row = (
                Int64(batch_index) * Int64(total_heads)
                + Int64(destination) * Int64(heads_per_rank)
                + Int64(local_head)
            )
            input_base = (
                Int64(batch_index) * input_stride_batch
                + (Int64(destination) * Int64(heads_per_rank) + Int64(local_head))
                * input_stride_head
            )
            incoming_row = source_row
            if cutlass.const_expr(self._world_size == 4):
                incoming_row = (
                    Int64(batch_index) * Int64(total_heads)
                    + Int64(self._rank) * Int64(heads_per_rank)
                    + Int64(local_head)
                )
                destination_staging = staging[destination] + slot_offset
                local_stage_words = self._staging_words(destination_staging)
                local_stage_lse = self._staging_lse(destination_staging, lse_offset)
            elif cutlass.const_expr(
                self._world_size == 8 and destination == (self._rank ^ 1)
            ):
                # Push PIX partner's shard directly into its unused self-slot at source_row!
                destination_staging = staging[destination] + slot_offset
                local_stage_words = self._staging_words(destination_staging)
                local_stage_lse = self._staging_lse(destination_staging, lse_offset)
            staging_base = incoming_row * Int64(packs_per_head)
            pack = lane
            while pack < packs_per_head:
                _copy_16b(
                    local_output + input_base * Int64(4) + Int64(pack) * Int64(4),
                    local_stage_words
                    + staging_base * Int64(4)
                    + Int64(pack) * Int64(4),
                )
                pack += Int32(32)
            if lane == Int32(0):
                value = cute.arch.load(local_lse + source_row, Float32)
                cute.arch.store(local_stage_lse + incoming_row, value)

    @cute.kernel
    def kernel(
        self,
        local_output: cute.Pointer,
        local_lse: cute.Pointer,
        output: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        lse_offset: Int64,
        batch: Int32,
        total_heads: Int32,
        head_dim: Int32,
        input_stride_batch: Int64,
        input_stride_head: Int64,
        output_stride_batch: Int64,
        output_stride_head: Int64,
        natural_log: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            generation = sync_threads_after_u32(generation)
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
        lane = Int32(tidx) % Int32(32)
        warp_first = Int32(bidx) * Int32(self._warps_per_block) + Int32(tidx) // Int32(
            32
        )
        warp_stride = Int32(gdim) * Int32(self._warps_per_block)
        heads_per_rank = total_heads // Int32(self._world_size)
        packs_per_head = head_dim // Int32(8)
        rows = batch * heads_per_rank
        if cutlass.const_expr(self._hier_dcp8):
            self._hier_switch4_pair2_dcp8(
                local_output,
                local_lse,
                output,
                staging,
                signals,
                slot_offset,
                lse_offset,
                rows,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                output_stride_batch,
                output_stride_head,
                natural_log,
                tidx,
                lane,
                warp_first,
                warp_stride,
            )
        elif cutlass.const_expr(self._fast_dcp4):
            self._fast_switch4_dcp4(
                local_output,
                local_lse,
                output,
                staging,
                signals,
                slot_offset,
                lse_offset,
                rows,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                output_stride_batch,
                output_stride_head,
                natural_log,
                tidx,
                lane,
                warp_first,
                warp_stride,
            )
        else:
            self._generic_lse(
                local_output,
                local_lse,
                output,
                staging,
                signals,
                slot_offset,
                lse_offset,
                rows,
                total_heads,
                heads_per_rank,
                packs_per_head,
                input_stride_batch,
                input_stride_head,
                output_stride_batch,
                output_stride_head,
                natural_log,
                tidx,
                lane,
                warp_first,
                warp_stride,
            )

        if cutlass.const_expr(self._device_slot_selection):
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                graph_epoch_arrive_serialized(
                    (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(gdim),
                )

    @cute.jit
    def _generic_lse(
        self,
        local_output,
        local_lse,
        output,
        staging,
        signals,
        slot_offset,
        lse_offset,
        rows,
        total_heads,
        heads_per_rank,
        packs_per_head,
        input_stride_batch,
        input_stride_head,
        output_stride_batch,
        output_stride_head,
        natural_log,
        tidx,
        lane,
        warp_first,
        warp_stride,
    ) -> None:
        # Keep the remote staging bases in their scalar launch parameters.
        # Materializing all eight slot-adjusted pointers here keeps them live
        # through the copy and barrier phases, which materially increases the
        # graph kernel's register footprint.  Only the local pointer is needed
        # before the barrier; form each remote address at its eventual use.
        # TP2 and TP4 push each destination's heads into its local staging.
        # TP4 indexes incoming rows by source rank to keep the existing capacity.
        if cutlass.const_expr(self._world_size == 2):
            local_staging = staging[1 - self._rank] + slot_offset
        else:
            local_staging = staging[self._rank] + slot_offset
        local_stage_words = self._staging_words(local_staging)
        local_stage_lse = self._staging_lse(local_staging, lse_offset)

        for phase in cutlass.range_constexpr(1, 4 if self._pairwise else 2):
            row = warp_first
            while row < rows:
                batch_index = row // heads_per_rank
                local_head = row - batch_index * heads_per_rank
                for step in cutlass.range_constexpr(
                    1 if self._pairwise else self._world_size
                ):
                    destination = self._rank ^ phase if self._pairwise else step
                    self._push_destination(
                        destination,
                        batch_index,
                        local_head,
                        total_heads,
                        heads_per_rank,
                        input_stride_batch,
                        input_stride_head,
                        staging,
                        slot_offset,
                        lse_offset,
                        packs_per_head,
                        lane,
                        local_output,
                        local_lse,
                        local_stage_words,
                        local_stage_lse,
                    )
                row += warp_stride
            if cutlass.const_expr(self._pairwise):
                # Fence every writer before any CTA targets the next XOR peer.
                _threadfence_sys()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()

        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )
        if cutlass.const_expr(self._world_size in (2, 4, 8)):
            # Acquire the peer's pushed partials before reading them locally.
            if Int32(tidx) == Int32(0):
                _membar_sys()
            cute.arch.sync_threads()

        row = warp_first
        while row < rows:
            batch_index = row // heads_per_rank
            local_head = row - batch_index * heads_per_rank
            global_head = Int32(self._rank) * heads_per_rank + local_head
            source_row = Int64(batch_index) * Int64(total_heads) + Int64(global_head)

            # Match the native lane-selected pointer shape: choose one source
            # address, then issue one runtime-guarded LSE load.  Spelling this
            # as eight predicated loads makes every peer address/sanitize chain
            # part of the hot path and materially lengthens the graph kernel.
            lane_lse_base = Int64(local_lse.toint())
            for source_index in cutlass.range_constexpr(1, self._world_size):
                source = (self._rank + source_index) % self._world_size
                incoming = (
                    self._rank
                    if (
                        self._world_size in (2, 4)
                        or (self._world_size == 8 and source == (self._rank ^ 1))
                    )
                    else source
                )
                source_lse_base = (
                    Int64(staging[incoming].toint()) + slot_offset + lse_offset
                )
                if cutlass.const_expr(self._world_size == 4):
                    source_lse_base += (
                        Int64(source - self._rank) * Int64(heads_per_rank) * Int64(4)
                    )
                if lane == Int32(source_index):
                    lane_lse_base = source_lse_base

            lane_lse = Float32(float("-inf"))
            if lane < Int32(self._world_size):
                lane_lse = ld_generic_f32(lane_lse_base + source_row * Int64(4))
                if not cute.math.isfinite(lane_lse):
                    lane_lse = Float32(float("-inf"))

            weights = cute.make_rmem_tensor((self._world_size,), Float32)
            max_lse = Float32(float("-inf"))
            for source_index in cutlass.range_constexpr(self._world_size):
                value = cute.arch.shuffle_sync(lane_lse, offset=source_index)
                weights[source_index] = value
                max_lse = fmax_f32(max_lse, value)
            if not cute.math.isfinite(max_lse):
                max_lse = Float32(0.0)

            weight_sum = Float32(0.0)
            if natural_log != Int32(0):
                for source_index in cutlass.range_constexpr(self._world_size):
                    value = weights[source_index]
                    delta = value - max_lse
                    weight = Float32(0.0)
                    if cute.math.isfinite(value):
                        weight = cute.math.exp(delta, fastmath=False)
                    weights[source_index] = weight
                    weight_sum += weight
            else:
                for source_index in cutlass.range_constexpr(self._world_size):
                    value = weights[source_index]
                    delta = value - max_lse
                    weight = Float32(0.0)
                    if cute.math.isfinite(value):
                        weight = cute.math.exp2(delta, approx=True)
                    weights[source_index] = weight
                    weight_sum += weight
            inv_weight_sum = Float32(1.0) / fmax_f32(weight_sum, Float32(1.0e-10))

            staging_base = source_row * Int64(packs_per_head)
            local_base = (
                Int64(batch_index) * input_stride_batch
                + Int64(global_head) * input_stride_head
            )
            output_base = (
                Int64(batch_index) * output_stride_batch
                + Int64(local_head) * output_stride_head
            )
            payload_row_addresses = cute.make_rmem_tensor((self._world_size,), Int64)
            for source_index in cutlass.range_constexpr(self._world_size):
                source = (self._rank + source_index) % self._world_size
                if cutlass.const_expr(source == self._rank):
                    source_address = local_output.toint() + local_base * Int64(16)
                else:
                    incoming = (
                        self._rank
                        if (
                            self._world_size in (2, 4)
                            or (self._world_size == 8 and source == (self._rank ^ 1))
                        )
                        else source
                    )
                    incoming_pack = staging_base
                    if cutlass.const_expr(self._world_size == 4):
                        incoming_pack += (
                            Int64(source - self._rank)
                            * Int64(heads_per_rank)
                            * Int64(packs_per_head)
                        )
                    source_address = _add_u64_opaque(
                        staging[incoming].toint(),
                        slot_offset + incoming_pack * Int64(16),
                    )
                payload_row_addresses[source_index] = source_address
            for pack in cutlass.range(
                lane,
                packs_per_head,
                Int32(32),
                unroll=1,
            ):
                accum = cute.make_rmem_tensor((8,), Float32)
                source_addresses = cute.make_rmem_tensor((self._world_size,), Int64)
                for element in cutlass.range_constexpr(8):
                    accum[element] = Float32(0.0)
                for source_index in cutlass.range_constexpr(self._world_size):
                    source_addresses[source_index] = payload_row_addresses[
                        source_index
                    ] + Int64(pack) * Int64(16)
                for source_index in cutlass.range_constexpr(self._world_size):
                    normalized_weight = weights[source_index] * inv_weight_sum
                    if normalized_weight != Float32(0.0):
                        words = _ld_generic_v4_u32(source_addresses[source_index])
                        for pair in cutlass.range_constexpr(4):
                            lo, hi = self._unpack_pair(words[pair])
                            accum[pair * 2] = _fma_rn_f32(
                                normalized_weight, lo, accum[pair * 2]
                            )
                            accum[pair * 2 + 1] = _fma_rn_f32(
                                normalized_weight, hi, accum[pair * 2 + 1]
                            )
                result0 = self._pack_pair(accum[0], accum[1])
                result1 = self._pack_pair(accum[2], accum[3])
                result2 = self._pack_pair(accum[4], accum[5])
                result3 = self._pack_pair(accum[6], accum[7])
                st_global_v4_u32(
                    (output + output_base * Int64(4) + Int64(pack) * Int64(4)).toint(),
                    result0,
                    result1,
                    result2,
                    result3,
                )
            row += warp_stride


class _AllGatherHeadsLaunch(_DCPA2ABase):
    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int,
        device_slot_selection: bool,
        has_gate: bool = False,
    ) -> None:
        super().__init__(world_size, rank, threads, device_slot_selection)
        self._has_gate = bool(has_gate)

    @cute.jit
    def __call__(
        self,
        local_input: cute.Pointer,
        output: cute.Pointer,
        gate: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        local_heads: Int32,
        packs_per_head: Int32,
        slot_delta_256b: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_input,
            output,
            gate,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            batch,
            local_heads,
            packs_per_head,
            slot_delta_256b,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_input: cute.Pointer,
        output: cute.Pointer,
        gate: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        local_heads: Int32,
        packs_per_head: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        run_gather = cutlass.Boolean(True)
        if cutlass.const_expr(self._has_gate):
            # Collective contract: every rank supplies the same zero/nonzero gate
            # so CUDA-graph-captured skips stay barrier-free.
            run_gather = Uint32(cute.arch.load(gate, Uint32)) != Uint32(0)
        if run_gather:
            gdim, _, _ = cute.arch.grid_dim()
            self.gather(
                local_input,
                output,
                staging,
                signals,
                batch,
                local_heads,
                packs_per_head,
                slot_delta_256b,
                Int32(gdim),
            )

    @cute.jit
    def gather(
        self,
        local_input,
        output,
        staging,
        signals,
        batch,
        local_heads,
        packs_per_head,
        slot_delta_256b,
        gdim,
    ):
        (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        ) = staging
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            generation = sync_threads_after_u32(generation)
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
            staging = (
                staging0 + slot_offset,
                staging1 + slot_offset,
                staging2 + slot_offset,
                staging3 + slot_offset,
                staging4 + slot_offset,
                staging5 + slot_offset,
                staging6 + slot_offset,
                staging7 + slot_offset,
                staging8 + slot_offset,
                staging9 + slot_offset,
                staging10 + slot_offset,
                staging11 + slot_offset,
                staging12 + slot_offset,
                staging13 + slot_offset,
                staging14 + slot_offset,
                staging15 + slot_offset,
            )
        lane = Int32(tidx) % Int32(32)
        warp_first = Int32(bidx) * Int32(self._warps_per_block) + Int32(tidx) // Int32(
            32
        )
        warp_stride = Int32(gdim) * Int32(self._warps_per_block)
        local_packs = local_heads * packs_per_head
        tiles_per_rank = (local_packs + Int32(31)) // Int32(32)
        if cutlass.const_expr(self._world_size == 2):
            tiles = batch * tiles_per_rank
            tile = warp_first
            while tile < tiles:
                batch_index = tile // tiles_per_rank
                pack = (tile - batch_index * tiles_per_rank) * Int32(32) + lane
                if pack < local_packs:
                    source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                    output_pack = (
                        Int64(batch_index) * Int64(2) + Int64(self._rank)
                    ) * Int64(local_packs) + Int64(pack)
                    values = ld_global_v4_u32(
                        (local_input + source_pack * Int64(4)).toint()
                    )
                    st_global_v4_u32(
                        (
                            self._staging_words(staging[1 - self._rank])
                            + source_pack * Int64(4)
                        ).toint(),
                        *values,
                    )
                    st_global_v4_u32((output + output_pack * Int64(4)).toint(), *values)
                tile += warp_stride
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )
            if Int32(tidx) == Int32(0):
                _membar_sys()
            cute.arch.sync_threads()
            tile = warp_first
            while tile < tiles:
                batch_index = tile // tiles_per_rank
                pack = (tile - batch_index * tiles_per_rank) * Int32(32) + lane
                if pack < local_packs:
                    source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                    output_pack = (
                        Int64(batch_index) * Int64(2) + Int64(1 - self._rank)
                    ) * Int64(local_packs) + Int64(pack)
                    _copy_16b(
                        self._staging_words(staging[self._rank])
                        + source_pack * Int64(4),
                        output + output_pack * Int64(4),
                    )
                tile += warp_stride
        else:
            local_tiles = batch * tiles_per_rank
            # Every rank pushes its segments into each peer's staging in staggered
            # 1-to-1 peer order and reads only its own staging after the per-block
            # barrier. Iterating over local_tiles keeps every warp active (avoiding
            # (world_size - 1) / world_size skipped non-local tiles) while preserving
            # exact CTA-to-CTA ownership across block_pair_barrier.
            own_stage = self._staging_words(staging[self._rank])
            peers = Int64(self._world_size - 1)

            tile = warp_first
            while tile < local_tiles:
                batch_index = tile // tiles_per_rank
                pack = (tile - batch_index * tiles_per_rank) * Int32(32) + lane
                if pack < local_packs:
                    source_pack = Int64(batch_index) * Int64(local_packs) + Int64(pack)
                    values = ld_global_v4_u32(
                        (local_input + source_pack * Int64(4)).toint()
                    )
                    own_output_pack = (
                        Int64(batch_index) * Int64(self._world_size) + Int64(self._rank)
                    ) * Int64(local_packs) + Int64(pack)
                    st_global_v4_u32(
                        (output + own_output_pack * Int64(4)).toint(), *values
                    )
                    for peer_offset in cutlass.range_constexpr(1, self._world_size):
                        peer = (self._rank + peer_offset) % self._world_size
                        staged_pack = (
                            Int64(batch_index) * peers
                            + Int64(self._rank if self._rank < peer else self._rank - 1)
                        ) * Int64(local_packs) + Int64(pack)
                        st_global_v4_u32(
                            (
                                self._staging_words(staging[peer])
                                + staged_pack * Int64(4)
                            ).toint(),
                            *values,
                        )
                tile += warp_stride

            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )
            # Acquire the peers' pushed segments before reading them locally.
            if Int32(tidx) == Int32(0):
                _membar_sys()
            cute.arch.sync_threads()

            tile = warp_first
            while tile < local_tiles:
                batch_index = tile // tiles_per_rank
                pack = (tile - batch_index * tiles_per_rank) * Int32(32) + lane
                if pack < local_packs:
                    for peer_offset in cutlass.range_constexpr(1, self._world_size):
                        source = (self._rank + peer_offset) % self._world_size
                        incoming = source if source < self._rank else source - 1
                        staged_pack = (
                            Int64(batch_index) * peers + Int64(incoming)
                        ) * Int64(local_packs) + Int64(pack)
                        output_pack = (
                            Int64(batch_index) * Int64(self._world_size) + Int64(source)
                        ) * Int64(local_packs) + Int64(pack)
                        values = ld_global_cg_v4_u32(
                            (own_stage + staged_pack * Int64(4)).toint()
                        )
                        st_global_v4_u32(
                            (output + output_pack * Int64(4)).toint(), *values
                        )
                tile += warp_stride

        if cutlass.const_expr(self._device_slot_selection):
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                graph_epoch_arrive_serialized(
                    (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(gdim),
                )


class _AllGatherPairLaunch(_DCPA2ABase):
    def __init__(
        self,
        world_size: int,
        rank: int,
        threads: int,
        device_slot_selection: bool,
        kimi_topk: bool,
        row_blocks: int = 1,
        load_batch: int = 1,
    ) -> None:
        super().__init__(world_size, rank, threads, device_slot_selection)
        self._kimi_topk = bool(kimi_topk)
        if type(row_blocks) is not int or not 1 <= row_blocks <= _MAX_BLOCKS:
            raise ValueError("paired gather row blocks must fit the signal plane")
        if kimi_topk and row_blocks != 1:
            raise ValueError("fused single-row expert selection requires one CTA")
        if load_batch not in (1, 2):
            raise ValueError("paired gather load batch must be one or two")
        if load_batch != 1 and (kimi_topk or row_blocks == 1):
            raise ValueError("batched paired loads require disjoint multi-CTA rows")
        self._row_blocks = row_blocks
        self._load_batch = load_batch

    @cute.jit
    def __call__(
        self,
        local_first: cute.Pointer,
        local_second: cute.Pointer,
        correction_bias: cute.Pointer,
        output_first: cute.Pointer,
        output_second: cute.Pointer,
        output_ids: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        first_packs: Int32,
        second_packs: Int32,
        slot_delta_256b: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            local_first,
            local_second,
            correction_bias,
            output_first,
            output_second,
            output_ids,
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            batch,
            first_packs,
            second_packs,
            slot_delta_256b,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            max_number_threads=(512, 1, 1),
            min_blocks_per_mp=1,
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        local_first: cute.Pointer,
        local_second: cute.Pointer,
        correction_bias: cute.Pointer,
        output_first: cute.Pointer,
        output_second: cute.Pointer,
        output_ids: cute.Pointer,
        staging0: cute.Pointer,
        staging1: cute.Pointer,
        staging2: cute.Pointer,
        staging3: cute.Pointer,
        staging4: cute.Pointer,
        staging5: cute.Pointer,
        staging6: cute.Pointer,
        staging7: cute.Pointer,
        staging8: cute.Pointer,
        staging9: cute.Pointer,
        staging10: cute.Pointer,
        staging11: cute.Pointer,
        staging12: cute.Pointer,
        staging13: cute.Pointer,
        staging14: cute.Pointer,
        staging15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        batch: Int32,
        first_packs: Int32,
        second_packs: Int32,
        slot_delta_256b: Int32,
    ) -> None:
        staging = (
            staging0,
            staging1,
            staging2,
            staging3,
            staging4,
            staging5,
            staging6,
            staging7,
            staging8,
            staging9,
            staging10,
            staging11,
            staging12,
            staging13,
            staging14,
            staging15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )
        tidx, _, _ = cute.arch.thread_idx()
        row_group, grid = Int32(0), Int32(1)
        if cutlass.const_expr(self._row_blocks != 1):
            row_group, _, _ = cute.arch.block_idx()
            grid, _, _ = cute.arch.grid_dim()
        # Matching CTAs on every rank publish the same complete rows. A CTA
        # never reads a row staged by a different CTA, so its peer barrier
        # establishes all input dependencies without a local grid barrier.
        owned_rows = (batch - row_group + grid - 1) // grid
        slot_offset = Int64(0)
        if cutlass.const_expr(self._device_slot_selection):
            generation = ld_relaxed_gpu_u32(
                (signals[self._rank] + Int64(_GRAPH_EPOCH_INDEX)).toint()
            )
            generation = sync_threads_after_u32(generation)
            slot = generation % Uint32(2)
            slot_offset = Int64(slot) * Int64(slot_delta_256b) * Int64(_SLOT_ALIGNMENT)
        combined_packs = first_packs + second_packs
        local_stage = self._staging_words(staging[self._rank] + slot_offset)

        linear = Int32(tidx)
        while linear < owned_rows * first_packs:
            local_row = linear // first_packs
            batch_index = local_row * grid + row_group
            pack = linear - local_row * first_packs
            source_pack = Int64(linear)
            if cutlass.const_expr(self._row_blocks != 1):
                source_pack = Int64(batch_index) * Int64(first_packs) + Int64(pack)
            _copy_16b(
                local_first + source_pack * Int64(4),
                local_stage
                + (Int64(batch_index) * Int64(combined_packs) + Int64(pack)) * Int64(4),
            )
            linear += Int32(self._threads)
        linear = Int32(tidx)
        while linear < owned_rows * second_packs:
            local_row = linear // second_packs
            batch_index = local_row * grid + row_group
            pack = linear - local_row * second_packs
            source_pack = Int64(linear)
            if cutlass.const_expr(self._row_blocks != 1):
                source_pack = Int64(batch_index) * Int64(second_packs) + Int64(pack)
            _copy_16b(
                local_second + source_pack * Int64(4),
                local_stage
                + (
                    Int64(batch_index) * Int64(combined_packs)
                    + Int64(first_packs)
                    + Int64(pack)
                )
                * Int64(4),
            )
            linear += Int32(self._threads)

        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )

        first_output_packs = owned_rows * Int32(self._world_size) * first_packs
        linear = Int32(tidx)
        if cutlass.const_expr(self._load_batch == 2):
            while linear + Int32(self._threads) < first_output_packs:
                addresses, destinations = (), ()
                for item in cutlass.range_constexpr(2):
                    current = linear + Int32(item) * Int32(self._threads)
                    batch_index = current // (Int32(self._world_size) * first_packs)
                    row_pack = current - (
                        batch_index * Int32(self._world_size) * first_packs
                    )
                    batch_index = batch_index * grid + row_group
                    source_rank = row_pack // first_packs
                    pack = row_pack - source_rank * first_packs
                    source_address = Int64(
                        (
                            local_first
                            + (Int64(batch_index) * Int64(first_packs) + Int64(pack))
                            * Int64(4)
                        ).toint()
                    )
                    for source in cutlass.range_constexpr(self._world_size):
                        if source_rank == Int32(source):
                            if cutlass.const_expr(source == self._rank):
                                source_words = local_first
                                source_base = Int64(batch_index) * Int64(first_packs)
                            else:
                                source_words = self._staging_words(
                                    staging[source] + slot_offset
                                )
                                source_base = Int64(batch_index) * Int64(combined_packs)
                            source_address = Int64(
                                (
                                    source_words
                                    + (source_base + Int64(pack)) * Int64(4)
                                ).toint()
                            )
                    output_pack = Int64(batch_index) * Int64(self._world_size) * Int64(
                        first_packs
                    ) + Int64(row_pack)
                    addresses += (source_address,)
                    destinations += (
                        Int64((output_first + output_pack * Int64(4)).toint()),
                    )
                words0 = ld_global_v4_u32(addresses[0])
                words1 = ld_global_v4_u32(addresses[1])
                st_global_v4_u32(destinations[0], *words0)
                st_global_v4_u32(destinations[1], *words1)
                linear += Int32(2) * Int32(self._threads)
        while linear < first_output_packs:
            batch_index = linear // (Int32(self._world_size) * first_packs)
            row_pack = linear - (batch_index * Int32(self._world_size) * first_packs)
            batch_index = batch_index * grid + row_group
            source_rank = row_pack // first_packs
            pack = row_pack - source_rank * first_packs
            # Default to this rank's own slice so the address is always
            # mappable; the chain below always overwrites it, because
            # source_rank is derived from row_pack and is in range.
            source_address = Int64(
                (
                    local_first
                    + (Int64(batch_index) * Int64(first_packs) + Int64(pack)) * Int64(4)
                ).toint()
            )
            for source in cutlass.range_constexpr(self._world_size):
                if source_rank == Int32(source):
                    if cutlass.const_expr(source == self._rank):
                        source_words = local_first
                        source_base = Int64(batch_index) * Int64(first_packs)
                    else:
                        source_words = self._staging_words(
                            staging[source] + slot_offset
                        )
                        source_base = Int64(batch_index) * Int64(combined_packs)
                    source_address = Int64(
                        (source_words + (source_base + Int64(pack)) * Int64(4)).toint()
                    )
            output_pack = Int64(linear)
            if cutlass.const_expr(self._row_blocks != 1):
                output_pack = Int64(batch_index) * Int64(self._world_size) * Int64(
                    first_packs
                ) + Int64(row_pack)
            _copy_16b_addr(
                source_address,
                Int64((output_first + output_pack * Int64(4)).toint()),
            )
            linear += Int32(self._threads)

        if cutlass.const_expr(not self._kimi_topk):
            second_output_packs = owned_rows * Int32(self._world_size) * second_packs
            linear = Int32(tidx)
            if cutlass.const_expr(self._load_batch == 2):
                while linear + Int32(self._threads) < second_output_packs:
                    addresses, destinations = (), ()
                    for item in cutlass.range_constexpr(2):
                        current = linear + Int32(item) * Int32(self._threads)
                        batch_index = current // (
                            Int32(self._world_size) * second_packs
                        )
                        row_pack = current - (
                            batch_index * Int32(self._world_size) * second_packs
                        )
                        batch_index = batch_index * grid + row_group
                        source_rank = row_pack // second_packs
                        pack = row_pack - source_rank * second_packs
                        source_address = Int64(
                            (
                                local_second
                                + (
                                    Int64(batch_index) * Int64(second_packs)
                                    + Int64(pack)
                                )
                                * Int64(4)
                            ).toint()
                        )
                        for source in cutlass.range_constexpr(self._world_size):
                            if source_rank == Int32(source):
                                if cutlass.const_expr(source == self._rank):
                                    source_words = local_second
                                    source_base = Int64(batch_index) * Int64(
                                        second_packs
                                    )
                                else:
                                    source_words = self._staging_words(
                                        staging[source] + slot_offset
                                    )
                                    source_base = Int64(batch_index) * Int64(
                                        combined_packs
                                    ) + Int64(first_packs)
                                source_address = Int64(
                                    (
                                        source_words
                                        + (source_base + Int64(pack)) * Int64(4)
                                    ).toint()
                                )
                        output_pack = Int64(batch_index) * Int64(
                            self._world_size
                        ) * Int64(second_packs) + Int64(row_pack)
                        addresses += (source_address,)
                        destinations += (
                            Int64((output_second + output_pack * Int64(4)).toint()),
                        )
                    words0 = ld_global_v4_u32(addresses[0])
                    words1 = ld_global_v4_u32(addresses[1])
                    st_global_v4_u32(destinations[0], *words0)
                    st_global_v4_u32(destinations[1], *words1)
                    linear += Int32(2) * Int32(self._threads)
            while linear < second_output_packs:
                batch_index = linear // (Int32(self._world_size) * second_packs)
                row_pack = linear - (
                    batch_index * Int32(self._world_size) * second_packs
                )
                batch_index = batch_index * grid + row_group
                source_rank = row_pack // second_packs
                pack = row_pack - source_rank * second_packs
                source_address = Int64(
                    (
                        local_second
                        + (Int64(batch_index) * Int64(second_packs) + Int64(pack))
                        * Int64(4)
                    ).toint()
                )
                for source in cutlass.range_constexpr(self._world_size):
                    if source_rank == Int32(source):
                        if cutlass.const_expr(source == self._rank):
                            source_words = local_second
                            source_base = Int64(batch_index) * Int64(second_packs)
                        else:
                            source_words = self._staging_words(
                                staging[source] + slot_offset
                            )
                            source_base = Int64(batch_index) * Int64(
                                combined_packs
                            ) + Int64(first_packs)
                        source_address = Int64(
                            (
                                source_words + (source_base + Int64(pack)) * Int64(4)
                            ).toint()
                        )
                output_pack = Int64(linear)
                if cutlass.const_expr(self._row_blocks != 1):
                    output_pack = Int64(batch_index) * Int64(self._world_size) * Int64(
                        second_packs
                    ) + Int64(row_pack)
                _copy_16b_addr(
                    source_address,
                    Int64((output_second + output_pack * Int64(4)).toint()),
                )
                linear += Int32(self._threads)
        else:
            smem_alloc = cutlass.utils.SmemAllocator()

            @cute.struct
            class SharedStorage:
                selection_scores: cute.struct.Align[
                    cute.struct.MemRange[Float32, 896], 16
                ]
                unbiased_scores: cute.struct.Align[
                    cute.struct.MemRange[Float32, 896], 16
                ]
                # The 64 survivors of the warp-local rounds, as packed keys.
                reduce_keys: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint64, 64], 16
                ]

            storage = smem_alloc.allocate(SharedStorage)
            selection_scores = storage.selection_scores.get_tensor(
                cute.make_layout((896,), stride=(1,))
            )
            unbiased_scores = storage.unbiased_scores.get_tensor(
                cute.make_layout((896,), stride=(1,))
            )
            reduce_keys = storage.reduce_keys.get_tensor(
                cute.make_layout((64,), stride=(1,))
            )

            # Pull the 3,584-byte router row in 16-byte packs. This uses 224
            # peer transactions instead of 896 scalar transactions; PCIe
            # transaction count dominates router-row transfer time.
            router_pack = Int32(tidx)
            router_packs_total = Int32(self._world_size) * second_packs
            while router_pack < router_packs_total:
                source_rank = router_pack // second_packs
                pack = router_pack - source_rank * second_packs
                source_address = Int64((local_second + Int64(pack) * Int64(4)).toint())
                for source in cutlass.range_constexpr(self._world_size):
                    if source_rank == Int32(source):
                        if cutlass.const_expr(source == self._rank):
                            source_words = local_second
                            source_base = Int64(0)
                        else:
                            source_words = self._staging_words(
                                staging[source] + slot_offset
                            )
                            source_base = Int64(first_packs)
                        source_address = Int64(
                            (
                                source_words + (source_base + Int64(pack)) * Int64(4)
                            ).toint()
                        )
                word0, word1, word2, word3 = ld_global_v4_u32(source_address)
                # router_pack counts packs in rank-major order, so multiplying
                # it by four yields the first global expert index in the pack
                # for every supported world size.
                base_expert = router_pack * Int32(4)
                selection_scores[base_expert] = u32_as_f32(word0)
                selection_scores[base_expert + Int32(1)] = u32_as_f32(word1)
                selection_scores[base_expert + Int32(2)] = u32_as_f32(word2)
                selection_scores[base_expert + Int32(3)] = u32_as_f32(word3)
                router_pack += Int32(self._threads)
            cute.arch.sync_threads()

            expert = Int32(tidx)
            while expert < Int32(896):
                router_value = selection_scores[expert]
                bias = cute.arch.load(correction_bias + Int64(expert), Float32)
                unbiased = Float32(0.0)
                selection = Float32(float("-inf"))
                if cute.math.isfinite(router_value) and cute.math.isfinite(bias):
                    unbiased = Float32(0.5) * cute.math.tanh(
                        Float32(0.5) * router_value, fastmath=False
                    ) + Float32(0.5)
                    selection = unbiased + bias
                    if selection == Float32(0.0):
                        selection = Float32(0.0)
                selection_scores[expert] = selection
                unbiased_scores[expert] = unbiased
                expert += Int32(self._threads)
            cute.arch.sync_threads()

            # Two-level top-16 over packed (score, expert) keys. Four warps each
            # reduce 256 experts held in registers (8 per lane); warp 0 then
            # merges the 64 survivors.
            # A round costs one warp reduction -- two instructions -- because the
            # tie-break lives in the key rather than in a second comparison.
            lane = Int32(tidx) % Int32(32)
            warp = Int32(tidx) // Int32(32)
            lane_key = cutlass.Uint64(0)
            keys = cute.make_rmem_tensor((8,), cutlass.Uint64)
            if warp < Int32(4):
                for item in cutlass.range_constexpr(8):
                    expert_id = warp * Int32(256) + Int32(item * 32) + lane
                    value = Float32(_KIMI_NEG_INF)
                    if expert_id < Int32(896):
                        value = selection_scores[expert_id]
                    keys[item] = _kimi_pack_key(value, expert_id)
                _kimi_sort_desc(keys, 8)
                previous = cutlass.Uint64(0)
                for selected in cutlass.range_constexpr(16):
                    if cutlass.const_expr(selected > 0):
                        # Hold the head before the shift overwrites it, so
                        # every element selects on the same condition.
                        head = keys[0]
                        tail_key = _kimi_pack_key(
                            Float32(_KIMI_NEG_INF), _kimi_key_expert(keys[7])
                        )
                        for item in cutlass.range_constexpr(7):
                            keys[item] = _select_if_eq_u64(
                                previous, head, keys[item + 1], keys[item]
                            )
                        keys[7] = _select_if_eq_u64(previous, head, tail_key, keys[7])
                    previous = _kimi_warp_max_key(keys[0])
                    lane_key = _select_if_eq_u64(
                        cutlass.Uint64(lane),
                        cutlass.Uint64(selected),
                        previous,
                        lane_key,
                    )
                if lane < Int32(16):
                    reduce_keys[warp * Int32(16) + lane] = lane_key
            cute.arch.sync_threads()
            selected_ids = cute.make_rmem_tensor((16,), Int32)
            selected_weights = cute.make_rmem_tensor((16,), Float32)
            weight_sum = Float32(0.0)
            if warp == Int32(0):
                merge_keys = cute.make_rmem_tensor((2,), cutlass.Uint64)
                for item in cutlass.range_constexpr(2):
                    merge_keys[item] = reduce_keys[Int32(item * 32) + lane]
                _kimi_sort_desc(merge_keys, 2)
                previous = cutlass.Uint64(0)
                for selected in cutlass.range_constexpr(16):
                    if cutlass.const_expr(selected > 0):
                        head = merge_keys[0]
                        tail_key = _kimi_pack_key(
                            Float32(_KIMI_NEG_INF),
                            _kimi_key_expert(merge_keys[1]),
                        )
                        merge_keys[0] = _select_if_eq_u64(
                            previous, head, merge_keys[1], merge_keys[0]
                        )
                        merge_keys[1] = _select_if_eq_u64(
                            previous, head, tail_key, merge_keys[1]
                        )
                    previous = _kimi_warp_max_key(merge_keys[0])
                    # The reduction broadcasts, so every lane agrees here.
                    final_expert = _kimi_key_expert(previous)
                    selected_ids[selected] = final_expert
                    weight = unbiased_scores[final_expert]
                    selected_weights[selected] = weight
                # The native kernel renormalises with cg::reduce over the warp,
                # which folds by halves (lane l adds lane l+stride, stride
                # halving from 16). Summing left to right instead lands a ULP
                # away, so fold in the same order. Same fifteen adds.
                eight = [
                    selected_weights[item] + selected_weights[item + 8]
                    for item in range(8)
                ]
                four = [eight[item] + eight[item + 4] for item in range(4)]
                two = [four[item] + four[item + 2] for item in range(2)]
                weight_sum = two[0] + two[1]
            if Int32(tidx) == Int32(0):
                scale = Float32(1.0) / (weight_sum + Float32(1.0e-20))
                for selected in cutlass.range_constexpr(16):
                    cute.arch.store(
                        output_second + Int64(selected),
                        selected_weights[selected] * scale,
                    )
                    cute.arch.store(
                        output_ids + Int64(selected), selected_ids[selected]
                    )

        if cutlass.const_expr(self._device_slot_selection):
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                self_signal = signals[self._rank]
                graph_epoch_arrive_serialized(
                    (self_signal + Int64(_GRAPH_EPOCH_INDEX)).toint(),
                    (self_signal + Int64(_GRAPH_ARRIVED_INDEX)).toint(),
                    Uint32(grid),
                )


class _KimiTopK16Launch:
    """Select Kimi-K3's 16 routed experts in one CTA per token."""

    def __init__(self, threads: int) -> None:
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        router_logits: cute.Pointer,
        correction_bias: cute.Pointer,
        output_weights: cute.Pointer,
        output_ids: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            router_logits,
            correction_bias,
            output_weights,
            output_ids,
        ).launch(
            grid=(rows, 1, 1),
            block=(self._threads, 1, 1),
            max_number_threads=(512, 1, 1),
            min_blocks_per_mp=1,
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        router_logits: cute.Pointer,
        correction_bias: cute.Pointer,
        output_weights: cute.Pointer,
        output_ids: cute.Pointer,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        smem_alloc = cutlass.utils.SmemAllocator()

        @cute.struct
        class SharedStorage:
            selection_scores: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            unbiased_scores: cute.struct.Align[cute.struct.MemRange[Float32, 896], 16]
            reduce_keys: cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 64], 16]

        storage = smem_alloc.allocate(SharedStorage)
        selection_scores = storage.selection_scores.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        unbiased_scores = storage.unbiased_scores.get_tensor(
            cute.make_layout((896,), stride=(1,))
        )
        reduce_keys = storage.reduce_keys.get_tensor(
            cute.make_layout((64,), stride=(1,))
        )

        row_offset = Int64(bidx) * Int64(896)
        expert = Int32(tidx)
        while expert < Int32(896):
            router_value = cute.arch.load(
                router_logits + row_offset + Int64(expert), Float32
            )
            bias = cute.arch.load(correction_bias + Int64(expert), Float32)
            unbiased = Float32(1.0) / (
                Float32(1.0) + cute.math.exp(-router_value, fastmath=True)
            )
            if not cute.math.isfinite(unbiased):
                unbiased = Float32(0.0)
            selection = unbiased + bias
            if not cute.math.isfinite(selection):
                if selection > Float32(0.0):
                    selection = Float32(float("inf"))
                else:
                    selection = Float32(float("-inf"))
            # Canonicalize signed zero because packed keys distinguish -0.0
            # from +0.0 and expert ties require one deterministic ordering.
            if selection == Float32(0.0):
                selection = Float32(0.0)
            selection_scores[expert] = selection
            unbiased_scores[expert] = unbiased
            expert += Int32(self._threads)
        cute.arch.sync_threads()

        # Two-level top-16 over packed (score, expert) keys. Four warps each
        # reduce 256 experts held in registers (8 per lane); warp 0 then merges
        # the 64 survivors. The original sigmoid and sequential renormalization
        # below are unchanged, and packed keys preserve lower-ID tie-breaking.
        lane = Int32(tidx) % Int32(32)
        warp = Int32(tidx) // Int32(32)
        lane_key = cutlass.Uint64(0)
        keys = cute.make_rmem_tensor((8,), cutlass.Uint64)
        if warp < Int32(4):
            for item in cutlass.range_constexpr(8):
                expert_id = warp * Int32(256) + Int32(item * 32) + lane
                # Zero is below every valid packed key, including -infinity.
                # Reusing an exhausted expert's key would select it again.
                keys[item] = cutlass.Uint64(0)
                if expert_id < Int32(896):
                    keys[item] = _kimi_pack_key(selection_scores[expert_id], expert_id)
            _kimi_sort_desc(keys, 8)
            previous = cutlass.Uint64(0)
            for selected in cutlass.range_constexpr(16):
                if cutlass.const_expr(selected > 0):
                    head = keys[0]
                    tail_key = cutlass.Uint64(0)
                    for item in cutlass.range_constexpr(7):
                        keys[item] = _select_if_eq_u64(
                            previous, head, keys[item + 1], keys[item]
                        )
                    keys[7] = _select_if_eq_u64(previous, head, tail_key, keys[7])
                previous = _kimi_warp_max_key(keys[0])
                lane_key = _select_if_eq_u64(
                    cutlass.Uint64(lane),
                    cutlass.Uint64(selected),
                    previous,
                    lane_key,
                )
            if lane < Int32(16):
                reduce_keys[warp * Int32(16) + lane] = lane_key
        cute.arch.sync_threads()
        selected_ids = cute.make_rmem_tensor((16,), Int32)
        selected_weights = cute.make_rmem_tensor((16,), Float32)
        if warp == Int32(0):
            merge_keys = cute.make_rmem_tensor((2,), cutlass.Uint64)
            for item in cutlass.range_constexpr(2):
                merge_keys[item] = reduce_keys[Int32(item * 32) + lane]
            _kimi_sort_desc(merge_keys, 2)
            previous = cutlass.Uint64(0)
            for selected in cutlass.range_constexpr(16):
                if cutlass.const_expr(selected > 0):
                    head = merge_keys[0]
                    tail_key = cutlass.Uint64(0)
                    merge_keys[0] = _select_if_eq_u64(
                        previous, head, merge_keys[1], merge_keys[0]
                    )
                    merge_keys[1] = _select_if_eq_u64(
                        previous, head, tail_key, merge_keys[1]
                    )
                previous = _kimi_warp_max_key(merge_keys[0])
                final_expert = _kimi_key_expert(previous)
                selected_ids[selected] = final_expert
                selected_weights[selected] = unbiased_scores[final_expert]

        weight_sum = Float32(0.0)
        if Int32(tidx) == Int32(0):
            for selected in cutlass.range_constexpr(16):
                weight_sum += selected_weights[selected]

        if Int32(tidx) == Int32(0):
            output_offset = Int64(bidx) * Int64(16)
            denominator = Float32(1.0)
            if weight_sum > Float32(0.0):
                denominator = weight_sum
            scale = Float32(1.0) / denominator
            for selected in cutlass.range_constexpr(16):
                cute.arch.store(
                    output_weights + output_offset + Int64(selected),
                    selected_weights[selected] * scale,
                )
                cute.arch.store(
                    output_ids + output_offset + Int64(selected),
                    selected_ids[selected],
                )


def _pad_ptrs(values: Sequence[int], world_size: int) -> tuple[int, ...]:
    if len(values) != world_size:
        raise ValueError("pointer bundle does not match DCP world size")
    padded = [int(value) for value in values]
    padded.extend([padded[-1]] * (_MAX_RANKS - len(padded)))
    return tuple(padded)


def _slot_delta_256b(slot_delta_bytes: int) -> int:
    """Encode a signed aligned delta without narrowing address arithmetic."""

    value = int(slot_delta_bytes)
    if value == 0 or value % _SLOT_ALIGNMENT:
        raise ValueError("DCP staging slot delta must be a nonzero 256B multiple")
    units = value // _SLOT_ALIGNMENT
    if not -(1 << 31) <= units < (1 << 31):
        raise ValueError("DCP staging slot delta exceeds the 512 GiB graph ABI limit")
    return units


def _u32_ptr(value: int, *, align: int = 16) -> cute.Pointer:
    return make_ptr(Uint32, int(value), cute.AddressSpace.gmem, assumed_align=align)


def _u8_ptr(value: int) -> cute.Pointer:
    return make_ptr(Uint8, int(value), cute.AddressSpace.gmem, assumed_align=16)


def _f32_ptr(value: int) -> cute.Pointer:
    return make_ptr(Float32, int(value), cute.AddressSpace.gmem, assumed_align=4)


def _i32_ptr(value: int) -> cute.Pointer:
    return make_ptr(Int32, int(value), cute.AddressSpace.gmem, assumed_align=4)


def _lse_launcher_key(
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    device_slot_selection: bool,
) -> tuple[object, ...]:
    return (
        int(world_size),
        int(rank),
        str(dtype_name),
        int(threads),
        bool(device_slot_selection),
    )


def is_lse_reduce_scatter_prepared(
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    device_slot_selection: bool,
) -> bool:
    return (
        _lse_launcher_key(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
        )
        in _PREPARED_LSE_LAUNCHERS
    )


@program_cache
def _get_compiled_lse_reduce_scatter(
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    device_slot_selection: bool,
    pairwise: bool = False,
    hier_dcp8: bool = False,
) -> Callable:
    """Compile and retain one LSE reduce-scatter launcher specialization."""
    use_hier = bool(hier_dcp8 and int(world_size) in (4, 8) and not bool(pairwise))
    launch = _LseReduceScatterLaunch(
        world_size,
        rank,
        dtype_name,
        threads,
        device_slot_selection,
        pairwise,
        use_hier,
    )
    key = (
        int(world_size),
        int(rank),
        str(dtype_name),
        int(threads),
        bool(device_slot_selection),
    )
    cache_key = (*key, bool(pairwise), use_hier)
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    p_u32 = _u32_ptr(16, align=4)
    p_f32 = _f32_ptr(16)
    p_u8 = _u8_ptr(16)
    raw = b12x_compile(
        launch,
        p_u32,
        p_f32,
        p_u32,
        *(p_u8 for _ in range(_MAX_RANKS)),
        *(p_u32 for _ in range(_MAX_RANKS)),
        0,
        1,
        1,
        8,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_a2a.lse_reduce_scatter",
            42,
            cache_key,
            labels=(
                "world_size",
                "rank",
                "dtype",
                "threads",
                "device_slot_selection",
                "pairwise",
                "hier_dcp8",
            ),
        ),
    )

    def run(
        local_output_ptr: int,
        local_lse_ptr: int,
        output_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        lse_offset: int,
        batch: int,
        total_heads: int,
        head_dim: int,
        input_stride_batch: int,
        input_stride_head: int,
        output_stride_batch: int,
        output_stride_head: int,
        natural_log: bool,
        slot_delta_256b: int,
        blocks: int,
    ) -> None:
        """Launch the compiled LSE reduce-scatter with runtime arguments."""
        stages = _pad_ptrs(staging_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        raw(
            _u32_ptr(local_output_ptr),
            _f32_ptr(local_lse_ptr),
            _u32_ptr(output_ptr),
            *(_u8_ptr(ptr) for ptr in stages),
            *(_u32_ptr(ptr, align=4) for ptr in signals),
            int(lse_offset),
            int(batch),
            int(total_heads),
            int(head_dim),
            int(input_stride_batch),
            int(input_stride_head),
            int(output_stride_batch),
            int(output_stride_head),
            int(bool(natural_log)),
            int(slot_delta_256b),
            int(blocks),
            current_cuda_stream(),
        )

    if not pairwise:
        _PREPARED_LSE_LAUNCHERS.add(key)
    return attach_programs(run, raw)


def _gather_launcher_key(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    has_gate: bool = False,
) -> tuple[object, ...]:
    """Return the cache key for an all-gather-heads launcher."""
    return (
        int(world_size),
        int(rank),
        int(threads),
        bool(device_slot_selection),
        bool(has_gate),
    )


def is_all_gather_heads_prepared(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    has_gate: bool = False,
) -> bool:
    return (
        _gather_launcher_key(
            world_size,
            rank,
            threads,
            device_slot_selection,
            has_gate=has_gate,
        )
        in _PREPARED_GATHER_LAUNCHERS
    )


@program_cache
def _get_compiled_all_gather_heads(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    has_gate: bool = False,
) -> Callable:
    """Compile and retain one all-gather-heads launcher specialization."""
    has_gate = bool(has_gate)
    launch = _AllGatherHeadsLaunch(
        world_size,
        rank,
        threads,
        device_slot_selection,
        has_gate=has_gate,
    )
    key = (
        int(world_size),
        int(rank),
        int(threads),
        bool(device_slot_selection),
        has_gate,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    p_u32 = _u32_ptr(16, align=4)
    p_u8 = _u8_ptr(16)
    raw = b12x_compile(
        launch,
        p_u32,
        p_u32,
        p_u32,
        *(p_u8 for _ in range(_MAX_RANKS)),
        *(p_u32 for _ in range(_MAX_RANKS)),
        1,
        1,
        8,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_a2a.all_gather_heads",
            17,
            key,
            labels=(
                "world_size",
                "rank",
                "threads",
                "device_slot_selection",
                "has_gate",
            ),
        ),
    )

    def run(
        local_input_ptr: int,
        output_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        batch: int,
        local_heads: int,
        head_dim: int,
        element_size: int,
        slot_delta_256b: int,
        blocks: int,
        gate_ptr: int | None = None,
    ) -> None:
        """Launch the compiled all-gather-heads kernel with runtime arguments."""
        if has_gate and gate_ptr is None:
            raise ValueError("gated all_gather_heads requires a device gate pointer")
        if not has_gate and gate_ptr is not None:
            raise ValueError("ungated all_gather_heads does not accept a gate pointer")
        if gate_ptr is not None and gate_ptr % 4:
            raise ValueError("all_gather_heads gate pointer must be 4-byte aligned")
        row_bytes = int(head_dim) * int(element_size)
        if row_bytes % 16:
            raise ValueError("DCP gather rows must be a multiple of 16 bytes")
        packs_per_head = row_bytes // 16
        stages = _pad_ptrs(staging_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        raw(
            _u32_ptr(local_input_ptr),
            _u32_ptr(output_ptr),
            _u32_ptr(local_input_ptr if gate_ptr is None else gate_ptr, align=4),
            *(_u8_ptr(ptr) for ptr in stages),
            *(_u32_ptr(ptr, align=4) for ptr in signals),
            int(batch),
            int(local_heads),
            packs_per_head,
            int(slot_delta_256b),
            int(blocks),
            current_cuda_stream(),
        )

    _PREPARED_GATHER_LAUNCHERS.add(key)
    return attach_programs(run, raw)


def _pair_launcher_key(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    kimi_topk: bool,
    row_blocks: int = 1,
    load_batch: int = 1,
) -> tuple[object, ...]:
    """Return the cache key for a paired all-gather launcher."""
    return (
        int(world_size),
        int(rank),
        int(threads),
        bool(device_slot_selection),
        bool(kimi_topk),
        int(row_blocks),
        int(load_batch),
    )


def is_all_gather_pair_prepared(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    kimi_topk: bool = False,
    row_blocks: int = 1,
    load_batch: int = 1,
) -> bool:
    return (
        _pair_launcher_key(
            world_size,
            rank,
            threads,
            device_slot_selection,
            kimi_topk,
            row_blocks,
            load_batch,
        )
        in _PREPARED_PAIR_LAUNCHERS
    )


@program_cache
def _get_compiled_all_gather_pair(
    world_size: int,
    rank: int,
    threads: int,
    device_slot_selection: bool,
    kimi_topk: bool = False,
    row_blocks: int = 1,
    load_batch: int = 1,
) -> Callable:
    """Compile and retain one paired all-gather launcher specialization."""
    launch = _AllGatherPairLaunch(
        world_size,
        rank,
        threads,
        device_slot_selection,
        kimi_topk,
        row_blocks,
        load_batch,
    )
    key = _pair_launcher_key(
        world_size,
        rank,
        threads,
        device_slot_selection,
        kimi_topk,
        row_blocks,
        load_batch,
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=key)
    p_u32 = _u32_ptr(16, align=4)
    p_f32 = _f32_ptr(16)
    p_i32 = _i32_ptr(16)
    p_u8 = _u8_ptr(16)
    raw = b12x_compile(
        launch,
        p_u32,
        p_u32,
        p_f32,
        p_u32,
        p_f32 if kimi_topk else p_u32,
        p_i32,
        *(p_u8 for _ in range(_MAX_RANKS)),
        *(p_u32 for _ in range(_MAX_RANKS)),
        1,
        1,
        1,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            (
                "comm.pcie.dcp_a2a.all_gather_pair_kimi_topk"
                if kimi_topk
                else "comm.pcie.dcp_a2a.all_gather_pair"
            ),
            2,
            key,
            labels=(
                "world_size",
                "rank",
                "threads",
                "device_slot_selection",
                "kimi_topk",
                "row_blocks",
                "load_batch",
            ),
        ),
    )

    def run(
        local_first_ptr: int,
        local_second_ptr: int,
        correction_bias_ptr: int,
        output_first_ptr: int,
        output_second_ptr: int,
        output_ids_ptr: int,
        staging_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        batch: int,
        first_packs: int,
        second_packs: int,
        slot_delta_256b: int,
    ) -> None:
        """Launch the compiled paired all-gather kernel with runtime arguments."""
        stages = _pad_ptrs(staging_ptrs, world_size)
        signals = _pad_ptrs(signal_ptrs, world_size)
        raw(
            _u32_ptr(local_first_ptr),
            _u32_ptr(local_second_ptr),
            _f32_ptr(correction_bias_ptr),
            _u32_ptr(output_first_ptr),
            (_f32_ptr(output_second_ptr) if kimi_topk else _u32_ptr(output_second_ptr)),
            _i32_ptr(output_ids_ptr),
            *(_u8_ptr(ptr) for ptr in stages),
            *(_u32_ptr(ptr, align=4) for ptr in signals),
            int(batch),
            int(first_packs),
            int(second_packs),
            int(slot_delta_256b),
            min(int(batch), row_blocks),
            current_cuda_stream(),
        )

    _PREPARED_PAIR_LAUNCHERS.add(key)
    return attach_programs(run, raw)


def is_kimi_topk16_prepared(threads: int = 256) -> bool:
    """Report whether the Kimi top-16 launcher is prepared for ``threads``."""
    return int(threads) in _PREPARED_KIMI_TOPK_LAUNCHERS


@program_cache
def _get_compiled_kimi_topk16(threads: int = 256) -> Callable:
    """Compile and retain one Kimi top-16 launcher specialization."""
    normalized_threads = int(threads)
    if normalized_threads not in (128, 256, 512):
        raise ValueError("Kimi top-16 threads must be 128, 256, or 512")
    launch = _KimiTopK16Launch(normalized_threads)
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=(normalized_threads,),
    )
    p_f32 = _f32_ptr(16)
    p_i32 = _i32_ptr(16)
    raw = b12x_compile(
        launch,
        p_f32,
        p_f32,
        p_f32,
        p_i32,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_a2a.kimi_topk16",
            2,
            (normalized_threads,),
            labels=("threads",),
        ),
    )

    def run(
        router_logits_ptr: int,
        correction_bias_ptr: int,
        output_weights_ptr: int,
        output_ids_ptr: int,
        rows: int,
    ) -> None:
        """Launch the compiled Kimi top-16 kernel for ``rows`` router rows."""
        raw(
            _f32_ptr(router_logits_ptr),
            _f32_ptr(correction_bias_ptr),
            _f32_ptr(output_weights_ptr),
            _i32_ptr(output_ids_ptr),
            int(rows),
            current_cuda_stream(),
        )

    _PREPARED_KIMI_TOPK_LAUNCHERS.add(normalized_threads)
    return attach_programs(run, raw)


def lse_reduce_scatter(
    *,
    world_size: int,
    rank: int,
    dtype_name: str,
    threads: int,
    local_output_ptr: int,
    local_lse_ptr: int,
    output_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    lse_offset: int,
    batch: int,
    total_heads: int,
    head_dim: int,
    input_stride_batch: int,
    input_stride_head: int,
    output_stride_batch: int,
    output_stride_head: int,
    natural_log: bool,
    device_slot_selection: bool,
    slot_delta_bytes: int,
    blocks: int,
    launcher: Callable | None = None,
) -> None:
    """Reduce attention LSE values across PCIe ranks using a prepared launcher."""
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        use_hier = int(world_size) in (4, 8) and int(head_dim) == 512
        launcher = _get_compiled_lse_reduce_scatter(
            world_size,
            rank,
            dtype_name,
            threads,
            device_slot_selection,
            False,
            use_hier,
        )
        if not device_slot_selection:
            _get_compiled_lse_reduce_scatter(
                world_size,
                rank,
                dtype_name,
                threads,
                True,
                False,
                use_hier,
            )
    launcher(
        local_output_ptr,
        local_lse_ptr,
        output_ptr,
        staging_ptrs,
        signal_ptrs,
        lse_offset,
        batch,
        total_heads,
        head_dim,
        input_stride_batch,
        input_stride_head,
        output_stride_batch,
        output_stride_head,
        natural_log,
        slot_delta_256b,
        blocks,
    )


def all_gather_heads(
    *,
    world_size: int,
    rank: int,
    threads: int,
    local_input_ptr: int,
    output_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    batch: int,
    local_heads: int,
    head_dim: int,
    element_size: int,
    device_slot_selection: bool,
    slot_delta_bytes: int,
    blocks: int,
    launcher: Callable | None = None,
    gate_ptr: int | None = None,
) -> None:
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    has_gate = gate_ptr is not None
    if launcher is None:
        launcher = _get_compiled_all_gather_heads(
            world_size,
            rank,
            threads,
            device_slot_selection,
            has_gate=has_gate,
        )
        if not device_slot_selection:
            _get_compiled_all_gather_heads(
                world_size,
                rank,
                threads,
                True,
                has_gate=has_gate,
            )
    gate_kwargs = {"gate_ptr": gate_ptr} if gate_ptr is not None else {}
    launcher(
        local_input_ptr,
        output_ptr,
        staging_ptrs,
        signal_ptrs,
        batch,
        local_heads,
        head_dim,
        element_size,
        slot_delta_256b,
        blocks,
        **gate_kwargs,
    )


def all_gather_pair(
    *,
    world_size: int,
    rank: int,
    threads: int,
    local_first_ptr: int,
    local_second_ptr: int,
    output_first_ptr: int,
    output_second_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    batch: int,
    first_row_bytes: int,
    second_row_bytes: int,
    device_slot_selection: bool,
    slot_delta_bytes: int,
    launcher: Callable | None = None,
) -> None:
    if first_row_bytes % 16 or second_row_bytes % 16:
        raise ValueError("paired DCP rows must be multiples of 16 bytes")
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        launcher = _get_compiled_all_gather_pair(
            world_size,
            rank,
            threads,
            device_slot_selection,
            False,
        )
        if not device_slot_selection:
            _get_compiled_all_gather_pair(world_size, rank, threads, True, False)
    launcher(
        local_first_ptr,
        local_second_ptr,
        local_second_ptr,
        output_first_ptr,
        output_second_ptr,
        output_second_ptr,
        staging_ptrs,
        signal_ptrs,
        batch,
        first_row_bytes // 16,
        second_row_bytes // 16,
        slot_delta_256b,
    )


def all_gather_pair_kimi_topk(
    *,
    world_size: int,
    rank: int,
    local_down_ptr: int,
    local_router_ptr: int,
    correction_bias_ptr: int,
    output_down_ptr: int,
    topk_weights_ptr: int,
    topk_ids_ptr: int,
    staging_ptrs: Sequence[int],
    signal_ptrs: Sequence[int],
    device_slot_selection: bool,
    slot_delta_bytes: int,
    launcher: Callable | None = None,
) -> None:
    slot_delta_256b = _slot_delta_256b(slot_delta_bytes)
    if launcher is None:
        launcher = _get_compiled_all_gather_pair(
            world_size,
            rank,
            512,
            device_slot_selection,
            True,
        )
        if not device_slot_selection:
            _get_compiled_all_gather_pair(world_size, rank, 512, True, True)
    launcher(
        local_down_ptr,
        local_router_ptr,
        correction_bias_ptr,
        output_down_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        staging_ptrs,
        signal_ptrs,
        1,
        448 // world_size,
        224 // world_size,
        slot_delta_256b,
    )


def kimi_topk16(
    *,
    router_logits_ptr: int,
    correction_bias_ptr: int,
    output_weights_ptr: int,
    output_ids_ptr: int,
    rows: int,
    threads: int = 256,
    launcher: Callable | None = None,
) -> None:
    if launcher is None:
        launcher = _get_compiled_kimi_topk16(threads)
    launcher(
        router_logits_ptr,
        correction_bias_ptr,
        output_weights_ptr,
        output_ids_ptr,
        rows,
    )


__all__ = [
    "all_gather_heads",
    "all_gather_pair",
    "all_gather_pair_kimi_topk",
    "kimi_topk16",
    "lse_reduce_scatter",
]
