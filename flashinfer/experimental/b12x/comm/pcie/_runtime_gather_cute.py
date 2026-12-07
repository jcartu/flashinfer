"""Base launch interface and dispatch for specialized column-gather kernels."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32

from b12x._lib.compiler import KernelCompileSpec, compile as compile_kernel
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from ._dcp_a2a_cute import _MAX_BLOCKS, _AllGatherHeadsLaunch
from ._dcp_cute_common import (
    _FLAG_STRIDE,
    _MAX_RANKS,
    _load_acquire_sys_u32,
    _store_relaxed_sys_u32,
    _threadfence_sys,
)


class SelectedGather(_AllGatherHeadsLaunch):
    def __init__(self, world, rank, row_words, threads, blocks, chunks, transport):
        if world not in (2, 4, 8, 9, 10, 12, 16) or not 0 <= rank < world:
            raise ValueError("gather requires a supported TP size and rank")
        if threads not in (32, 64, 128, 256, 512):
            raise ValueError("gather requires 32, 64, 128, 256, or 512 threads")
        if transport != "barrier":
            raise ValueError("selected gather transport must be barrier")
        if row_words <= 0 or row_words % 4 or not 1 <= blocks <= 64:
            raise ValueError("gather requires aligned rows and one to 64 CTAs")
        super().__init__(world, rank, threads, True)
        self.row_words, self.blocks, self.transport = row_words, blocks, transport

    @cute.jit
    def _flag(self, signal, sender, block, value):
        slot = Int64(value % Uint32(2))
        index = (
            Int64(_MAX_BLOCKS * _MAX_RANKS)
            + (
                (slot * Int64(_MAX_BLOCKS) + Int64(block))
                * Int64(_MAX_RANKS * _FLAG_STRIDE)
            )
            + Int64(sender * _FLAG_STRIDE)
        )
        return signal + index

    @cute.jit
    def _signal_arrive(self, signals, peer: cutlass.Constexpr, block, tid):
        cute.arch.sync_threads()
        gen = Uint32(0)
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(peer)
            gen = Uint32(cute.arch.load(own, Uint32)) + Uint32(1)
            cute.arch.store(own, gen)
            _store_relaxed_sys_u32(
                self._flag(signals[peer], self._rank, block, gen), gen
            )
        return gen

    @cute.jit
    def _signal_wait(self, signals, peer: cutlass.Constexpr, block, tid, gen) -> None:
        if Int32(tid) == Int32(0):
            ready = self._flag(signals[self._rank], peer, block, gen)
            observed = _load_acquire_sys_u32(ready)
            while observed != gen:
                observed = _load_acquire_sys_u32(ready)
        cute.arch.sync_threads()

    @cute.jit
    def _pair_barrier(self, signals, peer: cutlass.Constexpr, block, tid) -> None:
        gen = self._signal_arrive(signals, peer, block, tid)
        self._signal_wait(signals, peer, block, tid, gen)

    @cute.jit
    def _switch4_barrier(self, signals, block, tid) -> None:
        cute.arch.sync_threads()
        p0, p1, p2 = (self._rank ^ 1, self._rank ^ 2, self._rank ^ 3)
        if Int32(tid) == Int32(0):
            _threadfence_sys()
            own0 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p0)
            g0 = Uint32(cute.arch.load(own0, Uint32)) + Uint32(1)
            cute.arch.store(own0, g0)
            _store_relaxed_sys_u32(self._flag(signals[p0], self._rank, block, g0), g0)

            own1 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p1)
            g1 = Uint32(cute.arch.load(own1, Uint32)) + Uint32(1)
            cute.arch.store(own1, g1)
            _store_relaxed_sys_u32(self._flag(signals[p1], self._rank, block, g1), g1)

            own2 = signals[self._rank] + Int64(block) * Int64(_MAX_RANKS) + Int64(p2)
            g2 = Uint32(cute.arch.load(own2, Uint32)) + Uint32(1)
            cute.arch.store(own2, g2)
            _store_relaxed_sys_u32(self._flag(signals[p2], self._rank, block, g2), g2)

            r0 = self._flag(signals[self._rank], p0, block, g0)
            o0 = _load_acquire_sys_u32(r0)
            while o0 != g0:
                o0 = _load_acquire_sys_u32(r0)

            r1 = self._flag(signals[self._rank], p1, block, g1)
            o1 = _load_acquire_sys_u32(r1)
            while o1 != g1:
                o1 = _load_acquire_sys_u32(r1)

            r2 = self._flag(signals[self._rank], p2, block, g2)
            o2 = _load_acquire_sys_u32(r2)
            while o2 != g2:
                o2 = _load_acquire_sys_u32(r2)
        cute.arch.sync_threads()

    @cute.jit
    def __call__(
        self,
        source: cute.Pointer,
        output: cute.Pointer,
        selector: cute.Pointer,
        stages: tuple,
        signals: tuple,
        rows: Int32,
        stride: Int64,
        offset: Int64,
        counter: Int64,
        stream: cuda.CUstream,
    ):
        self.selected(
            source, output, selector, stages, signals, rows, stride, offset, counter
        ).launch(grid=(self.blocks, 1, 1), block=(self._threads, 1, 1), stream=stream)

    @cute.kernel
    def selected(
        self, source, output, selector, stages, signals, rows, stride, offset, counter
    ):
        block, _, _ = cute.arch.block_idx()
        profile = Uint32(cute.arch.load(selector, Uint32))
        active = Int32(profile & Uint32(0xFFFF))
        if Int32(block) < active:
            self.gather(
                source,
                output,
                stages,
                signals,
                rows,
                Int32(1),
                Int32(self.row_words // 4),
                Int32(stride // Int64(256)),
                active,
            )


@program_cache(scope="preparation")
def compile_selected_gather(world, rank, row_words, threads, blocks, chunks, transport):
    if transport in (
        "recursive",
        "recursive_ready",
        "recursive_outer_first",
        "recursive_pix_last",
    ):
        from ._recursive_gather_cute import RecursiveGather

        operation = RecursiveGather(
            world,
            rank,
            row_words,
            threads,
            blocks,
            chunks,
            acknowledge_consumption=transport
            not in ("recursive_ready", "recursive_pix_last"),
            outer_first=transport == "recursive_outer_first",
            pix_last=transport == "recursive_pix_last",
        )
    elif transport == "ring":
        from ._ring_gather_cute import RingGather

        operation = RingGather(world, rank, row_words, threads, blocks, chunks)
    elif transport == "switch_push":
        from ._island_gather_cute import SwitchPushGather

        operation = SwitchPushGather(world, rank, row_words, threads, blocks, chunks)
    elif transport == "topo224_push":
        from ._island_gather_cute import Topo224PushGather

        operation = Topo224PushGather(world, rank, row_words, threads, blocks, chunks)
    elif transport in ("phased_barrier", "phased_push"):
        from ._phased_gather_cute import PhasedGather

        operation = PhasedGather(
            world,
            rank,
            row_words,
            threads,
            blocks,
            chunks,
            phase_peer_barrier=transport == "phased_barrier",
        )
    else:
        raise ValueError(f"unsupported selected gather transport {transport!r}")

    def pointer(dtype, address=16, alignment=16):
        return make_ptr(
            dtype, address, mem_space=cute.AddressSpace.gmem, assumed_align=alignment
        )

    raw = compile_kernel(
        operation,
        pointer(Uint32),
        pointer(Uint32),
        pointer(Uint32, alignment=4),
        tuple(pointer(Uint8) for _ in range(16)),
        tuple(pointer(Uint32, alignment=4) for _ in range(16)),
        Int32(1),
        Int64(256),
        Int64(0),
        Int64(512),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.selected_gather",
            25,
            (world, rank, row_words, threads, blocks, chunks, transport),
        ),
    )

    def run(source, output, selector, stages, signals, rows, stride, offset, counter):
        if len(stages) != world or len(signals) != world:
            raise ValueError("gather requires one staging and signal address per rank")
        if rows <= 0:
            raise ValueError("gather requires at least one row")
        if source % 16 or output % 16:
            raise ValueError("gather requires 16-byte aligned input and output")
        if (
            source < output + rows * row_words * world * 4
            and output < source + rows * row_words * 4
        ):
            raise ValueError("gather requires disjoint input and output")
        raw(
            pointer(Uint32, source),
            pointer(Uint32, output),
            pointer(Uint32, selector, 4),
            tuple(pointer(Uint8, address) for address in (tuple(stages) * 16)[:16]),
            tuple(
                pointer(Uint32, address, 4) for address in (tuple(signals) * 16)[:16]
            ),
            Int32(rows),
            Int64(stride),
            Int64(offset),
            Int64(counter),
            current_cuda_stream(),
        )

    return attach_programs(run, raw)
