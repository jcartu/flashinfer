"""Standalone warp-specialized dense K3 MLA forward kernel."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float32, Float64, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.intrinsics.memory import (
    elem_offset_2d_i64,
    elem_offset_3d_i64,
    get_ptr_as_int64,
    shared_ptr_to_u32,
    st_global_f32,
)

from ._io import issue_dense_page_gather
from ._layout import (
    CANDIDATES_PER_CHUNK,
    HEADS_PER_TILE,
    MATH_WARPS_PER_QUERY,
    SmemLayout,
    get_shared_storage_cls,
    make_smem_layout,
)
from ._math import (
    mask_and_scale,
    online_softmax,
    pv_bf16,
    pv_fp8,
    qk_bf16,
    qk_fp8,
    stage_absorbed_query,
    write_partial_or_final,
)
from .planner import _MAX_GRID_YZ, _MAX_INT32, _require_exact_bool, _require_exact_int


@dsl_user_op
def _exit_thread(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "exit;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class DenseMlaMetadataCheckKernel:
    """Validate batch prefix sums and per-request page tables once per invocation."""

    def __init__(
        self,
        *,
        page_size: int,
        window_size: int | None = None,
        causal: bool = True,
    ):
        page_size = _require_exact_int("page_size", page_size)
        causal = _require_exact_bool("causal", causal)
        if window_size is not None:
            window_size = _require_exact_int("window_size", window_size)
            if window_size <= 0 or window_size > _MAX_INT32:
                raise ValueError("window_size must be positive or None")
        if (
            page_size <= 0
            or page_size > _MAX_INT32
            or (page_size != 1 and page_size % 16)
        ):
            raise ValueError("page_size must be 1 or a positive multiple of 16")
        self.page_size = page_size
        self.window_size = window_size
        self.causal = causal
        self.num_warps = 4
        self.block_threads = self.num_warps * 32

    def _get_shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "warp_val": cute.struct.Align[
                cute.struct.MemRange[Int32, self.num_warps],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        meta_status: cute.Tensor,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        num_cache_pages: Int32,
        page_table_width: Int32,
        max_cache_tokens: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            meta_status,
            page_table_stride,
            total_q,
            batch,
            num_cache_pages,
            page_table_width,
            max_cache_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.block_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        meta_status: cute.Tensor,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        num_cache_pages: Int32,
        page_table_width: Int32,
        max_cache_tokens: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp = tid >> Int32(5)
        cta_id = Int32(cute.arch.block_idx()[0])
        grid_dim = Int32(cute.arch.grid_dim()[0])

        if (
            total_q < Int32(1)
            or batch < Int32(1)
            or num_cache_pages < Int32(1)
            or page_table_width < Int32(1)
            or max_cache_tokens < Int32(1)
        ):
            _exit_thread()

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        sWarp = storage.warp_val.get_tensor(
            cute.make_layout((self.num_warps,), stride=(1,))
        )

        total_q64 = Int64(total_q)
        batch64 = Int64(batch)
        block_stride64 = Int64(self.block_threads)
        num_pages64 = Int64(num_cache_pages)

        # CTA 0 validates cu_seqlens_q monotonicity and bounds once for the batch.
        if cta_id == Int32(0):
            bad_cu_local = Int32(0)
            cu0_64 = Int64(cu_seqlens_q[Int32(0)])
            cu_last64 = Int64(cu_seqlens_q[batch])
            if tid == Int32(0):
                if cu0_64 != Int64(0) or cu_last64 < Int64(0) or cu_last64 > total_q64:
                    bad_cu_local = Int32(1)
            r_chk64 = Int64(tid)
            while r_chk64 < batch64:
                r_i32 = Int32(r_chk64)
                c0_64 = Int64(cu_seqlens_q[r_i32])
                c1_64 = Int64(cu_seqlens_q[r_i32 + Int32(1)])
                if c0_64 < Int64(0) or c1_64 < c0_64 or c1_64 > total_q64:
                    bad_cu_local = Int32(1)
                r_chk64 += block_stride64
            warp_bad_cu = cute.arch.warp_reduction_sum(bad_cu_local)
            if lane == Int32(0):
                sWarp[warp] = warp_bad_cu
            cute.arch.barrier()
            if tid == Int32(0):
                cta_bad_cu = Int32(0)
                for w_idx in cutlass.range_constexpr(self.num_warps):
                    cta_bad_cu = cta_bad_cu | sWarp[w_idx]
                meta_status[Int32(0)] = cutlass.select_(
                    cta_bad_cu != Int32(0), Int32(1), Int32(0)
                )
            cute.arch.barrier()

        # Compact thread-per-request mode for short-page large batches (avoids
        # launching one full CTA per single-page request).
        if grid_dim < batch:
            req = cta_id * Int32(self.block_threads) + tid
            grid_threads = grid_dim * Int32(self.block_threads)
            while req < batch:
                c0_64 = Int64(cu_seqlens_q[req])
                c1_64 = Int64(cu_seqlens_q[req + Int32(1)])
                q_len64 = c1_64 - c0_64
                cache_len64 = Int64(cache_seqlens[req])
                req_invalid = Int32(0)
                if (
                    c0_64 < Int64(0)
                    or c1_64 < c0_64
                    or c1_64 > total_q64
                    or cache_len64 < Int64(0)
                    or cache_len64 > Int64(max_cache_tokens)
                ):
                    req_invalid = Int32(1)
                if req_invalid == Int32(0) and cache_len64 == Int64(0):
                    meta_status[Int32(1) + req] = Int32(0)
                else:
                    if cutlass.const_expr(self.causal):
                        if req_invalid == Int32(0) and cache_len64 < q_len64:
                            req_invalid = Int32(1)
                    needed_pages64 = (cache_len64 + Int64(self.page_size - 1)) // Int64(
                        self.page_size
                    )
                    if req_invalid == Int32(0) and needed_pages64 > Int64(
                        page_table_width
                    ):
                        req_invalid = Int32(1)
                    if req_invalid != Int32(0):
                        meta_status[Int32(1) + req] = Int32(-1)
                    else:
                        first_page64 = Int64(0)
                        if cutlass.const_expr(self.window_size is not None):
                            first_vis_end64 = cache_len64 - q_len64 + Int64(1)
                            if first_vis_end64 < Int64(0):
                                first_vis_end64 = Int64(0)
                            if first_vis_end64 > cache_len64:
                                first_vis_end64 = cache_len64
                            vis_begin64 = first_vis_end64 - Int64(self.window_size)
                            if vis_begin64 > Int64(0):
                                first_page64 = vis_begin64 // Int64(self.page_size)
                        first_bad = Int32(needed_pages64)
                        req_pt_base = Int64(req) * page_table_stride
                        p64 = first_page64
                        while p64 < needed_pages64:
                            pid64 = Int64(page_table[req_pt_base + p64])
                            if pid64 < Int64(0) or pid64 >= num_pages64:
                                first_bad = Int32(p64)
                                p64 = needed_pages64
                            else:
                                p64 += Int64(1)
                        meta_status[Int32(1) + req] = first_bad
                req += grid_threads
            _exit_thread()

        # CTA-per-request mode: each CTA scans its request's visible page range
        # in parallel and records the earliest invalid page index.
        if cta_id >= batch:
            _exit_thread()
        request = cta_id
        c0_64 = Int64(cu_seqlens_q[request])
        c1_64 = Int64(cu_seqlens_q[request + Int32(1)])
        q_len64 = c1_64 - c0_64
        cache_len64 = Int64(cache_seqlens[request])

        req_invalid = Int32(0)
        if (
            c0_64 < Int64(0)
            or c1_64 < c0_64
            or c1_64 > total_q64
            or cache_len64 < Int64(0)
            or cache_len64 > Int64(max_cache_tokens)
        ):
            req_invalid = Int32(1)
        if req_invalid == Int32(0) and cache_len64 == Int64(0):
            if tid == Int32(0):
                meta_status[Int32(1) + request] = Int32(0)
            _exit_thread()

        if cutlass.const_expr(self.causal):
            if req_invalid == Int32(0) and cache_len64 < q_len64:
                req_invalid = Int32(1)

        needed_pages64 = (cache_len64 + Int64(self.page_size - 1)) // Int64(
            self.page_size
        )
        if req_invalid == Int32(0) and needed_pages64 > Int64(page_table_width):
            req_invalid = Int32(1)

        if req_invalid != Int32(0):
            if tid == Int32(0):
                meta_status[Int32(1) + request] = Int32(-1)
            _exit_thread()

        first_page64 = Int64(0)
        if cutlass.const_expr(self.window_size is not None):
            first_vis_end64 = cache_len64 - q_len64 + Int64(1)
            if first_vis_end64 < Int64(0):
                first_vis_end64 = Int64(0)
            if first_vis_end64 > cache_len64:
                first_vis_end64 = cache_len64
            vis_begin64 = first_vis_end64 - Int64(self.window_size)
            if vis_begin64 > Int64(0):
                first_page64 = vis_begin64 // Int64(self.page_size)

        needed_pages_i32 = Int32(needed_pages64)
        local_first_bad = needed_pages_i32
        req_pt_base = Int64(request) * page_table_stride
        p_chk64 = first_page64 + Int64(tid)
        while p_chk64 < needed_pages64:
            pid64 = Int64(page_table[req_pt_base + p_chk64])
            if pid64 < Int64(0) or pid64 >= num_pages64:
                p_i32 = Int32(p_chk64)
                if p_i32 < local_first_bad:
                    local_first_bad = p_i32
            p_chk64 += block_stride64

        for offset in (16, 8, 4, 2, 1):
            other = cute.arch.shuffle_sync_bfly(local_first_bad, offset=offset)
            local_first_bad = Int32(
                cutlass.select_(other < local_first_bad, other, local_first_bad)
            )
        if lane == Int32(0):
            sWarp[warp] = local_first_bad
        cute.arch.barrier()
        if tid == Int32(0):
            cta_first_bad = needed_pages_i32
            for w_idx in cutlass.range_constexpr(self.num_warps):
                val = sWarp[w_idx]
                cta_first_bad = Int32(
                    cutlass.select_(val < cta_first_bad, val, cta_first_bad)
                )
            meta_status[Int32(1) + request] = cta_first_bad


class DenseMlaForwardKernel:
    """A K3-specialized dense page traversal and attention pipeline.

    Callers must launch ``DenseMlaMetadataCheckKernel`` beforehand on the same
    stream to populate ``meta_status``.
    """

    def __init__(
        self,
        *,
        layout: SmemLayout,
        page_size: int,
        num_heads: int,
        num_splits: int,
        chunks_per_split: int,
        query_tile: int,
        fp8: bool,
        qk_dim: int,
        value_dim: int,
        window_size: int | None,
        causal: bool = True,
    ):
        if not isinstance(layout, SmemLayout):
            raise TypeError("layout must be SmemLayout")
        page_size = _require_exact_int("page_size", page_size)
        num_heads = _require_exact_int("num_heads", num_heads)
        num_splits = _require_exact_int("num_splits", num_splits)
        chunks_per_split = _require_exact_int("chunks_per_split", chunks_per_split)
        query_tile = _require_exact_int("query_tile", query_tile)
        fp8 = _require_exact_bool("fp8", fp8)
        qk_dim = _require_exact_int("qk_dim", qk_dim)
        value_dim = _require_exact_int("value_dim", value_dim)
        causal = _require_exact_bool("causal", causal)
        if window_size is not None:
            window_size = _require_exact_int("window_size", window_size)
            if window_size <= 0 or window_size > _MAX_INT32:
                raise ValueError("window_size must be positive or None")
        if (
            page_size <= 0
            or page_size > _MAX_INT32
            or (page_size != 1 and page_size % 16)
        ):
            raise ValueError("page_size must be 1 or a positive multiple of 16")
        if not 1 <= num_heads <= _MAX_GRID_YZ:
            raise ValueError(f"num_heads must be in [1, {_MAX_GRID_YZ}]")
        if not 1 <= num_splits <= _MAX_GRID_YZ:
            raise ValueError(f"num_splits must be in [1, {_MAX_GRID_YZ}]")
        if chunks_per_split <= 0:
            raise ValueError("chunks_per_split must be positive")
        if query_tile not in (1, 2, 4):
            raise ValueError("query_tile must be 1, 2, or 4")
        if (qk_dim, value_dim) not in ((576, 512), (1088, 1024)):
            raise ValueError("unsupported (qk_dim, value_dim) geometry")
        expected_layout = make_smem_layout(
            query_tile=query_tile, fp8=fp8, qk_dim=qk_dim
        )
        if layout != expected_layout:
            raise ValueError(
                "layout does not match (query_tile, fp8, qk_dim) specialization"
            )
        self.layout = layout
        self.page_size = page_size
        self.num_heads = num_heads
        self.head_tiles = (self.num_heads + HEADS_PER_TILE - 1) // HEADS_PER_TILE
        self.num_splits = num_splits
        self.chunks_per_split = chunks_per_split
        self.query_tile = query_tile
        self.fp8 = fp8
        self.qk_dim = qk_dim
        self.value_dim = value_dim
        self.window_size = window_size
        self.causal = causal
        self.kv_stages = int(layout.kv_stages)
        self.math_warps = MATH_WARPS_PER_QUERY * self.query_tile
        self.math_threads = self.math_warps * 32
        self.block_threads = self.math_threads + 32

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        meta_status: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        kv_scale: cute.Tensor,
        q_scale: cute.Tensor,
        sm_scale: Float32,
        q_stride_row_bytes: Int64,
        q_stride_head_bytes: Int64,
        page_stride_bytes: Int64,
        cache_record_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        active_splits: Int32,
        num_cache_pages: Int32,
        page_table_width: Int32,
        max_cache_tokens: Int32,
        stream: cuda.CUstream,
    ):
        query_tiles = (total_q + Int32(self.query_tile - 1)) // Int32(self.query_tile)
        self.kernel(
            q_bytes,
            cache_bytes,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            meta_status,
            output,
            final_lse,
            partial_output,
            partial_lse,
            kv_scale,
            q_scale,
            sm_scale,
            q_stride_row_bytes,
            q_stride_head_bytes,
            page_stride_bytes,
            cache_record_stride_bytes,
            page_table_stride,
            total_q,
            batch,
            active_splits,
            num_cache_pages,
            page_table_width,
            max_cache_tokens,
        ).launch(
            grid=(query_tiles, self.head_tiles, active_splits),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def _run_math_group(
        self,
        q_smem_addr: Int32,
        kv_smem_addr: Int32,
        reduce_max_addr: Int32,
        reduce_sum_addr: Int32,
        weight_scale_addr: Int32,
        weight_addr: Int32,
        mbar_base,
        active_chunks: Int32,
        split_first_chunk: Int32,
        visible_begin: Int32,
        visible_end: Int32,
        query_row: Int32,
        head_base: Int32,
        split: Int32,
        active_splits: Int32,
        local_warp: Int32,
        lane: Int32,
        local_tid: Int32,
        query_valid: Int32,
        row_in_bounds: Int32,
        score_scale: Float64,
        value_scale: Float32,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        *,
        barrier_id: cutlass.Constexpr,
    ):
        accumulator_fragment = cute.make_rmem_tensor(self.value_dim // 16, Float32)
        global_max_fragment = cute.make_rmem_tensor(2, Float32)
        global_sum_fragment = cute.make_rmem_tensor(2, Float32)
        for idx in cutlass.range_constexpr(self.value_dim // 16):
            accumulator_fragment[idx] = Float32(0.0)
        global_max_fragment[0] = Float32(-Float32.inf)
        global_max_fragment[1] = Float32(-Float32.inf)
        global_sum_fragment[0] = Float32(0.0)
        global_sum_fragment[1] = Float32(0.0)

        consumer_phase = Int32(0)
        consumer_index = Int32(0)
        kv_buffer_bytes = Int32(CANDIDATES_PER_CHUNK * self.layout.record_stride_bytes)

        for local_chunk in cutlass.range(active_chunks, unroll=1):
            chunk = split_first_chunk + Int32(local_chunk)
            chunk_begin = chunk * Int32(CANDIDATES_PER_CHUNK)
            buffer = Int32(0)
            if cutlass.const_expr(self.kv_stages == 2):
                buffer = Int32(local_chunk) & Int32(1)
            kv_buffer_addr = kv_smem_addr + buffer * kv_buffer_bytes
            cute.arch.mbarrier_wait(
                mbar_base + consumer_index,
                phase=consumer_phase,
            )
            cute.arch.barrier(
                barrier_id=barrier_id,
                number_of_threads=128,
            )

            if query_valid != Int32(0) and chunk_begin < visible_end:
                accumulator = [
                    [
                        accumulator_fragment[tile * 2],
                        accumulator_fragment[tile * 2 + 1],
                    ]
                    for tile in range(self.value_dim // 32)
                ]
                global_max = [
                    global_max_fragment[0],
                    global_max_fragment[1],
                ]
                global_sum = [
                    global_sum_fragment[0],
                    global_sum_fragment[1],
                ]
                qk = [
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                ]
                if cutlass.const_expr(self.fp8):
                    qk = qk_fp8(
                        qk,
                        q_smem_addr,
                        kv_buffer_addr,
                        local_warp,
                        lane,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        qk_dim=self.qk_dim,
                    )
                else:
                    qk = qk_bf16(
                        qk,
                        q_smem_addr,
                        kv_buffer_addr,
                        local_warp,
                        lane,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        qk_dim=self.qk_dim,
                    )
                qk = mask_and_scale(
                    qk,
                    chunk_begin,
                    visible_begin,
                    visible_end,
                    score_scale,
                    local_warp,
                    lane,
                    fp8=self.fp8,
                )
                probability = [
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                ]
                probability, warp_scale0, warp_scale1 = online_softmax(
                    qk,
                    probability,
                    accumulator,
                    global_max,
                    global_sum,
                    reduce_max_addr,
                    reduce_sum_addr,
                    local_warp,
                    lane,
                    local_tid,
                    barrier_id=barrier_id,
                    value_dim=self.value_dim,
                )
                weights = [
                    probability[0] * warp_scale0,
                    probability[1] * warp_scale1,
                    probability[2] * warp_scale0,
                    probability[3] * warp_scale1,
                ]
                if cutlass.const_expr(self.fp8):
                    accumulator = pv_fp8(
                        weights,
                        accumulator,
                        kv_buffer_addr,
                        weight_scale_addr,
                        weight_addr,
                        chunk_begin,
                        visible_begin,
                        visible_end,
                        local_warp,
                        lane,
                        local_tid,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        barrier_id=barrier_id,
                        value_dim=self.value_dim,
                    )
                else:
                    accumulator = pv_bf16(
                        weights,
                        accumulator,
                        kv_buffer_addr,
                        weight_addr,
                        chunk_begin,
                        visible_begin,
                        visible_end,
                        local_warp,
                        lane,
                        record_stride_bytes=self.layout.record_stride_bytes,
                        barrier_id=barrier_id,
                        value_dim=self.value_dim,
                    )
                for tile in cutlass.range_constexpr(self.value_dim // 32):
                    accumulator_fragment[tile * 2] = accumulator[tile][0]
                    accumulator_fragment[tile * 2 + 1] = accumulator[tile][1]
                global_max_fragment[0] = global_max[0]
                global_max_fragment[1] = global_max[1]
                global_sum_fragment[0] = global_sum[0]
                global_sum_fragment[1] = global_sum[1]

            cute.arch.fence_view_async_shared()
            cute.arch.barrier(
                barrier_id=barrier_id,
                number_of_threads=128,
            )
            if local_tid == Int32(0):
                cute.arch.mbarrier_arrive(
                    mbar_base + Int32(self.kv_stages) + consumer_index
                )
            consumer_index += Int32(1)
            if consumer_index == Int32(self.kv_stages):
                consumer_index = Int32(0)
                consumer_phase ^= Int32(1)

        accumulator = [
            [
                accumulator_fragment[tile * 2],
                accumulator_fragment[tile * 2 + 1],
            ]
            for tile in range(self.value_dim // 32)
        ]
        global_max = [
            global_max_fragment[0],
            global_max_fragment[1],
        ]
        global_sum = [
            global_sum_fragment[0],
            global_sum_fragment[1],
        ]
        if cutlass.const_expr(self.num_splits > 1):
            if active_splits > Int32(1):
                write_partial_or_final(
                    accumulator,
                    global_max,
                    global_sum,
                    partial_output,
                    partial_lse,
                    query_row,
                    head_base,
                    split,
                    local_warp,
                    lane,
                    value_scale,
                    row_in_bounds,
                    num_heads=self.num_heads,
                    has_splits=True,
                    fp8=self.fp8,
                    ln2=0.6931471805599453,
                    value_dim=self.value_dim,
                )
            else:
                write_partial_or_final(
                    accumulator,
                    global_max,
                    global_sum,
                    output,
                    final_lse,
                    query_row,
                    head_base,
                    split,
                    local_warp,
                    lane,
                    value_scale,
                    row_in_bounds,
                    num_heads=self.num_heads,
                    has_splits=False,
                    fp8=self.fp8,
                    ln2=0.6931471805599453,
                    value_dim=self.value_dim,
                )
        else:
            write_partial_or_final(
                accumulator,
                global_max,
                global_sum,
                output,
                final_lse,
                query_row,
                head_base,
                split,
                local_warp,
                lane,
                value_scale,
                row_in_bounds,
                num_heads=self.num_heads,
                has_splits=False,
                fp8=self.fp8,
                ln2=0.6931471805599453,
                value_dim=self.value_dim,
            )

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        page_table: cute.Tensor,
        cache_seqlens: cute.Tensor,
        cu_seqlens_q: cute.Tensor,
        meta_status: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        kv_scale: cute.Tensor,
        q_scale: cute.Tensor,
        sm_scale: Float32,
        q_stride_row_bytes: Int64,
        q_stride_head_bytes: Int64,
        page_stride_bytes: Int64,
        cache_record_stride_bytes: Int64,
        page_table_stride: Int64,
        total_q: Int32,
        batch: Int32,
        active_splits: Int32,
        num_cache_pages: Int32,
        page_table_width: Int32,
        max_cache_tokens: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp = tid >> Int32(5)
        query_tile_index, head_tile, split = cute.arch.block_idx()
        query_tile_index = Int32(query_tile_index)
        head_tile = Int32(head_tile)
        split = Int32(split)
        query_start = query_tile_index * Int32(self.query_tile)
        head_base = head_tile * Int32(HEADS_PER_TILE)

        if (
            active_splits < Int32(1)
            or active_splits > Int32(self.num_splits)
            or total_q < Int32(1)
            or batch < Int32(1)
            or num_cache_pages < Int32(1)
            or page_table_width < Int32(1)
            or max_cache_tokens < Int32(1)
        ):
            _exit_thread()

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(get_shared_storage_cls(self.layout))
        num_warps_total = self.math_warps + 1
        sBadWarp = storage.bad_warp.get_tensor(
            cute.make_layout((num_warps_total,), stride=(1,))
        )

        # Read batch-level cu_seqlens_q validity computed once by the metadata check kernel.
        cta_bad_cu = Int32(meta_status[Int32(0)])
        cu_last64 = Int64(cu_seqlens_q[batch])

        active_chunks = Int32(0)
        split_first_chunk = Int32(0)
        request = Int32(0)
        query_begin = Int32(0)
        query_end = Int32(0)
        query_length = Int32(0)
        cache_length = Int32(0)
        visible_valid_begin = Int32(0)
        visible_valid_end = Int32(0)

        if cta_bad_cu == Int32(0) and Int64(query_start) < cu_last64:
            if cutlass.const_expr(self.query_tile == 1):
                lower = Int32(0)
                upper = batch
                while lower + Int32(1) < upper:
                    middle = (lower + upper) // Int32(2)
                    if query_start >= Int32(cu_seqlens_q[middle]):
                        lower = middle
                    else:
                        upper = middle
                request = lower
            query_begin = Int32(cu_seqlens_q[request])
            query_end = Int32(cu_seqlens_q[request + Int32(1)])
            query_length = query_end - query_begin
            cache_length = Int32(cache_seqlens[request])
            req_first_bad = Int32(meta_status[Int32(1) + request])

            # Compute this tile's exact visible token interval using the last live
            # query row in the tile so future invalid pages never taint earlier
            # causal tiles.
            cta_bad_page = Int32(0)
            first_valid_chunk = Int32(0)
            valid_chunks = Int32(0)
            if req_first_bad < Int32(0):
                cta_bad_page = Int32(1)
            elif cache_length > Int32(0):
                tile_last_row = query_start + Int32(self.query_tile) - Int32(1)
                if tile_last_row >= query_end:
                    tile_last_row = query_end - Int32(1)
                if tile_last_row >= total_q:
                    tile_last_row = total_q - Int32(1)
                tile_last_local_q = tile_last_row - query_begin

                visible_chunks_begin = Int32(0)
                if cutlass.const_expr(self.causal):
                    visible_chunks_end = (
                        cache_length - query_length + tile_last_local_q + Int32(1)
                    )
                    if visible_chunks_end < Int32(0):
                        visible_chunks_end = Int32(0)
                    if visible_chunks_end > cache_length:
                        visible_chunks_end = cache_length
                else:
                    visible_chunks_end = cache_length

                if cutlass.const_expr(self.window_size is not None):
                    tile_first_local_q = query_start - query_begin
                    first_row_vis_end = (
                        cache_length - query_length + tile_first_local_q + Int32(1)
                    )
                    if first_row_vis_end < Int32(0):
                        first_row_vis_end = Int32(0)
                    if first_row_vis_end > cache_length:
                        first_row_vis_end = cache_length
                    visible_chunks_begin = first_row_vis_end - Int32(self.window_size)
                    if visible_chunks_begin < Int32(0):
                        visible_chunks_begin = Int32(0)
                    first_valid_chunk = visible_chunks_begin // Int32(
                        CANDIDATES_PER_CHUNK
                    )

                visible_valid_begin = visible_chunks_begin
                visible_valid_end = visible_chunks_end
                valid_chunks64 = (
                    Int64(visible_chunks_end) + Int64(CANDIDATES_PER_CHUNK - 1)
                ) // Int64(CANDIDATES_PER_CHUNK)
                valid_chunks = Int32(valid_chunks64)

                if visible_chunks_end > visible_chunks_begin:
                    tile_first_page = visible_chunks_begin // Int32(self.page_size)
                    tile_last_page = (visible_chunks_end - Int32(1)) // Int32(
                        self.page_size
                    )
                    if req_first_bad > tile_last_page:
                        cta_bad_page = Int32(0)
                    elif req_first_bad >= tile_first_page:
                        cta_bad_page = Int32(1)
                    elif cutlass.const_expr(self.window_size is not None):
                        # Only reachable when a malformed page precedes this tile's
                        # sliding window; verify the tile's own window pages directly.
                        bad_page_local = Int32(0)
                        first_page64 = Int64(tile_first_page)
                        last_page64 = Int64(tile_last_page)
                        p_chk64 = first_page64 + Int64(tid)
                        req_pt_base = Int64(request) * page_table_stride
                        num_pages64 = Int64(num_cache_pages)
                        block_stride64 = Int64(self.block_threads)
                        while p_chk64 <= last_page64:
                            pid64 = Int64(page_table[req_pt_base + p_chk64])
                            if pid64 < Int64(0) or pid64 >= num_pages64:
                                bad_page_local = Int32(1)
                            p_chk64 += block_stride64
                        warp_bad_page = cute.arch.warp_reduction_sum(bad_page_local)
                        if lane == Int32(0):
                            sBadWarp[warp] = warp_bad_page
                        cute.arch.barrier()
                        for w_idx in cutlass.range_constexpr(num_warps_total):
                            cta_bad_page = cta_bad_page | sBadWarp[w_idx]

            if (
                cta_bad_page == Int32(0)
                and visible_valid_end > visible_valid_begin
                and valid_chunks > first_valid_chunk
            ):
                # Spread each request's visible chunks over every launched split. The
                # capture-static count is sized for the planned capacity, so fixed
                # capacity-sized ranges would leave short contexts on a few CTAs.
                chunks_per_split = Int32(
                    (
                        Int64(valid_chunks - first_valid_chunk)
                        + Int64(active_splits)
                        - Int64(1)
                    )
                    // Int64(active_splits)
                )
                if chunks_per_split < Int32(1):
                    chunks_per_split = Int32(1)
                split_first_chunk = first_valid_chunk + split * chunks_per_split
                split_last_chunk = split_first_chunk + chunks_per_split
                if split_last_chunk > valid_chunks:
                    split_last_chunk = valid_chunks
                active_chunks = split_last_chunk - split_first_chunk
                if active_chunks < Int32(0):
                    active_chunks = Int32(0)

        if active_chunks == Int32(0):
            # Without a split merge this CTA owns the final output, including an empty row.
            # Publishing only -inf LSE would leave the previous replay's vector visible.
            if active_splits == Int32(1):
                value = tid
                while value < Int32(self.query_tile * HEADS_PER_TILE * self.value_dim):
                    query_slot = value // Int32(HEADS_PER_TILE * self.value_dim)
                    local_value = value % Int32(HEADS_PER_TILE * self.value_dim)
                    local_head = local_value // Int32(self.value_dim)
                    dimension = local_value % Int32(self.value_dim)
                    query_row = query_start + query_slot
                    if query_row < total_q and head_base + local_head < Int32(
                        self.num_heads
                    ):
                        out_off = elem_offset_3d_i64(
                            output, query_row, head_base + local_head, dimension
                        )
                        cute.make_tensor(
                            output.iterator + out_off,
                            cute.make_layout((1,), stride=(1,)),
                        )[Int32(0)] = BFloat16(0.0)
                    value += Int32(self.block_threads)
            entry = tid
            while entry < Int32(self.query_tile * HEADS_PER_TILE):
                query_slot = entry // Int32(HEADS_PER_TILE)
                local_head = entry - query_slot * Int32(HEADS_PER_TILE)
                query_row = query_start + query_slot
                if query_row < total_q and head_base + local_head < Int32(
                    self.num_heads
                ):
                    head_idx = head_base + local_head
                    if cutlass.const_expr(self.num_splits > 1):
                        if active_splits > Int32(1):
                            plse_off = elem_offset_3d_i64(
                                partial_lse, query_row, head_idx, split
                            )
                            st_global_f32(
                                get_ptr_as_int64(partial_lse, plse_off),
                                Float32(-Float32.inf),
                            )
                        else:
                            flse_off = elem_offset_2d_i64(
                                final_lse, query_row, head_idx
                            )
                            st_global_f32(
                                get_ptr_as_int64(final_lse, flse_off),
                                Float32(-Float32.inf),
                            )
                    else:
                        flse_off = elem_offset_2d_i64(final_lse, query_row, head_idx)
                        st_global_f32(
                            get_ptr_as_int64(final_lse, flse_off),
                            Float32(-Float32.inf),
                        )
                entry += Int32(self.block_threads)
            _exit_thread()

        q_smem_addr = shared_ptr_to_u32(storage.q.data_ptr())
        kv_smem_addr = shared_ptr_to_u32(storage.kv.data_ptr())
        reduce_smem_addr = shared_ptr_to_u32(storage.reduce.data_ptr())
        weight_scale_smem_addr = shared_ptr_to_u32(storage.weight_scale.data_ptr())
        weight_smem_addr = shared_ptr_to_u32(storage.weight.data_ptr())
        mbar_base = storage.mbar.data_ptr()

        if tid == Int32(0):
            for stage in cutlass.range_constexpr(self.kv_stages):
                cute.arch.mbarrier_init(mbar_base + stage, Int32(1))
                cute.arch.mbarrier_init(
                    mbar_base + Int32(self.kv_stages + stage),
                    Int32(self.query_tile),
                )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp == Int32(self.math_warps):
            io_lane = lane
            producer_phase = Int32(1)
            producer_index = Int32(0)
            kv_buffer_bytes = Int32(
                CANDIDATES_PER_CHUNK * self.layout.record_stride_bytes
            )
            for local_chunk in cutlass.range(active_chunks, unroll=1):
                chunk = split_first_chunk + Int32(local_chunk)
                token_begin = chunk * Int32(CANDIDATES_PER_CHUNK)
                buffer = Int32(0)
                if cutlass.const_expr(self.kv_stages == 2):
                    buffer = Int32(local_chunk) & Int32(1)
                cute.arch.mbarrier_wait(
                    mbar_base + Int32(self.kv_stages) + producer_index,
                    phase=producer_phase,
                )
                issue_dense_page_gather(
                    cache_bytes,
                    page_table,
                    kv_smem_addr + buffer * kv_buffer_bytes,
                    mbar_base + buffer,
                    request,
                    token_begin,
                    visible_valid_begin,
                    visible_valid_end,
                    io_lane,
                    page_stride_bytes,
                    cache_record_stride_bytes,
                    page_table_stride,
                    page_size=self.page_size,
                    record_bytes=self.layout.record_bytes,
                    record_stride_bytes=self.layout.record_stride_bytes,
                )
                producer_index += Int32(1)
                if producer_index == Int32(self.kv_stages):
                    producer_index = Int32(0)
                    producer_phase ^= Int32(1)
        else:
            stage_absorbed_query(
                q_bytes,
                q_smem_addr,
                query_start,
                head_base,
                total_q,
                tid,
                q_stride_row_bytes,
                q_stride_head_bytes,
                num_heads=self.num_heads,
                query_tile=self.query_tile,
                record_bytes=self.layout.record_bytes,
                record_stride_bytes=self.layout.record_stride_bytes,
                math_threads=self.math_threads,
            )
            group = warp // Int32(MATH_WARPS_PER_QUERY)
            local_warp = warp - group * Int32(MATH_WARPS_PER_QUERY)
            local_tid = local_warp * Int32(32) + lane
            query_row = query_start + group
            row_in_bounds = cutlass.select_(query_row < total_q, Int32(1), Int32(0))
            query_valid = Int32(1)
            if (
                query_row >= total_q
                or query_row < query_begin
                or query_row >= query_end
            ):
                query_valid = Int32(0)
            local_query = query_row - query_begin
            visible_end = cache_length - query_length + local_query + Int32(1)
            if visible_end < Int32(0):
                visible_end = Int32(0)
            if visible_end > cache_length:
                visible_end = cache_length
            visible_begin = Int32(0)
            if cutlass.const_expr(self.window_size is not None):
                visible_begin = visible_end - Int32(self.window_size)
                if visible_begin < Int32(0):
                    visible_begin = Int32(0)

            if cutlass.const_expr(not self.causal):
                visible_end = cache_length

            score_scale = Float64(sm_scale)
            value_scale = Float32(1.0)
            if cutlass.const_expr(self.fp8):
                value_scale = Float32(kv_scale[Int32(0)])
                score_scale = (
                    Float64(sm_scale)
                    * Float64(value_scale)
                    * Float64(q_scale[Int32(0)])
                )

            group_q_addr = q_smem_addr + group * Int32(
                HEADS_PER_TILE * self.layout.record_stride_bytes
            )
            group_reduce_addr = reduce_smem_addr + group * Int32(
                self.layout.reduce_group_bytes
            )
            reduce_max_addr = group_reduce_addr
            reduce_sum_addr = group_reduce_addr + Int32(
                MATH_WARPS_PER_QUERY * HEADS_PER_TILE * 4
            )
            group_weight_scale_addr = weight_scale_smem_addr + group * Int32(
                self.layout.weight_scale_group_bytes
            )
            group_weight_addr = weight_smem_addr + group * Int32(
                self.layout.weight_group_bytes
            )
            if group == Int32(0):
                self._run_math_group(
                    group_q_addr,
                    kv_smem_addr,
                    reduce_max_addr,
                    reduce_sum_addr,
                    group_weight_scale_addr,
                    group_weight_addr,
                    mbar_base,
                    active_chunks,
                    split_first_chunk,
                    visible_begin,
                    visible_end,
                    query_row,
                    head_base,
                    split,
                    active_splits,
                    local_warp,
                    lane,
                    local_tid,
                    query_valid,
                    row_in_bounds,
                    score_scale,
                    value_scale,
                    output,
                    final_lse,
                    partial_output,
                    partial_lse,
                    barrier_id=2,
                )
            elif group == Int32(1):
                self._run_math_group(
                    group_q_addr,
                    kv_smem_addr,
                    reduce_max_addr,
                    reduce_sum_addr,
                    group_weight_scale_addr,
                    group_weight_addr,
                    mbar_base,
                    active_chunks,
                    split_first_chunk,
                    visible_begin,
                    visible_end,
                    query_row,
                    head_base,
                    split,
                    active_splits,
                    local_warp,
                    lane,
                    local_tid,
                    query_valid,
                    row_in_bounds,
                    score_scale,
                    value_scale,
                    output,
                    final_lse,
                    partial_output,
                    partial_lse,
                    barrier_id=3,
                )
            elif group == Int32(2):
                self._run_math_group(
                    group_q_addr,
                    kv_smem_addr,
                    reduce_max_addr,
                    reduce_sum_addr,
                    group_weight_scale_addr,
                    group_weight_addr,
                    mbar_base,
                    active_chunks,
                    split_first_chunk,
                    visible_begin,
                    visible_end,
                    query_row,
                    head_base,
                    split,
                    active_splits,
                    local_warp,
                    lane,
                    local_tid,
                    query_valid,
                    row_in_bounds,
                    score_scale,
                    value_scale,
                    output,
                    final_lse,
                    partial_output,
                    partial_lse,
                    barrier_id=4,
                )
            else:
                self._run_math_group(
                    group_q_addr,
                    kv_smem_addr,
                    reduce_max_addr,
                    reduce_sum_addr,
                    group_weight_scale_addr,
                    group_weight_addr,
                    mbar_base,
                    active_chunks,
                    split_first_chunk,
                    visible_begin,
                    visible_end,
                    query_row,
                    head_base,
                    split,
                    active_splits,
                    local_warp,
                    lane,
                    local_tid,
                    query_valid,
                    row_in_bounds,
                    score_scale,
                    value_scale,
                    output,
                    final_lse,
                    partial_output,
                    partial_lse,
                    barrier_id=5,
                )


__all__ = ["DenseMlaForwardKernel", "DenseMlaMetadataCheckKernel"]
