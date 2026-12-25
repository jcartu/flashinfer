"""Base-2 split reduction for standalone dense MLA.

Split partials are normalized per split and stored as BF16 (two roundings
between the FP32 accumulators and the merged BF16 output) or as FP32 (one
rounding, at the merged output).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.memory import (
    elem_offset_2d_i64,
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    st_global_f32,
    st_global_v2_u32,
)

from ._math import exp2_approx, log2_approx
from .planner import _MAX_GRID_YZ, _require_exact_bool, _require_exact_int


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


class DenseMlaMergeKernel:
    """Merge normalized split partials and emit natural-log LSE."""

    def __init__(self, num_splits: int, value_dim: int, *, partial_fp32: bool = False):
        num_splits = _require_exact_int("num_splits", num_splits)
        value_dim = _require_exact_int("value_dim", value_dim)
        partial_fp32 = _require_exact_bool("partial_fp32", partial_fp32)
        if not 1 <= num_splits <= _MAX_GRID_YZ:
            raise ValueError(f"num_splits must be in [1, {_MAX_GRID_YZ}]")
        if value_dim not in (512, 1024):
            raise ValueError("value_dim must be 512 or 1024")
        self.num_splits = num_splits
        self.value_dim = value_dim
        self.partial_fp32 = partial_fp32

    def _get_shared_storage_cls(self):
        """Return the per-CTA split-weight storage.

        Dense K3 MLA has a fixed 512-wide value head.  A single four-warp CTA
        owns that whole head, so the split normalization only needs to be
        formed once and broadcast to all 128 output lanes.
        """

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "weight": cute.struct.Align[
                cute.struct.MemRange[Float32, self.num_splits],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            partial_output,
            partial_lse,
            output,
            final_lse,
            active_splits,
        ).launch(
            grid=(output.shape[0], output.shape[1], 1),
            block=[128, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Tensor,
        partial_lse: cute.Tensor,
        output: cute.Tensor,
        final_lse: cute.Tensor,
        active_splits: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        query, head, _ = cute.arch.block_idx()
        thread = Int32(thread)
        query = Int32(query)
        head = Int32(head)
        warp = thread >> Int32(5)
        dimension = thread * Int32(4)

        if active_splits < Int32(1) or active_splits > Int32(self.num_splits):
            _exit_thread()

        smem = cutlass.utils.SmemAllocator()
        SharedStorage = self._get_shared_storage_cls()
        storage = smem.allocate(SharedStorage)
        split_weight = storage.weight.get_tensor(
            cute.make_layout((self.num_splits,), stride=(1,))
        )

        # Only one warp reads and normalizes the split LSEs.  The previous
        # four-CTA implementation repeated this serial fold in every output
        # lane (128 copies per head).  Here each lane of warp 0 owns a strided
        # subset, then the warp reductions form the common maximum and sum.
        if warp == Int32(0):
            plse_base = Int64(query) * Int64(partial_lse.stride[0]) + Int64(
                head
            ) * Int64(partial_lse.stride[1])
            merged_max = Float32(-Float32.inf)
            split = lane
            while split < active_splits:
                part_lse = ld_global_f32(
                    get_ptr_as_int64(
                        partial_lse,
                        plse_base + Int64(split) * Int64(partial_lse.stride[2]),
                    )
                )
                if merged_max == merged_max and (
                    (part_lse > merged_max) or (part_lse != part_lse)
                ):
                    merged_max = part_lse
                split += Int32(32)

            for offset in (16, 8, 4, 2, 1):
                other_max = cute.arch.shuffle_sync_bfly(
                    merged_max,
                    offset=offset,
                )
                if merged_max == merged_max and (
                    (other_max > merged_max) or (other_max != other_max)
                ):
                    merged_max = other_max

            merged_sum = Float32(0.0)
            log2_e = Float32(1.4426950408889634)
            split = lane
            while split < active_splits:
                part_lse = ld_global_f32(
                    get_ptr_as_int64(
                        partial_lse,
                        plse_base + Int64(split) * Int64(partial_lse.stride[2]),
                    )
                )
                weight = Float32(0.0)
                if part_lse != Float32(-Float32.inf):
                    weight = exp2_approx((part_lse - merged_max) * log2_e)
                split_weight[split] = weight
                merged_sum += weight
                split += Int32(32)

            for offset in (16, 8, 4, 2, 1):
                merged_sum += cute.arch.shuffle_sync_bfly(
                    merged_sum,
                    offset=offset,
                )

            inverse = Float32(0.0)
            if merged_sum != Float32(0.0):
                inverse = Float32(1.0) / merged_sum

            # Normalize split weights before accumulation so convex combinations
            # of large finite BF16/FP32 partials cannot overflow FP32 prior to scaling.
            split = lane
            while split < active_splits:
                weight = Float32(split_weight[split])
                if weight != Float32(0.0):
                    split_weight[split] = weight * inverse
                split += Int32(32)

            if lane == Int32(0):
                lse = Float32(-Float32.inf)
                if merged_sum != Float32(0.0):
                    lse = merged_max + log2_approx(merged_sum) * Float32(
                        0.6931471805599453
                    )
                flse_off = elem_offset_2d_i64(final_lse, query, head)
                st_global_f32(get_ptr_as_int64(final_lse, flse_off), lse)

        cute.arch.barrier()

        while dimension < Int32(self.value_dim):
            accumulator = cute.make_rmem_tensor(4, Float32)
            for idx in cutlass.range_constexpr(4):
                accumulator[idx] = Float32(0.0)

            split = Int32(0)
            while split < active_splits:
                weight = Float32(split_weight[split])
                # Capture-static tail splits deliberately leave their partial
                # vectors undefined and publish -inf LSE.  Do not load those
                # vectors: NaN * 0 would otherwise poison the merged output.
                if weight != Float32(0.0):
                    partial_offset = (
                        (Int64(query) * Int64(partial_output.shape[1]) + Int64(head))
                        * Int64(self.num_splits)
                        + Int64(split)
                    ) * Int64(self.value_dim) + Int64(dimension)
                    if cutlass.const_expr(self.partial_fp32):
                        value0, value1, value2, value3 = ld_global_v4_f32(
                            get_ptr_as_int64(partial_output, partial_offset)
                        )
                        accumulator[0] += value0 * weight
                        accumulator[1] += value1 * weight
                        accumulator[2] += value2 * weight
                        accumulator[3] += value3 * weight
                    else:
                        packed0, packed1 = ld_global_v2_u32(
                            get_ptr_as_int64(partial_output, partial_offset)
                        )
                        value0, value1 = bfloat2_to_float2_scaled(
                            packed0,
                            weight,
                        )
                        value2, value3 = bfloat2_to_float2_scaled(
                            packed1,
                            weight,
                        )
                        accumulator[0] += value0
                        accumulator[1] += value1
                        accumulator[2] += value2
                        accumulator[3] += value3
                split += Int32(1)

            output_offset = (
                Int64(query) * Int64(output.stride[0])
                + Int64(head) * Int64(output.stride[1])
                + Int64(dimension)
            )
            st_global_v2_u32(
                get_ptr_as_int64(output, output_offset),
                pack_f32x2_to_bfloat2(
                    accumulator[0],
                    accumulator[1],
                ),
                pack_f32x2_to_bfloat2(
                    accumulator[2],
                    accumulator[3],
                ),
            )
            dimension += Int32(128 * 4)


__all__ = ["DenseMlaMergeKernel"]
