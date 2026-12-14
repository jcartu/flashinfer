"""Split-axis merge for the active sparse MLA SM120 kernels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Uint32
from cutlass.cute.runtime import from_dlpack

from b12x._lib.intrinsics.memory import (
    elem_offset_3d_i64,
    elem_offset_4d_i64,
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.atomics import ld_shared_f32, st_shared_f32, store_v4_bf16x2

from b12x.attention._shared.cute import ops as attention_ops
from b12x.attention._shared.workspace import _SPLIT_MAX_CHUNKS
from b12x._lib.compiler import (
    DimKey,
    KernelCompileSpec,
    launch as b12x_launch,
    run_compiled,
    tensor_compile_fact,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled

from .decode_math import _exp2_approx_ftz_f32, _u32_to_f32
from .reference import _MLA_GROUP_SIZE, _MLA_NOPE_DIM


_MLA_SCALE_GROUPS = _MLA_NOPE_DIM // _MLA_GROUP_SIZE
_MLA_WARP_THREADS = 32


def _raise_binding_extras(api_name: str, extras: list[str]) -> None:
    raise ValueError(
        f"{api_name} binding owns runtime tensors, scratch, and kernel options; "
        f"do not also pass {', '.join(extras)}"
    )


def _require_bound_arg(value, *, api_name: str, name: str):
    if value is None:
        raise TypeError(f"{api_name} requires {name} or binding")
    return value


@dataclass(frozen=True, kw_only=True)
class SparseMLASplitDecodeMergeBinding:
    tmp_output: torch.Tensor
    tmp_lse: torch.Tensor
    num_chunks_ptr: torch.Tensor
    output: torch.Tensor
    num_chunks: int | None = None
    attn_sink: torch.Tensor | None = None
    scratch: object | None = None

    def run(self) -> None:
        run_sparse_mla_split_decode_merge(binding=self)


def build_sparse_mla_split_decode_merge_binding(
    *,
    tmp_output: torch.Tensor,
    tmp_lse: torch.Tensor,
    num_chunks_ptr: torch.Tensor,
    output: torch.Tensor,
    num_chunks: int | None = None,
    attn_sink: torch.Tensor | None = None,
    scratch: object | None = None,
) -> SparseMLASplitDecodeMergeBinding:
    return SparseMLASplitDecodeMergeBinding(
        tmp_output=tmp_output,
        tmp_lse=tmp_lse,
        num_chunks_ptr=num_chunks_ptr,
        output=output,
        num_chunks=num_chunks,
        attn_sink=attn_sink,
        scratch=scratch,
    )


def _validate_tensor_storage_bounds(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.numel() == 0:
        return
    min_offset = int(tensor.storage_offset())
    max_offset = int(tensor.storage_offset())
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        extent = (int(size) - 1) * int(stride)
        if extent >= 0:
            max_offset += extent
        else:
            min_offset += extent
    storage_elems = tensor.untyped_storage().nbytes() // tensor.element_size()
    if min_offset < 0 or max_offset >= storage_elems:
        raise ValueError(
            f"{name} view is out of storage bounds: shape={tuple(tensor.shape)} "
            f"stride={tuple(tensor.stride())} storage_offset={int(tensor.storage_offset())} "
            f"storage_elems={storage_elems}"
        )


def _validate_split_control_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
) -> None:
    if tensor.shape != (1,):
        raise ValueError(f"{name} must have shape (1,), got {tuple(tensor.shape)}")
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must have dtype torch.int32, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _torch_to_cutlass_dtype(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    if dtype == torch.float32:
        return cutlass.Float32
    if dtype == torch.int32:
        return cutlass.Int32
    if dtype == torch.uint8:
        return cutlass.Uint8
    if dtype == torch.uint32:
        return cutlass.Uint32
    raise TypeError(f"unsupported dtype {dtype}")


def _dynamic_leading_dim(tensor: torch.Tensor) -> int | None:
    # Singleton split views can have both head and split strides equal to one.
    # Keep the innermost unit stride fixed so padded split capacities preserve
    # the same dynamic head-stride ABI.
    return next(
        (idx for idx in range(tensor.ndim - 1, -1, -1) if tensor.stride(idx) == 1),
        None,
    )


def _to_kernel_tensor(
    tensor: torch.Tensor,
    dtype: type[cutlass.Numeric],
    *,
    assumed_align: int = 16,
) -> cute.Tensor:
    is_fake = hasattr(tensor, "fake_mode")
    leading_dim = _dynamic_leading_dim(tensor)
    if is_fake:
        from cutlass.cute.runtime import make_fake_tensor

        dynamic = leading_dim is not None and tensor.ndim >= 2
        cute_tensor = make_fake_tensor(
            dtype,
            tuple(cute.sym_int(32) for _ in tensor.shape)
            if dynamic
            else tuple(tensor.shape),
            tuple(
                1 if index == leading_dim else cute.sym_int(64)
                for index in range(tensor.ndim)
            )
            if dynamic
            else tuple(tensor.stride()),
            assumed_align=assumed_align,
        )
    else:
        cute_tensor = from_dlpack(tensor, assumed_align=assumed_align)
        cute_tensor.element_type = dtype
    if not is_fake and leading_dim is not None and tensor.ndim >= 2:
        cute_tensor = cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)
    return cute_tensor


def _tensor_meta_key(
    tensor: torch.Tensor,
    *,
    dynamic_dims: tuple[int, ...] = (),
) -> tuple[tuple[object, ...], tuple[int, ...], str, str]:
    dynamic_dim_set = set(dynamic_dims)
    return (
        tuple(
            DimKey.dynamic() if idx in dynamic_dim_set else int(dim)
            for idx, dim in enumerate(tensor.shape)
        ),
        tuple(tensor.stride()),
        str(tensor.dtype),
        tensor.device.type,
    )


def _tensor_compile_key(
    name: str,
    tensor: torch.Tensor,
    *,
    dynamic_dims: tuple[int, ...] = (),
    dynamic_strides: tuple[int, ...] = (),
) -> tuple[object, ...]:
    return tensor_compile_fact(
        name,
        tensor,
        dynamic_dims=dynamic_dims,
        dynamic_strides=dynamic_strides,
        layout=("leading_dim", _dynamic_leading_dim(tensor)),
    )


# Merge CTA geometry: one CTA per (row, head, 128-wide output group) with
# 128 threads. Thread ``t`` owns output vector ``t & 15`` (eight bf16) and
# split lane ``t >> 4``. A pass covers 64 split slots (eight per lane), so
# every partial vector of a pass is fetched by exactly one thread and all of
# a thread's loads are issued before any is consumed; passes repeat until
# ``num_chunks`` slots are covered, and the lanes are summed through shared
# memory.
_MERGE_THREADS = 128
_REG_MERGE_THREADS = 256
_REG_MERGE_WARPS = _REG_MERGE_THREADS // _MLA_WARP_THREADS
_REG_MERGE_MAX_CHUNKS = 4
_REG_MERGE_LARGE_M_MIN_M = 19
_REG_MERGE_LARGE_M_MAX_CHUNKS = 5
_REG_MERGE_HARD_MAX_CHUNKS = _MLA_WARP_THREADS
_REG_MERGE_MODE_LEGACY = 0
_REG_MERGE_MODE_BASE = 1
_REG_MERGE_MODE_SPLIT_D = 2
_REG_MERGE_MODE_C1_FAST = 3
_C1_FAST_MAX_M = 8
_SPLIT_D_MAX_M = 96


def _reg_merge_max_chunks(m: int | None = None) -> int:
    """Return max static chunks eligible for zero-SMEM register-direct MLA merge."""
    if m is not None and int(m) >= _REG_MERGE_LARGE_M_MIN_M:
        return _REG_MERGE_LARGE_M_MAX_CHUNKS
    return _REG_MERGE_MAX_CHUNKS


def _select_reg_direct_mode(
    m_rows: int,
    static_num_chunks: int | None,
    head_dim: int,
) -> int:
    """Select MLA merge execution mode (0=legacy, 1=base reg_direct, 2=split_d, 3=c1_fast)."""
    if static_num_chunks is None or int(head_dim) != _MLA_NOPE_DIM:
        return _REG_MERGE_MODE_LEGACY
    s = int(static_num_chunks)
    m = int(m_rows)
    if m <= _C1_FAST_MAX_M and 1 <= s <= _REG_MERGE_HARD_MAX_CHUNKS:
        return _REG_MERGE_MODE_C1_FAST
    max_chunks = _reg_merge_max_chunks(m)
    if 1 <= s <= max_chunks:
        if m <= _SPLIT_D_MAX_M:
            return _REG_MERGE_MODE_SPLIT_D
        return _REG_MERGE_MODE_BASE
    return _REG_MERGE_MODE_LEGACY


def _reg_direct_reduction_plan(s_count: int) -> tuple[int, tuple[int, ...]]:
    """Return ``(red_width, red_offsets)`` for warp-butterfly reduction over ``s_count`` chunks."""
    s = int(s_count)
    if s <= 1:
        return 1, ()
    if s == 2:
        return 2, (1,)
    if s <= 4:
        return 4, (2, 1)
    if s <= 8:
        return 8, (4, 2, 1)
    if s <= 16:
        return 16, (8, 4, 2, 1)
    return 32, (16, 8, 4, 2, 1)


def _reg_direct_heads_per_cta(m: int, num_heads: int) -> int:
    """Adaptive heads_per_cta balancing SM120 wave fill across decode/verify/prefill."""
    if int(m) <= 16:
        return 1
    if int(m) <= 48:
        return 4
    if int(m) >= 64 and int(num_heads) >= 24:
        return 24
    return 8


@cute.jit
def _select_reg_direct_heads_per_cta(m: Int32, num_heads: Int32) -> Int32:
    heads_per_cta = Int32(8)
    if m <= Int32(16):
        heads_per_cta = Int32(1)
    elif m <= Int32(48):
        heads_per_cta = Int32(4)
    elif m >= Int32(64) and num_heads >= Int32(24):
        heads_per_cta = Int32(24)
    return heads_per_cta


def _split_d_heads_per_cta(m: int, num_heads: int) -> int:
    """Heads per CTA for Split-D reg_direct (2 warps/head x 4 heads/iter = 8 active warps)."""
    if int(m) >= 65:
        if int(num_heads) >= 24:
            return 12
        if int(num_heads) >= 8:
            return 8
    return 4


@cute.jit
def _select_split_d_heads_per_cta(m: Int32, num_heads: Int32) -> Int32:
    heads_per_cta = Int32(4)
    if m >= Int32(65):
        if num_heads >= Int32(24):
            heads_per_cta = Int32(12)
        elif num_heads >= Int32(8):
            heads_per_cta = Int32(8)
    return heads_per_cta


def _resolve_c1_fast_max_ctas(max_ctas: int | None, device=None) -> int:
    if max_ctas is not None:
        val = int(max_ctas)
        if val <= 0:
            raise ValueError(f"c1_fast_max_ctas must be positive, got {val}")
        return val
    if torch.cuda.is_available():
        from b12x._lib.utils.device import get_active_sm_count

        dev = torch.cuda.current_device() if device is None else device
        return max(1, int(get_active_sm_count(dev)))
    raise ValueError(
        "sm_count / c1_fast_max_ctas is required for C=1 fast merge when no CUDA device is available"
    )


def _c1_fast_heads_per_cta(m: int, num_heads: int, max_ctas: int) -> int:
    """Heads per CTA for C=1 zero-SMEM fast merge, guaranteeing grid <= max_ctas."""
    m_i = max(1, int(m))
    h_i = max(1, int(num_heads))
    cap = max(1, int(max_ctas))
    heads_per_cta = max(1, (m_i * h_i + cap - 1) // cap)
    while (
        heads_per_cta < h_i and m_i * ((h_i + heads_per_cta - 1) // heads_per_cta) > cap
    ):
        heads_per_cta += 1
    return heads_per_cta


@cute.jit
def _select_c1_fast_heads_per_cta(m: Int32, num_heads: Int32, max_ctas: Int32) -> Int32:
    heads_per_cta = (m * num_heads + max_ctas - Int32(1)) // max_ctas
    if heads_per_cta < Int32(1):
        heads_per_cta = Int32(1)
    while (
        heads_per_cta < num_heads
        and m * ((num_heads + heads_per_cta - Int32(1)) // heads_per_cta) > max_ctas
    ):
        heads_per_cta = heads_per_cta + Int32(1)
    return heads_per_cta


def plan_reg_direct_launch(
    m: int,
    num_heads: int,
    static_num_chunks: int | None,
    head_dim: int = _MLA_NOPE_DIM,
    *,
    sm_count: int | None = None,
) -> dict[str, int]:
    """Return launch geometry & warp utilization metrics for CPU/GPU verification."""
    m_i = int(m)
    h_i = int(num_heads)
    mode = _select_reg_direct_mode(m_i, static_num_chunks, head_dim)
    if mode == _REG_MERGE_MODE_C1_FAST:
        max_ctas = _resolve_c1_fast_max_ctas(sm_count)
        hpc = _c1_fast_heads_per_cta(m_i, h_i, max_ctas)
        grid_y = (h_i + hpc - 1) // hpc
        return {
            "mode": mode,
            "heads_per_cta": hpc,
            "grid_x": m_i,
            "grid_y": grid_y,
            "grid_z": 1,
            "total_ctas": m_i * grid_y,
            "threads_per_cta": _REG_MERGE_THREADS,
            "active_warps_per_cta": _REG_MERGE_WARPS,
            "dead_warps_per_cta": 0,
            "smem_bytes": 0,
        }
    if mode == _REG_MERGE_MODE_SPLIT_D:
        hpc = _split_d_heads_per_cta(m_i, h_i)
        grid_y = (h_i + hpc - 1) // hpc
        active_heads = min(hpc, 4, h_i)
        active_warps = active_heads * 2
        return {
            "mode": mode,
            "heads_per_cta": hpc,
            "grid_x": m_i,
            "grid_y": grid_y,
            "grid_z": 1,
            "total_ctas": m_i * grid_y,
            "threads_per_cta": _REG_MERGE_THREADS,
            "active_warps_per_cta": active_warps,
            "dead_warps_per_cta": _REG_MERGE_WARPS - active_warps,
            "smem_bytes": 0,
        }
    if mode == _REG_MERGE_MODE_BASE:
        hpc = _reg_direct_heads_per_cta(m_i, h_i)
        grid_y = (h_i + hpc - 1) // hpc
        active_warps = min(hpc, _REG_MERGE_WARPS, h_i)
        return {
            "mode": mode,
            "heads_per_cta": hpc,
            "grid_x": m_i,
            "grid_y": grid_y,
            "grid_z": 1,
            "total_ctas": m_i * grid_y,
            "threads_per_cta": _REG_MERGE_THREADS,
            "active_warps_per_cta": active_warps,
            "dead_warps_per_cta": _REG_MERGE_WARPS - active_warps,
            "smem_bytes": 0,
        }
    grid_z = 1 if (m_i >= 8 and int(head_dim) == _MLA_NOPE_DIM) else _MLA_SCALE_GROUPS
    return {
        "mode": _REG_MERGE_MODE_LEGACY,
        "heads_per_cta": 1,
        "grid_x": m_i,
        "grid_y": h_i,
        "grid_z": grid_z,
        "total_ctas": m_i * h_i * grid_z,
        "threads_per_cta": _MERGE_THREADS,
        "active_warps_per_cta": _MERGE_THREADS // _MLA_WARP_THREADS,
        "dead_warps_per_cta": 0,
        "smem_bytes": _MERGE_SMEM_FLOATS * 4,
    }


_MERGE_VECTORS = _MLA_GROUP_SIZE // 8
_MERGE_SLOT_LANES = _MERGE_THREADS // _MERGE_VECTORS
_MERGE_SLOTS_PER_LANE = 8
_MERGE_PASS_SLOTS = _MERGE_SLOT_LANES * _MERGE_SLOTS_PER_LANE
_MERGE_PASS_SHIFT = _MERGE_PASS_SLOTS.bit_length() - 1
_MERGE_LSE_PER_LANE = _SPLIT_MAX_CHUNKS // _MLA_WARP_THREADS
# Shared scratch: one weight per split slot, then 8 lanes x 16 vectors x 8 floats.
_MERGE_SMEM_FLOATS = _SPLIT_MAX_CHUNKS + _MERGE_SLOT_LANES * _MERGE_VECTORS * 8
_NEG_INF = float("-inf")

assert _MERGE_PASS_SLOTS == 1 << _MERGE_PASS_SHIFT
assert _SPLIT_MAX_CHUNKS % _MERGE_PASS_SLOTS == 0
assert _SPLIT_MAX_CHUNKS % _MLA_WARP_THREADS == 0


def _merge_pass_plan(static_num_chunks: int | None) -> tuple[int | None, int]:
    """Return (static pass count or None, slots loaded per lane in a pass)."""
    if static_num_chunks is None:
        return None, _MERGE_SLOTS_PER_LANE
    chunks = max(1, min(int(static_num_chunks), _SPLIT_MAX_CHUNKS))
    passes = (chunks + _MERGE_PASS_SLOTS - 1) // _MERGE_PASS_SLOTS
    if passes > 1:
        return passes, _MERGE_SLOTS_PER_LANE
    return 1, (chunks + _MERGE_SLOT_LANES - 1) // _MERGE_SLOT_LANES


@cute.jit
def _merge_accumulate_pass(
    tmp_output: cute.Tensor,
    acc: cute.Tensor,
    weights_addr: Int32,
    q_idx: Int32,
    head_idx: Int32,
    slot_base: Int32,
    slot_lane: Int32,
    num_chunks: Int32,
    dim0: Int32,
    *,
    slots_per_lane: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
):
    """Accumulate this thread's slots ``slot_base + slot_lane + 8k`` into ``acc``.

    Only in-bounds slots with non-zero softmax weights issue global loads,
    eliminating redundant HBM traffic for absent or empty splits.
    """
    if cutlass.const_expr(vector_partials):
        for k in cutlass.range_constexpr(slots_per_lane):
            slot = slot_base + slot_lane + Int32(k * _MERGE_SLOT_LANES)
            if slot < num_chunks:
                w = ld_shared_f32(weights_addr + slot * Int32(4))
                if w != Float32(0.0):
                    src = get_ptr_as_int64(
                        tmp_output,
                        elem_offset_4d_i64(tmp_output, q_idx, head_idx, slot, dim0),
                    )
                    x0, x1, x2, x3 = ld_global_v4_u32(src)
                    i = 0
                    for x in (x0, x1, x2, x3):
                        acc[i] = acc[i] + w * _u32_to_f32(x << Uint32(16))
                        acc[i + 1] = acc[i + 1] + w * _u32_to_f32(
                            x & Uint32(0xFFFF0000)
                        )
                        i += 2
    else:
        for k in cutlass.range_constexpr(slots_per_lane):
            slot = slot_base + slot_lane + Int32(k * _MERGE_SLOT_LANES)
            if slot < num_chunks:
                w = ld_shared_f32(weights_addr + slot * Int32(4))
                if w != Float32(0.0):
                    part_vec = cute.make_tensor(
                        tmp_output.iterator
                        + elem_offset_4d_i64(tmp_output, q_idx, head_idx, slot, dim0),
                        cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                    )
                    for i in cutlass.range_constexpr(8):
                        acc[i] = acc[i] + w * Float32(part_vec[Int32(i)])


@cute.jit
def _merge_split_partials(
    tmp_output: cute.Tensor,
    tmp_lse: cute.Tensor,
    output: cute.Tensor,
    attn_sink: cute.Tensor,
    num_chunks: Int32,
    scratch: cute.Tensor,
    *,
    has_sink: cutlass.Constexpr,
    static_num_chunks: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
):
    """Reduce ``num_chunks`` normalized split partials of one (row, head) into
    the CTA's output slice.
    """
    static_passes, slots_per_lane = _merge_pass_plan(static_num_chunks)
    lse_per_lane = (
        _MERGE_LSE_PER_LANE
        if static_num_chunks is None
        else (
            max(1, min(int(static_num_chunks), _SPLIT_MAX_CHUNKS))
            + _MLA_WARP_THREADS
            - 1
        )
        // _MLA_WARP_THREADS
    )
    active_slot_lanes = (
        _MERGE_SLOT_LANES
        if static_num_chunks is None
        else max(1, min(int(static_num_chunks), _MERGE_SLOT_LANES))
    )
    tid = Int32(cute.arch.thread_idx()[0])
    lane = cute.arch.lane_idx()
    warp_id = tid >> Int32(5)
    q_idx, head_idx, group_idx = cute.arch.block_idx()
    q_idx = Int32(q_idx)
    head_idx = Int32(head_idx)
    group_idx = Int32(group_idx)

    scratch_addr = shared_ptr_to_u32(scratch.iterator)
    weights_addr = scratch_addr
    red_addr = scratch_addr + Int32(_SPLIT_MAX_CHUNKS * 4)

    if num_chunks > Int32(_SPLIT_MAX_CHUNKS):
        num_chunks = Int32(_SPLIT_MAX_CHUNKS)

    lane_w = cute.make_rmem_tensor(lse_per_lane, Float32)
    acc = cute.make_rmem_tensor(8, Float32)
    for i in cutlass.range_constexpr(8):
        acc[i] = Float32(0.0)

    if warp_id == Int32(0):
        m = Float32(_NEG_INF)
        for j in cutlass.range_constexpr(lse_per_lane):
            lse_j = Float32(_NEG_INF)
            if cutlass.const_expr(static_num_chunks is not None) or (
                Int32(j * _MLA_WARP_THREADS) < num_chunks
            ):
                c = lane + Int32(j * _MLA_WARP_THREADS)
                if c < num_chunks:
                    lse_j = ld_global_f32(
                        get_ptr_as_int64(
                            tmp_lse, elem_offset_3d_i64(tmp_lse, q_idx, head_idx, c)
                        )
                    )
            lane_w[j] = lse_j
            m = attention_ops.fmax(m, lse_j)
        for off in (16, 8, 4, 2, 1):
            m = attention_ops.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=off))
        d = Float32(0.0)
        for j in cutlass.range_constexpr(lse_per_lane):
            w_j = Float32(0.0)
            if cutlass.const_expr(static_num_chunks is not None) or (
                Int32(j * _MLA_WARP_THREADS) < num_chunks
            ):
                if lane_w[j] != Float32(_NEG_INF):
                    w_j = _exp2_approx_ftz_f32(lane_w[j] - m)
            lane_w[j] = w_j
            d = d + w_j
        for off in (16, 8, 4, 2, 1):
            d = d + cute.arch.shuffle_sync_bfly(d, offset=off)
        scale = Float32(0.0)
        if d != Float32(0.0):
            if cutlass.const_expr(has_sink):
                sink_m = Float32(attn_sink[head_idx] * attention_ops.LOG2_E)
                new_m = attention_ops.fmax(m, sink_m)
                prev_scale = _exp2_approx_ftz_f32(m - new_m)
                sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                scale = prev_scale * cute.arch.rcp_approx(d * prev_scale + sink_scale)
            else:
                scale = cute.arch.rcp_approx(d)
        for j in cutlass.range_constexpr(lse_per_lane):
            if cutlass.const_expr(static_num_chunks is not None) or (
                Int32(j * _MLA_WARP_THREADS) < num_chunks
            ):
                st_shared_f32(
                    weights_addr + (lane + Int32(j * _MLA_WARP_THREADS)) * Int32(4),
                    lane_w[j] * scale,
                )
    cute.arch.barrier()

    gdim_z = Int32(cute.arch.grid_dim()[2])
    if gdim_z == Int32(1):
        vec = tid & Int32(63)
        slot_lane = tid >> Int32(6)
        dim0 = vec * Int32(8)
        slot = slot_lane
        if cutlass.const_expr(vector_partials):
            while slot < num_chunks:
                w = ld_shared_f32(weights_addr + slot * Int32(4))
                if w != Float32(0.0):
                    src = get_ptr_as_int64(
                        tmp_output,
                        elem_offset_4d_i64(tmp_output, q_idx, head_idx, slot, dim0),
                    )
                    x0, x1, x2, x3 = ld_global_v4_u32(src)
                    i = 0
                    for x in (x0, x1, x2, x3):
                        acc[i] = acc[i] + w * _u32_to_f32(x << Uint32(16))
                        acc[i + 1] = acc[i + 1] + w * _u32_to_f32(
                            x & Uint32(0xFFFF0000)
                        )
                        i += 2
                slot += Int32(2)
        else:
            while slot < num_chunks:
                w = ld_shared_f32(weights_addr + slot * Int32(4))
                if w != Float32(0.0):
                    part_vec = cute.make_tensor(
                        tmp_output.iterator
                        + elem_offset_4d_i64(tmp_output, q_idx, head_idx, slot, dim0),
                        cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                    )
                    for i in cutlass.range_constexpr(8):
                        acc[i] = acc[i] + w * Float32(part_vec[Int32(i)])
                slot += Int32(2)

        if slot_lane == Int32(1):
            red_base = red_addr + vec * Int32(32)
            for i in cutlass.range_constexpr(8):
                st_shared_f32(red_base + Int32(i * 4), acc[i])
        cute.arch.barrier()

        if slot_lane == Int32(0):
            base = red_addr + vec * Int32(32)
            for i in cutlass.range_constexpr(8):
                acc[i] = acc[i] + ld_shared_f32(base + Int32(i * 4))
            if cutlass.const_expr(vector_output):
                dst = get_ptr_as_int64(
                    output, elem_offset_3d_i64(output, q_idx, head_idx, dim0)
                )
                store_v4_bf16x2(
                    dst,
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                    acc[4],
                    acc[5],
                    acc[6],
                    acc[7],
                )
            else:
                out_vec = cute.make_tensor(
                    output.iterator + elem_offset_3d_i64(output, q_idx, head_idx, dim0),
                    cute.make_layout((8,), stride=(output.stride[2],)),
                )
                for i in cutlass.range_constexpr(8):
                    out_vec[Int32(i)] = acc[i].to(output.element_type)
    else:
        vec = tid & Int32(_MERGE_VECTORS - 1)
        slot_lane = tid >> Int32(4)
        dim0 = group_idx * Int32(_MLA_GROUP_SIZE) + vec * Int32(8)
        if cutlass.const_expr(static_passes is None):
            num_passes = (num_chunks + Int32(_MERGE_PASS_SLOTS - 1)) >> Int32(
                _MERGE_PASS_SHIFT
            )
            for p in cutlass.range(num_passes, unroll=1):
                _merge_accumulate_pass(
                    tmp_output,
                    acc,
                    weights_addr,
                    q_idx,
                    head_idx,
                    Int32(p) * Int32(_MERGE_PASS_SLOTS),
                    slot_lane,
                    num_chunks,
                    dim0,
                    slots_per_lane=slots_per_lane,
                    vector_partials=vector_partials,
                )
        else:
            for p in cutlass.range_constexpr(static_passes):
                _merge_accumulate_pass(
                    tmp_output,
                    acc,
                    weights_addr,
                    q_idx,
                    head_idx,
                    Int32(p * _MERGE_PASS_SLOTS),
                    slot_lane,
                    num_chunks,
                    dim0,
                    slots_per_lane=slots_per_lane,
                    vector_partials=vector_partials,
                )

        if cutlass.const_expr(active_slot_lanes == _MERGE_SLOT_LANES) or (
            slot_lane < Int32(active_slot_lanes)
        ):
            red_base = red_addr + (slot_lane * Int32(_MERGE_VECTORS) + vec) * Int32(32)
            for i in cutlass.range_constexpr(8):
                st_shared_f32(red_base + Int32(i * 4), acc[i])
        cute.arch.barrier()

        if tid < Int32(_MERGE_VECTORS):
            out = [Float32(0.0) for _ in range(8)]
            for sl in cutlass.range_constexpr(active_slot_lanes):
                base = red_addr + (Int32(sl * _MERGE_VECTORS) + tid) * Int32(32)
                for i in cutlass.range_constexpr(8):
                    out[i] = out[i] + ld_shared_f32(base + Int32(i * 4))
            out_dim0 = group_idx * Int32(_MLA_GROUP_SIZE) + tid * Int32(8)
            if cutlass.const_expr(vector_output):
                dst = get_ptr_as_int64(
                    output, elem_offset_3d_i64(output, q_idx, head_idx, out_dim0)
                )
                store_v4_bf16x2(
                    dst,
                    out[0],
                    out[1],
                    out[2],
                    out[3],
                    out[4],
                    out[5],
                    out[6],
                    out[7],
                )
            else:
                out_vec = cute.make_tensor(
                    output.iterator
                    + elem_offset_3d_i64(output, q_idx, head_idx, out_dim0),
                    cute.make_layout((8,), stride=(output.stride[2],)),
                )
                for i in cutlass.range_constexpr(8):
                    out_vec[Int32(i)] = out[i].to(output.element_type)


@cute.jit
def _merge_split_partials_reg_direct(
    tmp_output: cute.Tensor,
    tmp_lse: cute.Tensor,
    output: cute.Tensor,
    attn_sink: cute.Tensor,
    heads_per_cta: Int32,
    *,
    has_sink: cutlass.Constexpr,
    static_num_chunks: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
):
    """Register-direct multi-head merge with ZERO SMEM and ZERO bar.sync."""
    tid = Int32(cute.arch.thread_idx()[0])
    lane = cute.arch.lane_idx()
    warp_id = tid >> Int32(5)
    q_idx, head_block, _ = cute.arch.block_idx()
    q_idx = Int32(q_idx)
    head_block = Int32(head_block)
    num_heads = Int32(output.shape[1])

    s_count = int(static_num_chunks)
    _, red_offsets = _reg_direct_reduction_plan(s_count)

    dim0 = lane * Int32(8)
    dim1 = (lane + Int32(32)) * Int32(8)
    acc0 = cute.make_rmem_tensor(8, Float32)
    acc1 = cute.make_rmem_tensor(8, Float32)

    h_off = warp_id
    while h_off < heads_per_cta:
        head_idx = head_block * heads_per_cta + h_off
        if head_idx < num_heads:
            lse_val = Float32(_NEG_INF)
            if lane < Int32(s_count):
                lse_val = ld_global_f32(
                    get_ptr_as_int64(
                        tmp_lse, elem_offset_3d_i64(tmp_lse, q_idx, head_idx, lane)
                    )
                )
            m = lse_val
            for off in cutlass.range_constexpr(len(red_offsets)):
                m = attention_ops.fmax(
                    m, cute.arch.shuffle_sync_bfly(m, offset=red_offsets[off])
                )
            w_lane = Float32(0.0)
            if lane < Int32(s_count) and lse_val != Float32(_NEG_INF):
                w_lane = _exp2_approx_ftz_f32(lse_val - m)
            d = w_lane
            for off in cutlass.range_constexpr(len(red_offsets)):
                d = d + cute.arch.shuffle_sync_bfly(d, offset=red_offsets[off])
            w_norm = Float32(0.0)
            if lane < Int32(s_count) and d != Float32(0.0):
                scale = Float32(0.0)
                if cutlass.const_expr(has_sink):
                    sink_m = Float32(attn_sink[head_idx] * attention_ops.LOG2_E)
                    new_m = attention_ops.fmax(m, sink_m)
                    prev_scale = _exp2_approx_ftz_f32(m - new_m)
                    sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                    scale = prev_scale * cute.arch.rcp_approx(
                        d * prev_scale + sink_scale
                    )
                else:
                    scale = cute.arch.rcp_approx(d)
                w_norm = w_lane * scale

            for i in cutlass.range_constexpr(8):
                acc0[i] = Float32(0.0)
                acc1[i] = Float32(0.0)

            for s in cutlass.range_constexpr(s_count):
                ws = cute.arch.shuffle_sync(w_norm, Int32(s))
                if ws != Float32(0.0):
                    if cutlass.const_expr(vector_partials):
                        src0 = get_ptr_as_int64(
                            tmp_output,
                            elem_offset_4d_i64(
                                tmp_output, q_idx, head_idx, Int32(s), dim0
                            ),
                        )
                        src1 = get_ptr_as_int64(
                            tmp_output,
                            elem_offset_4d_i64(
                                tmp_output, q_idx, head_idx, Int32(s), dim1
                            ),
                        )
                        x0, x1, x2, x3 = ld_global_v4_u32(src0)
                        y0, y1, y2, y3 = ld_global_v4_u32(src1)
                        i = 0
                        for x in (x0, x1, x2, x3):
                            acc0[i] = acc0[i] + ws * _u32_to_f32(x << Uint32(16))
                            acc0[i + 1] = acc0[i + 1] + ws * _u32_to_f32(
                                x & Uint32(0xFFFF0000)
                            )
                            i += 2
                        i = 0
                        for y in (y0, y1, y2, y3):
                            acc1[i] = acc1[i] + ws * _u32_to_f32(y << Uint32(16))
                            acc1[i + 1] = acc1[i + 1] + ws * _u32_to_f32(
                                y & Uint32(0xFFFF0000)
                            )
                            i += 2
                    else:
                        part0 = cute.make_tensor(
                            tmp_output.iterator
                            + elem_offset_4d_i64(
                                tmp_output, q_idx, head_idx, Int32(s), dim0
                            ),
                            cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                        )
                        part1 = cute.make_tensor(
                            tmp_output.iterator
                            + elem_offset_4d_i64(
                                tmp_output, q_idx, head_idx, Int32(s), dim1
                            ),
                            cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                        )
                        for i in cutlass.range_constexpr(8):
                            acc0[i] = acc0[i] + ws * Float32(part0[Int32(i)])
                            acc1[i] = acc1[i] + ws * Float32(part1[Int32(i)])

            if cutlass.const_expr(vector_output):
                dst0 = get_ptr_as_int64(
                    output, elem_offset_3d_i64(output, q_idx, head_idx, dim0)
                )
                dst1 = get_ptr_as_int64(
                    output, elem_offset_3d_i64(output, q_idx, head_idx, dim1)
                )
                store_v4_bf16x2(
                    dst0,
                    acc0[0],
                    acc0[1],
                    acc0[2],
                    acc0[3],
                    acc0[4],
                    acc0[5],
                    acc0[6],
                    acc0[7],
                )
                store_v4_bf16x2(
                    dst1,
                    acc1[0],
                    acc1[1],
                    acc1[2],
                    acc1[3],
                    acc1[4],
                    acc1[5],
                    acc1[6],
                    acc1[7],
                )
            else:
                out0 = cute.make_tensor(
                    output.iterator + elem_offset_3d_i64(output, q_idx, head_idx, dim0),
                    cute.make_layout((8,), stride=(output.stride[2],)),
                )
                out1 = cute.make_tensor(
                    output.iterator + elem_offset_3d_i64(output, q_idx, head_idx, dim1),
                    cute.make_layout((8,), stride=(output.stride[2],)),
                )
                for i in cutlass.range_constexpr(8):
                    out0[Int32(i)] = acc0[i].to(output.element_type)
                    out1[Int32(i)] = acc1[i].to(output.element_type)
        h_off += Int32(_REG_MERGE_WARPS)


@cute.jit
def _merge_split_partials_reg_direct_split_d(
    tmp_output: cute.Tensor,
    tmp_lse: cute.Tensor,
    output: cute.Tensor,
    attn_sink: cute.Tensor,
    heads_per_cta: Int32,
    *,
    has_sink: cutlass.Constexpr,
    static_num_chunks: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
):
    """Split-D register-direct merge (2 warps/head x 4 heads/iter = 8 active warps, 0 SMEM, 0 bar.sync)."""
    tid = Int32(cute.arch.thread_idx()[0])
    lane = cute.arch.lane_idx()
    warp_id = tid >> Int32(5)
    d_warp = warp_id & Int32(1)
    h_warp = warp_id >> Int32(1)
    q_idx, head_block, _ = cute.arch.block_idx()
    q_idx = Int32(q_idx)
    head_block = Int32(head_block)
    num_heads = Int32(output.shape[1])

    s_count = int(static_num_chunks)
    _, red_offsets = _reg_direct_reduction_plan(s_count)

    dim0 = (d_warp * Int32(32) + lane) * Int32(8)
    acc = cute.make_rmem_tensor(8, Float32)

    h_off = h_warp
    while h_off < heads_per_cta:
        head_idx = head_block * heads_per_cta + h_off
        if head_idx < num_heads:
            lse_val = Float32(_NEG_INF)
            if lane < Int32(s_count):
                lse_val = ld_global_f32(
                    get_ptr_as_int64(
                        tmp_lse, elem_offset_3d_i64(tmp_lse, q_idx, head_idx, lane)
                    )
                )
            m = lse_val
            for off in cutlass.range_constexpr(len(red_offsets)):
                m = attention_ops.fmax(
                    m, cute.arch.shuffle_sync_bfly(m, offset=red_offsets[off])
                )
            w_lane = Float32(0.0)
            if lane < Int32(s_count) and lse_val != Float32(_NEG_INF):
                w_lane = _exp2_approx_ftz_f32(lse_val - m)
            d = w_lane
            for off in cutlass.range_constexpr(len(red_offsets)):
                d = d + cute.arch.shuffle_sync_bfly(d, offset=red_offsets[off])
            w_norm = Float32(0.0)
            if lane < Int32(s_count) and d != Float32(0.0):
                scale = Float32(0.0)
                if cutlass.const_expr(has_sink):
                    sink_m = Float32(attn_sink[head_idx] * attention_ops.LOG2_E)
                    new_m = attention_ops.fmax(m, sink_m)
                    prev_scale = _exp2_approx_ftz_f32(m - new_m)
                    sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                    scale = prev_scale * cute.arch.rcp_approx(
                        d * prev_scale + sink_scale
                    )
                else:
                    scale = cute.arch.rcp_approx(d)
                w_norm = w_lane * scale

            for i in cutlass.range_constexpr(8):
                acc[i] = Float32(0.0)

            for s in cutlass.range_constexpr(s_count):
                ws = cute.arch.shuffle_sync(w_norm, Int32(s))
                if ws != Float32(0.0):
                    if cutlass.const_expr(vector_partials):
                        src = get_ptr_as_int64(
                            tmp_output,
                            elem_offset_4d_i64(
                                tmp_output, q_idx, head_idx, Int32(s), dim0
                            ),
                        )
                        x0, x1, x2, x3 = ld_global_v4_u32(src)
                        i = 0
                        for x in (x0, x1, x2, x3):
                            acc[i] = acc[i] + ws * _u32_to_f32(x << Uint32(16))
                            acc[i + 1] = acc[i + 1] + ws * _u32_to_f32(
                                x & Uint32(0xFFFF0000)
                            )
                            i += 2
                    else:
                        part_vec = cute.make_tensor(
                            tmp_output.iterator
                            + elem_offset_4d_i64(
                                tmp_output, q_idx, head_idx, Int32(s), dim0
                            ),
                            cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                        )
                        for i in cutlass.range_constexpr(8):
                            acc[i] = acc[i] + ws * Float32(part_vec[Int32(i)])

            if cutlass.const_expr(vector_output):
                dst = get_ptr_as_int64(
                    output, elem_offset_3d_i64(output, q_idx, head_idx, dim0)
                )
                store_v4_bf16x2(
                    dst,
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                    acc[4],
                    acc[5],
                    acc[6],
                    acc[7],
                )
            else:
                out_vec = cute.make_tensor(
                    output.iterator + elem_offset_3d_i64(output, q_idx, head_idx, dim0),
                    cute.make_layout((8,), stride=(output.stride[2],)),
                )
                for i in cutlass.range_constexpr(8):
                    out_vec[Int32(i)] = acc[i].to(output.element_type)
        h_off += Int32(_REG_MERGE_WARPS // 2)


@cute.jit
def _merge_split_partials_reg_direct_c1_fast(
    tmp_output: cute.Tensor,
    tmp_lse: cute.Tensor,
    output: cute.Tensor,
    attn_sink: cute.Tensor,
    heads_per_cta: Int32,
    *,
    has_sink: cutlass.Constexpr,
    static_num_chunks: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
):
    """Zero-SMEM <=188-CTA intra-warp Split-S merge for M <= 8, 1 <= S <= 32."""
    tid = Int32(cute.arch.thread_idx()[0])
    lane = cute.arch.lane_idx()
    warp_id = tid >> Int32(5)
    vec_in_warp = lane & Int32(7)
    s_group = lane >> Int32(3)
    q_idx, head_block, _ = cute.arch.block_idx()
    q_idx = Int32(q_idx)
    head_block = Int32(head_block)
    num_heads = Int32(output.shape[1])

    s_count = int(static_num_chunks)
    _, red_offsets = _reg_direct_reduction_plan(s_count)
    s_iters = (s_count + 3) // 4

    dim0 = (warp_id * Int32(8) + vec_in_warp) * Int32(8)
    acc = cute.make_rmem_tensor(8, Float32)

    h_off = Int32(0)
    while h_off < heads_per_cta:
        head_idx = head_block * heads_per_cta + h_off
        if head_idx < num_heads:
            lse_val = Float32(_NEG_INF)
            if lane < Int32(s_count):
                lse_val = ld_global_f32(
                    get_ptr_as_int64(
                        tmp_lse, elem_offset_3d_i64(tmp_lse, q_idx, head_idx, lane)
                    )
                )
            m = lse_val
            for off in cutlass.range_constexpr(len(red_offsets)):
                m = attention_ops.fmax(
                    m, cute.arch.shuffle_sync_bfly(m, offset=red_offsets[off])
                )
            w_lane = Float32(0.0)
            if lane < Int32(s_count) and lse_val != Float32(_NEG_INF):
                w_lane = _exp2_approx_ftz_f32(lse_val - m)
            d = w_lane
            for off in cutlass.range_constexpr(len(red_offsets)):
                d = d + cute.arch.shuffle_sync_bfly(d, offset=red_offsets[off])
            w_norm = Float32(0.0)
            if lane < Int32(s_count) and d != Float32(0.0):
                scale = Float32(0.0)
                if cutlass.const_expr(has_sink):
                    sink_m = Float32(attn_sink[head_idx] * attention_ops.LOG2_E)
                    new_m = attention_ops.fmax(m, sink_m)
                    prev_scale = _exp2_approx_ftz_f32(m - new_m)
                    sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                    scale = prev_scale * cute.arch.rcp_approx(
                        d * prev_scale + sink_scale
                    )
                else:
                    scale = cute.arch.rcp_approx(d)
                w_norm = w_lane * scale

            for i in cutlass.range_constexpr(8):
                acc[i] = Float32(0.0)

            for k in cutlass.range_constexpr(s_iters):
                slot = Int32(k * 4) + s_group
                if cutlass.const_expr(k * 4 + 3 < s_count):
                    ws = cute.arch.shuffle_sync(w_norm, slot)
                    if ws != Float32(0.0):
                        if cutlass.const_expr(vector_partials):
                            src = get_ptr_as_int64(
                                tmp_output,
                                elem_offset_4d_i64(
                                    tmp_output, q_idx, head_idx, slot, dim0
                                ),
                            )
                            x0, x1, x2, x3 = ld_global_v4_u32(src)
                            i = 0
                            for x in (x0, x1, x2, x3):
                                acc[i] = acc[i] + ws * _u32_to_f32(x << Uint32(16))
                                acc[i + 1] = acc[i + 1] + ws * _u32_to_f32(
                                    x & Uint32(0xFFFF0000)
                                )
                                i += 2
                        else:
                            part_vec = cute.make_tensor(
                                tmp_output.iterator
                                + elem_offset_4d_i64(
                                    tmp_output, q_idx, head_idx, slot, dim0
                                ),
                                cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                            )
                            for i in cutlass.range_constexpr(8):
                                acc[i] = acc[i] + ws * Float32(part_vec[Int32(i)])
                else:
                    safe_slot = Int32(0)
                    if slot < Int32(s_count):
                        safe_slot = slot
                    ws = cute.arch.shuffle_sync(w_norm, safe_slot)
                    if slot < Int32(s_count) and ws != Float32(0.0):
                        if cutlass.const_expr(vector_partials):
                            src = get_ptr_as_int64(
                                tmp_output,
                                elem_offset_4d_i64(
                                    tmp_output, q_idx, head_idx, slot, dim0
                                ),
                            )
                            x0, x1, x2, x3 = ld_global_v4_u32(src)
                            i = 0
                            for x in (x0, x1, x2, x3):
                                acc[i] = acc[i] + ws * _u32_to_f32(x << Uint32(16))
                                acc[i + 1] = acc[i + 1] + ws * _u32_to_f32(
                                    x & Uint32(0xFFFF0000)
                                )
                                i += 2
                        else:
                            part_vec = cute.make_tensor(
                                tmp_output.iterator
                                + elem_offset_4d_i64(
                                    tmp_output, q_idx, head_idx, slot, dim0
                                ),
                                cute.make_layout((8,), stride=(tmp_output.stride[3],)),
                            )
                            for i in cutlass.range_constexpr(8):
                                acc[i] = acc[i] + ws * Float32(part_vec[Int32(i)])

            if cutlass.const_expr(s_count > 2):
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + cute.arch.shuffle_sync_bfly(acc[i], offset=16)
            if cutlass.const_expr(s_count > 1):
                for i in cutlass.range_constexpr(8):
                    acc[i] = acc[i] + cute.arch.shuffle_sync_bfly(acc[i], offset=8)

            if s_group == Int32(0):
                if cutlass.const_expr(vector_output):
                    dst = get_ptr_as_int64(
                        output, elem_offset_3d_i64(output, q_idx, head_idx, dim0)
                    )
                    store_v4_bf16x2(
                        dst,
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                        acc[4],
                        acc[5],
                        acc[6],
                        acc[7],
                    )
                else:
                    out_vec = cute.make_tensor(
                        output.iterator
                        + elem_offset_3d_i64(output, q_idx, head_idx, dim0),
                        cute.make_layout((8,), stride=(output.stride[2],)),
                    )
                    for i in cutlass.range_constexpr(8):
                        out_vec[Int32(i)] = acc[i].to(output.element_type)
        h_off += Int32(1)


class SparseMLASplitDecodeMergeKernel:
    """Reduce normalized chunk partials into the final decode output."""

    def __init__(
        self,
        static_num_chunks: int | None = None,
        vector_output: bool = True,
        vector_partials: bool = True,
        use_pdl: bool = False,
        reg_direct: bool = False,
        m_hint: int | None = None,
        reg_direct_mode: int | None = None,
        c1_fast_max_ctas: int | None = None,
    ):
        self.static_num_chunks = static_num_chunks
        self.vector_output = bool(vector_output)
        self.vector_partials = bool(vector_partials)
        self.use_pdl = bool(use_pdl)
        if reg_direct_mode is not None:
            mode = int(reg_direct_mode)
            if static_num_chunks is None or not (
                1 <= int(static_num_chunks) <= _REG_MERGE_HARD_MAX_CHUNKS
            ):
                mode = _REG_MERGE_MODE_LEGACY
        elif (
            reg_direct
            and static_num_chunks is not None
            and 1 <= int(static_num_chunks) <= _reg_merge_max_chunks(m_hint)
        ):
            mode = _REG_MERGE_MODE_BASE
        else:
            mode = _REG_MERGE_MODE_LEGACY
        self.reg_direct_mode = mode
        self.reg_direct = mode != _REG_MERGE_MODE_LEGACY
        self.c1_fast_max_ctas = (
            _resolve_c1_fast_max_ctas(c1_fast_max_ctas)
            if mode == _REG_MERGE_MODE_C1_FAST
            else 0
        )

    @cute.jit
    def __call__(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        num_chunks_ptr: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.reg_direct_mode == _REG_MERGE_MODE_C1_FAST):
            heads_per_cta = _select_c1_fast_heads_per_cta(
                output.shape[0], output.shape[1], Int32(self.c1_fast_max_ctas)
            )
            grid_y = (output.shape[1] + heads_per_cta - Int32(1)) // heads_per_cta
            self.kernel_reg_direct_c1_fast(
                tmp_output,
                tmp_lse,
                output,
                heads_per_cta,
            ).launch(
                grid=(output.shape[0], grid_y, 1),
                block=[_REG_MERGE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            return
        if cutlass.const_expr(self.reg_direct_mode == _REG_MERGE_MODE_SPLIT_D):
            heads_per_cta = _select_split_d_heads_per_cta(
                output.shape[0], output.shape[1]
            )
            grid_y = (output.shape[1] + heads_per_cta - Int32(1)) // heads_per_cta
            self.kernel_reg_direct_split_d(
                tmp_output,
                tmp_lse,
                output,
                heads_per_cta,
            ).launch(
                grid=(output.shape[0], grid_y, 1),
                block=[_REG_MERGE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            return
        if cutlass.const_expr(self.reg_direct_mode == _REG_MERGE_MODE_BASE):
            heads_per_cta = _select_reg_direct_heads_per_cta(
                output.shape[0], output.shape[1]
            )
            grid_y = (output.shape[1] + heads_per_cta - Int32(1)) // heads_per_cta
            self.kernel_reg_direct(
                tmp_output,
                tmp_lse,
                output,
                heads_per_cta,
            ).launch(
                grid=(output.shape[0], grid_y, 1),
                block=[_REG_MERGE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            return
        grid_z = Int32(_MLA_SCALE_GROUPS)
        if output.shape[0] >= Int32(8) and output.shape[2] == Int32(_MLA_NOPE_DIM):
            grid_z = Int32(1)
        self.kernel(
            tmp_output,
            tmp_lse,
            num_chunks_ptr,
            output,
        ).launch(
            grid=(output.shape[0], output.shape[1], grid_z),
            block=[_MERGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_reg_direct(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        output: cute.Tensor,
        heads_per_cta: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        _merge_split_partials_reg_direct(
            tmp_output,
            tmp_lse,
            output,
            tmp_lse,
            heads_per_cta,
            has_sink=False,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )

    @cute.kernel
    def kernel_reg_direct_split_d(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        output: cute.Tensor,
        heads_per_cta: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        _merge_split_partials_reg_direct_split_d(
            tmp_output,
            tmp_lse,
            output,
            tmp_lse,
            heads_per_cta,
            has_sink=False,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )

    @cute.kernel
    def kernel_reg_direct_c1_fast(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        output: cute.Tensor,
        heads_per_cta: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        _merge_split_partials_reg_direct_c1_fast(
            tmp_output,
            tmp_lse,
            output,
            tmp_lse,
            heads_per_cta,
            has_sink=False,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )

    @cute.kernel
    def kernel(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        num_chunks_ptr: cute.Tensor,
        output: cute.Tensor,
    ):
        smem = cutlass_utils.SmemAllocator()
        scratch = smem.allocate_tensor(
            Float32, cute.make_layout(_MERGE_SMEM_FLOATS), 16
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.static_num_chunks is None):
            num_chunks = Int32(num_chunks_ptr[Int32(0)])
        else:
            num_chunks = Int32(self.static_num_chunks)
        _merge_split_partials(
            tmp_output,
            tmp_lse,
            output,
            tmp_lse,
            num_chunks,
            scratch,
            has_sink=False,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )


class SparseMLASplitDecodeSinkMergeKernel:
    """Reduce chunk partials and fold a zero-value attention sink into softmax."""

    def __init__(
        self,
        static_num_chunks: int | None = None,
        vector_output: bool = True,
        vector_partials: bool = True,
        use_pdl: bool = False,
        reg_direct: bool = False,
        m_hint: int | None = None,
        reg_direct_mode: int | None = None,
        c1_fast_max_ctas: int | None = None,
    ):
        self.static_num_chunks = static_num_chunks
        self.vector_output = bool(vector_output)
        self.vector_partials = bool(vector_partials)
        self.use_pdl = bool(use_pdl)
        if reg_direct_mode is not None:
            mode = int(reg_direct_mode)
            if static_num_chunks is None or not (
                1 <= int(static_num_chunks) <= _REG_MERGE_HARD_MAX_CHUNKS
            ):
                mode = _REG_MERGE_MODE_LEGACY
        elif (
            reg_direct
            and static_num_chunks is not None
            and 1 <= int(static_num_chunks) <= _reg_merge_max_chunks(m_hint)
        ):
            mode = _REG_MERGE_MODE_BASE
        else:
            mode = _REG_MERGE_MODE_LEGACY
        self.reg_direct_mode = mode
        self.reg_direct = mode != _REG_MERGE_MODE_LEGACY
        self.c1_fast_max_ctas = (
            _resolve_c1_fast_max_ctas(c1_fast_max_ctas)
            if mode == _REG_MERGE_MODE_C1_FAST
            else 0
        )

    @cute.jit
    def __call__(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        num_chunks_ptr: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.reg_direct_mode == _REG_MERGE_MODE_C1_FAST):
            heads_per_cta = _select_c1_fast_heads_per_cta(
                output.shape[0], output.shape[1], Int32(self.c1_fast_max_ctas)
            )
            grid_y = (output.shape[1] + heads_per_cta - Int32(1)) // heads_per_cta
            self.kernel_reg_direct_c1_fast(
                tmp_output,
                tmp_lse,
                attn_sink,
                output,
                heads_per_cta,
            ).launch(
                grid=(output.shape[0], grid_y, 1),
                block=[_REG_MERGE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            return
        if cutlass.const_expr(self.reg_direct_mode == _REG_MERGE_MODE_SPLIT_D):
            heads_per_cta = _select_split_d_heads_per_cta(
                output.shape[0], output.shape[1]
            )
            grid_y = (output.shape[1] + heads_per_cta - Int32(1)) // heads_per_cta
            self.kernel_reg_direct_split_d(
                tmp_output,
                tmp_lse,
                attn_sink,
                output,
                heads_per_cta,
            ).launch(
                grid=(output.shape[0], grid_y, 1),
                block=[_REG_MERGE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            return
        if cutlass.const_expr(self.reg_direct_mode == _REG_MERGE_MODE_BASE):
            heads_per_cta = _select_reg_direct_heads_per_cta(
                output.shape[0], output.shape[1]
            )
            grid_y = (output.shape[1] + heads_per_cta - Int32(1)) // heads_per_cta
            self.kernel_reg_direct(
                tmp_output,
                tmp_lse,
                attn_sink,
                output,
                heads_per_cta,
            ).launch(
                grid=(output.shape[0], grid_y, 1),
                block=[_REG_MERGE_THREADS, 1, 1],
                stream=stream,
                use_pdl=self.use_pdl,
            )
            return
        grid_z = Int32(_MLA_SCALE_GROUPS)
        if output.shape[0] >= Int32(8) and output.shape[2] == Int32(_MLA_NOPE_DIM):
            grid_z = Int32(1)
        self.kernel(
            tmp_output,
            tmp_lse,
            num_chunks_ptr,
            attn_sink,
            output,
        ).launch(
            grid=(output.shape[0], output.shape[1], grid_z),
            block=[_MERGE_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_reg_direct(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        heads_per_cta: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        _merge_split_partials_reg_direct(
            tmp_output,
            tmp_lse,
            output,
            attn_sink,
            heads_per_cta,
            has_sink=True,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )

    @cute.kernel
    def kernel_reg_direct_split_d(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        heads_per_cta: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        _merge_split_partials_reg_direct_split_d(
            tmp_output,
            tmp_lse,
            output,
            attn_sink,
            heads_per_cta,
            has_sink=True,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )

    @cute.kernel
    def kernel_reg_direct_c1_fast(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
        heads_per_cta: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        _merge_split_partials_reg_direct_c1_fast(
            tmp_output,
            tmp_lse,
            output,
            attn_sink,
            heads_per_cta,
            has_sink=True,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )

    @cute.kernel
    def kernel(
        self,
        tmp_output: cute.Tensor,
        tmp_lse: cute.Tensor,
        num_chunks_ptr: cute.Tensor,
        attn_sink: cute.Tensor,
        output: cute.Tensor,
    ):
        smem = cutlass_utils.SmemAllocator()
        scratch = smem.allocate_tensor(
            Float32, cute.make_layout(_MERGE_SMEM_FLOATS), 16
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.static_num_chunks is None):
            num_chunks = Int32(num_chunks_ptr[Int32(0)])
        else:
            num_chunks = Int32(self.static_num_chunks)
        _merge_split_partials(
            tmp_output,
            tmp_lse,
            output,
            attn_sink,
            num_chunks,
            scratch,
            has_sink=True,
            static_num_chunks=self.static_num_chunks,
            vector_output=self.vector_output,
            vector_partials=self.vector_partials,
        )


@lru_cache(maxsize=None)
def _build_sparse_mla_split_merge_kernel(
    static_num_chunks: int | None = None,
    vector_output: bool = True,
    vector_partials: bool = True,
    use_pdl: bool = False,
    reg_direct: bool = False,
    m_hint: int | None = None,
    reg_direct_mode: int | None = None,
    c1_fast_max_ctas: int | None = None,
) -> SparseMLASplitDecodeMergeKernel:
    return SparseMLASplitDecodeMergeKernel(
        static_num_chunks,
        vector_output,
        vector_partials,
        use_pdl=use_pdl,
        reg_direct=reg_direct,
        m_hint=m_hint,
        reg_direct_mode=reg_direct_mode,
        c1_fast_max_ctas=c1_fast_max_ctas,
    )


@lru_cache(maxsize=None)
def _build_sparse_mla_split_sink_merge_kernel(
    static_num_chunks: int | None = None,
    vector_output: bool = True,
    vector_partials: bool = True,
    use_pdl: bool = False,
    reg_direct: bool = False,
    m_hint: int | None = None,
    reg_direct_mode: int | None = None,
    c1_fast_max_ctas: int | None = None,
) -> SparseMLASplitDecodeSinkMergeKernel:
    return SparseMLASplitDecodeSinkMergeKernel(
        static_num_chunks,
        vector_output,
        vector_partials,
        use_pdl=use_pdl,
        reg_direct=reg_direct,
        m_hint=m_hint,
        reg_direct_mode=reg_direct_mode,
        c1_fast_max_ctas=c1_fast_max_ctas,
    )


def _merge_vector_tensor(tensor: torch.Tensor) -> bool:
    """True when every 8-element row segment of ``tensor`` is a 16-byte-aligned bf16 vector."""
    return bool(
        tensor.dtype == torch.bfloat16
        and int(tensor.stride(-1)) == 1
        and (hasattr(tensor, "fake_mode") or int(tensor.data_ptr()) % 16 == 0)
        and all((int(st) * 2) % 16 == 0 for st in tensor.stride()[:-1])
    )


def clear_sparse_mla_merge_kernel_cache() -> None:
    _build_sparse_mla_split_merge_kernel.cache_clear()
    _build_sparse_mla_split_sink_merge_kernel.cache_clear()


def _sparse_mla_split_decode_merge_flat_launch(
    tmp_output: torch.Tensor,
    tmp_lse: torch.Tensor,
    num_chunks_ptr: torch.Tensor,
    output: torch.Tensor,
    attn_sink: torch.Tensor,
    contract_tmp_output: torch.Tensor,
    contract_tmp_lse: torch.Tensor,
    contract_output: torch.Tensor,
    static_num_chunks: int,
    has_attn_sink: bool,
    _prepared: object | None = None,
) -> object:
    if int(output.shape[0]) == 0:
        return None
    if _prepared is not None:
        if not has_attn_sink:
            merge_args = (
                _to_kernel_tensor(
                    tmp_output, _torch_to_cutlass_dtype(tmp_output.dtype)
                ),
                _to_kernel_tensor(tmp_lse, cutlass.Float32, assumed_align=4),
                _to_kernel_tensor(num_chunks_ptr, cutlass.Int32, assumed_align=4),
                _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
                current_cuda_stream(),
            )
        else:
            merge_args = (
                _to_kernel_tensor(
                    tmp_output, _torch_to_cutlass_dtype(tmp_output.dtype)
                ),
                _to_kernel_tensor(tmp_lse, cutlass.Float32, assumed_align=4),
                _to_kernel_tensor(num_chunks_ptr, cutlass.Int32, assumed_align=4),
                _to_kernel_tensor(attn_sink, cutlass.Float32, assumed_align=4),
                _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
                current_cuda_stream(),
            )
        return run_compiled(_prepared, merge_args)
    static_num_chunks_or_none = (
        int(static_num_chunks) if int(static_num_chunks) > 0 else None
    )
    vector_output = _merge_vector_tensor(output)
    vector_partials = _merge_vector_tensor(tmp_output)
    use_pdl = sm120_consumer_pdl_enabled(
        output.device, env_var="B12X_MLA_MERGE_PDL", default=True
    )
    m_rows = int(output.shape[0])
    reg_direct_mode = _select_reg_direct_mode(
        m_rows, static_num_chunks_or_none, int(output.shape[2])
    )
    reg_direct = reg_direct_mode != _REG_MERGE_MODE_LEGACY
    c1_fast_max_ctas = (
        _resolve_c1_fast_max_ctas(None, device=output.device)
        if reg_direct_mode == _REG_MERGE_MODE_C1_FAST
        else 0
    )
    if not has_attn_sink:
        merge_args = (
            _to_kernel_tensor(tmp_output, _torch_to_cutlass_dtype(tmp_output.dtype)),
            _to_kernel_tensor(tmp_lse, cutlass.Float32, assumed_align=4),
            _to_kernel_tensor(num_chunks_ptr, cutlass.Int32, assumed_align=4),
            _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
            current_cuda_stream(),
        )
        merge_kernel = _build_sparse_mla_split_merge_kernel(
            static_num_chunks_or_none,
            vector_output,
            vector_partials,
            use_pdl=use_pdl,
            reg_direct=reg_direct,
            reg_direct_mode=reg_direct_mode,
            c1_fast_max_ctas=c1_fast_max_ctas if c1_fast_max_ctas > 0 else None,
        )
        merge_cache_key = (
            _tensor_compile_key(
                "tmp_output",
                contract_tmp_output,
                dynamic_dims=(0, 2),
                dynamic_strides=(2,),
            ),
            _tensor_compile_key(
                "tmp_lse",
                contract_tmp_lse,
                dynamic_dims=(0, 2),
                dynamic_strides=(0, 1),
            ),
            _tensor_meta_key(num_chunks_ptr),
            _tensor_compile_key(
                "output",
                contract_output,
                dynamic_dims=(0,),
            ),
            str(tmp_output.dtype),
            str(output.dtype),
            static_num_chunks_or_none,
            int(vector_output),
            int(vector_partials),
            int(use_pdl),
            int(reg_direct_mode),
            int(c1_fast_max_ctas),
        )
        merge_spec = KernelCompileSpec.from_key(
            "attention.mla.merge",
            14,
            merge_cache_key,
            labels=(
                "tmp_output",
                "tmp_lse",
                "num_chunks_ptr",
                "output",
                "tmp_output_dtype",
                "output_dtype",
                "static_num_chunks",
                "vector_output",
                "vector_partials",
                "use_pdl",
                "reg_direct_mode",
                "c1_fast_max_ctas",
            ),
        )
        return b12x_launch(
            merge_kernel,
            compile_spec=merge_spec,
            compile_args=merge_args,
            runtime_args=merge_args,
        )

    merge_args = (
        _to_kernel_tensor(tmp_output, _torch_to_cutlass_dtype(tmp_output.dtype)),
        _to_kernel_tensor(tmp_lse, cutlass.Float32, assumed_align=4),
        _to_kernel_tensor(num_chunks_ptr, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(attn_sink, cutlass.Float32, assumed_align=4),
        _to_kernel_tensor(output, _torch_to_cutlass_dtype(output.dtype)),
        current_cuda_stream(),
    )
    merge_kernel = _build_sparse_mla_split_sink_merge_kernel(
        static_num_chunks_or_none,
        vector_output,
        vector_partials,
        use_pdl=use_pdl,
        reg_direct=reg_direct,
        reg_direct_mode=reg_direct_mode,
        c1_fast_max_ctas=c1_fast_max_ctas if c1_fast_max_ctas > 0 else None,
    )
    merge_cache_key = (
        _tensor_compile_key(
            "tmp_output",
            contract_tmp_output,
            dynamic_dims=(0, 2),
            dynamic_strides=(2,),
        ),
        _tensor_compile_key(
            "tmp_lse",
            contract_tmp_lse,
            dynamic_dims=(0, 2),
            dynamic_strides=(0, 1),
        ),
        _tensor_meta_key(num_chunks_ptr),
        _tensor_meta_key(attn_sink),
        _tensor_compile_key(
            "output",
            contract_output,
            dynamic_dims=(0,),
        ),
        str(tmp_output.dtype),
        str(output.dtype),
        "attn_sink",
        static_num_chunks_or_none,
        int(vector_output),
        int(vector_partials),
        int(use_pdl),
        int(reg_direct_mode),
        int(c1_fast_max_ctas),
    )
    merge_spec = KernelCompileSpec.from_key(
        "attention.mla.sink_merge",
        14,
        merge_cache_key,
        labels=(
            "tmp_output",
            "tmp_lse",
            "num_chunks_ptr",
            "attn_sink",
            "output",
            "tmp_output_dtype",
            "output_dtype",
            "kind",
            "static_num_chunks",
            "vector_output",
            "vector_partials",
            "use_pdl",
            "reg_direct_mode",
            "c1_fast_max_ctas",
        ),
    )
    return b12x_launch(
        merge_kernel,
        compile_spec=merge_spec,
        compile_args=merge_args,
        runtime_args=merge_args,
    )


@torch.library.custom_op(
    "b12x::sparse_mla_sm120_split_decode_merge",
    mutates_args=("output",),
)
def _sparse_mla_split_decode_merge_op(
    tmp_output: torch.Tensor,
    tmp_lse: torch.Tensor,
    num_chunks_ptr: torch.Tensor,
    output: torch.Tensor,
    attn_sink: torch.Tensor,
    contract_tmp_output: torch.Tensor,
    contract_tmp_lse: torch.Tensor,
    contract_output: torch.Tensor,
    static_num_chunks: int,
    has_attn_sink: bool,
) -> None:
    _sparse_mla_split_decode_merge_flat_launch(
        tmp_output,
        tmp_lse,
        num_chunks_ptr,
        output,
        attn_sink,
        contract_tmp_output,
        contract_tmp_lse,
        contract_output,
        static_num_chunks,
        has_attn_sink,
    )


@_sparse_mla_split_decode_merge_op.register_fake
def _sparse_mla_split_decode_merge_fake(
    tmp_output: torch.Tensor,
    tmp_lse: torch.Tensor,
    num_chunks_ptr: torch.Tensor,
    output: torch.Tensor,
    attn_sink: torch.Tensor,
    contract_tmp_output: torch.Tensor,
    contract_tmp_lse: torch.Tensor,
    contract_output: torch.Tensor,
    static_num_chunks: int,
    has_attn_sink: bool,
) -> None:
    return None


def run_sparse_mla_split_decode_merge(
    *,
    tmp_output: torch.Tensor | None = None,
    tmp_lse: torch.Tensor | None = None,
    num_chunks_ptr: torch.Tensor | None = None,
    num_chunks: int | None = None,
    output: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    workspace: object | None = None,
    binding: SparseMLASplitDecodeMergeBinding | None = None,
    _prepared: object | None = None,
) -> object:
    if binding is not None:
        extras = [
            name
            for name, value in (
                ("tmp_output", tmp_output),
                ("tmp_lse", tmp_lse),
                ("num_chunks_ptr", num_chunks_ptr),
                ("num_chunks", num_chunks),
                ("output", output),
                ("attn_sink", attn_sink),
                ("workspace", workspace),
            )
            if value is not None
        ]
        if extras:
            _raise_binding_extras("run_sparse_mla_split_decode_merge", extras)
        tmp_output = binding.tmp_output
        tmp_lse = binding.tmp_lse
        num_chunks_ptr = binding.num_chunks_ptr
        num_chunks = binding.num_chunks
        output = binding.output
        attn_sink = binding.attn_sink
        workspace = binding.scratch

    tmp_output = _require_bound_arg(
        tmp_output,
        api_name="run_sparse_mla_split_decode_merge",
        name="tmp_output",
    )
    tmp_lse = _require_bound_arg(
        tmp_lse,
        api_name="run_sparse_mla_split_decode_merge",
        name="tmp_lse",
    )
    num_chunks_ptr = _require_bound_arg(
        num_chunks_ptr,
        api_name="run_sparse_mla_split_decode_merge",
        name="num_chunks_ptr",
    )
    output = _require_bound_arg(
        output,
        api_name="run_sparse_mla_split_decode_merge",
        name="output",
    )

    if tmp_output.device != output.device or tmp_lse.device != output.device:
        raise ValueError("sparse MLA merge tensors must be on the same device")
    if tmp_lse.dtype != torch.float32:
        raise TypeError(f"tmp_lse must have dtype torch.float32, got {tmp_lse.dtype}")
    if tmp_output.dtype != output.dtype:
        raise TypeError(
            f"tmp_output dtype {tmp_output.dtype} must match output dtype {output.dtype}"
        )
    if tmp_output.ndim != 4:
        raise ValueError(
            f"tmp_output must have shape [rows, heads, chunks, dim], got {tuple(tmp_output.shape)}"
        )
    if tmp_lse.ndim != 3:
        raise ValueError(
            f"tmp_lse must have shape [rows, heads, chunks], got {tuple(tmp_lse.shape)}"
        )
    if output.ndim != 3:
        raise ValueError(
            f"output must have shape [rows, heads, dim], got {tuple(output.shape)}"
        )
    if (
        int(tmp_output.shape[0]) < int(output.shape[0])
        or int(tmp_output.shape[1]) < int(output.shape[1])
        or int(tmp_output.shape[3]) < int(output.shape[2])
        or int(tmp_lse.shape[0]) < int(output.shape[0])
        or int(tmp_lse.shape[1]) < int(output.shape[1])
        or int(tmp_lse.shape[2]) < int(tmp_output.shape[2])
    ):
        raise ValueError(
            "sparse MLA merge scratch/output shapes are inconsistent: "
            f"tmp_output={tuple(tmp_output.shape)} tmp_lse={tuple(tmp_lse.shape)} "
            f"output={tuple(output.shape)}"
        )
    _validate_tensor_storage_bounds(tmp_output, name="sparse MLA merge tmp_output")
    _validate_tensor_storage_bounds(tmp_lse, name="sparse MLA merge tmp_lse")
    _validate_tensor_storage_bounds(output, name="sparse MLA merge output")
    _validate_split_control_tensor(
        num_chunks_ptr,
        name="num_chunks_ptr",
        device=output.device,
    )
    if num_chunks is not None:
        num_chunks = int(num_chunks)
        if num_chunks <= 0:
            raise ValueError(f"num_chunks must be positive, got {num_chunks}")
        if num_chunks > min(int(tmp_output.shape[2]), _SPLIT_MAX_CHUNKS):
            raise ValueError(
                "num_chunks exceeds merge scratch capacity: "
                f"{num_chunks} > min({int(tmp_output.shape[2])}, {_SPLIT_MAX_CHUNKS})"
            )
    _cto = getattr(workspace, "_contract_tmp_output", None)
    _ctl = getattr(workspace, "_contract_tmp_lse", None)
    _co = getattr(workspace, "_contract_output", None)

    has_attn_sink = attn_sink is not None
    if has_attn_sink:
        attn_sink = attn_sink.detach()
        if attn_sink.dtype != torch.float32:
            raise ValueError(
                f"attn_sink must have dtype torch.float32, got {attn_sink.dtype}"
            )
        if attn_sink.device != output.device:
            raise ValueError("attn_sink must be on the same CUDA device as output")
        if attn_sink.ndim != 1 or int(attn_sink.shape[0]) != int(output.shape[1]):
            raise ValueError(
                f"attn_sink must have shape ({int(output.shape[1])},), got {tuple(attn_sink.shape)}"
            )
        if not attn_sink.is_contiguous():
            raise ValueError("attn_sink must be contiguous for the fused merge path")

    if int(output.shape[0]) == 0:
        return

    return _sparse_mla_split_decode_merge_flat_launch(
        tmp_output,
        tmp_lse,
        num_chunks_ptr,
        output,
        attn_sink if attn_sink is not None else tmp_lse,
        _cto if _cto is not None else tmp_output,
        _ctl if _ctl is not None else tmp_lse,
        _co if _co is not None else output,
        int(num_chunks or 0),
        bool(has_attn_sink),
        _prepared,
    )


__all__ = [
    "SparseMLASplitDecodeMergeBinding",
    "build_sparse_mla_split_decode_merge_binding",
    "clear_sparse_mla_merge_kernel_cache",
    "plan_reg_direct_launch",
    "run_sparse_mla_split_decode_merge",
]
