# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 AllReduce-bubble L2 expert pre-warming (CHRONO-EXPERT).

During multi-GPU Push-v2 PCIe/RoCE AllReduce (``J_XF``), 40 CTAs spin waiting
for peer GPU writes while the remaining CTAs (up to 148 on RTX PRO 6000) and
Blackwell's 1.8 TB/s GDDR7 + 128 MiB L2 cache sit largely idle for 8-20 us per
layer. This module uses that communication bubble to pre-warm predicted
next-layer routed expert FC1 weights (``w13_rp``) into SM120 L2 via:

  - ``mode="tma_bulk"``: ``cp.async.bulk.prefetch.L2.global [addr], nbytes;``
    (Blackwell TMA bulk L2 prefetch issuing 4 KiB contiguous bursts from
    ``tid == 0`` with zero LSU slot pressure and minimal register footprint).
  - ``mode="evict_last"``: adjacent 128-byte ``prefetch.global.L2::evict_last``
    hints (256 B sector pairs with high L2 retention priority; requires
    128-byte base and stride alignment).

Every prefetch path enforces:
  1. **Zero OOB fault risk**: every predicted expert ID loaded from global
     memory is bounds-checked (``0 <= eid < num_experts``), all chunk/line
     cursors and byte offsets use 64-bit ``Int64`` arithmetic (preventing
     32-bit wrap), and trailing bytes are clipped against both
     ``max_bytes_per_expert`` and ``expert_stride_bytes``.
  2. **Best-effort low-overhead early exit**: idle CTAs check ``xf_done_ptr``
     before every chunk and exit the drain loop once Push-v2 completes; active
     ``J_XF`` CTAs issue at most one chunk per poll miss from ``tid == 0``
     only, carrying a disjoint ``Int64`` cursor across polls. Already-issued
     L2 prefetch hints remain asynchronous in the memory subsystem.
  3. **Disjoint active/idle work partitioning**: active ``J_XF`` chunks own
     residues ``0 .. PUSH_V2_CHUNKS - 1 (mod grid_ctas)`` while idle CTAs own
     ``PUSH_V2_CHUNKS + (bid - start_bid) (mod grid_ctas)``, preventing
     duplicate L2 traffic and bounding nominal bytes by ``l2_budget_bytes``.
  4. **Bit-exact outputs**: prefetch hints never modify registers, shared
     memory, or output tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.memory import prefetch_global_l2_evict_last
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x._lib.utils.pointers import make_ptr

from ._intrinsics import (
    ld_relaxed_gpu_u32,
    ld_relaxed_sys_v4_u32,
    pack8_poszero,
    st_global_cg_v4_u32,
    v4_has_zero_bf16,
)
from ._layout import (
    attach_compiled_meta,
    materialize_default_executor,
    resolve_cuda_device_index,
    validate_compiled_meta,
)
from ._push_v2 import (
    PUSH_V2_CHUNKS,
    PUSH_V2_HIDDEN,
    sum2_bf16x8_canonical,
    sum3_bf16x8_canonical,
    sum4_bf16x8_canonical,
)

CHRONO_DEFAULT_L2_BUDGET_BYTES = 48 << 20  # 48 MiB cap inside SM120 128 MiB L2
CHRONO_PREFETCH_MODES = ("tma_bulk", "evict_last")
CHRONO_DEFAULT_TMA_CHUNK_BYTES = 4096
CHRONO_EVICT_LAST_LINE_BYTES = 256
CHRONO_PREWARM_THREADS = 256

# Explicit safe scalar bounds preventing Int32/Uint32 narrowing or cursor wrap.
CHRONO_MAX_L2_BUDGET_BYTES = (1 << 31) - 1
CHRONO_MAX_TMA_CHUNK_BYTES = 1 << 28
CHRONO_MAX_GRID_CTAS = 65535
CHRONO_MAX_THREADS = 1024
CHRONO_MAX_EXPERTS = 1 << 24


@dsl_user_op
def cp_async_bulk_prefetch_l2(
    gmem_addr: Int64, nbytes: Uint32, *, loc=None, ip=None
) -> None:
    """SM120 TMA bulk L2 prefetch (``cp.async.bulk.prefetch.L2.global``).

    Per NVIDIA PTX ISA, both ``gmem_addr`` and ``nbytes`` must be 16-byte
    aligned and strictly in-bounds; ``nbytes`` is a positive 32-bit byte count.
    """
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_ca_i32_ro(addr: Int64, *, loc=None, ip=None) -> Int32:
    """L1/L2 cached int32 load for predicted next-layer expert IDs."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.ca.s32 $0, [$1];",
            "=r,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def prefetch_global_l2_evict_last_256b(addr: Int64) -> None:
    """Issue two adjacent 128-byte ``prefetch.global.L2::evict_last`` hints."""
    prefetch_global_l2_evict_last(addr)
    prefetch_global_l2_evict_last(addr + Int64(128))


def w4a8_expert_w13_stride_bytes(
    intermediate: int,
    hidden: int = PUSH_V2_HIDDEN,
) -> int:
    """Exact byte stride of one expert's packed 4-bit W1+W3 FC1 weights (``w13_rp``)."""
    intermediate = int(intermediate)
    hidden = int(hidden)
    if intermediate <= 0 or hidden <= 0 or hidden % 32 != 0:
        raise ValueError(
            f"intermediate and hidden (% 32 == 0) must be positive, got ({intermediate}, {hidden})"
        )
    # Two projections (GATE + UP) * intermediate * hidden * 0.5 bytes/param = intermediate * hidden.
    return intermediate * hidden


def _validate_chrono_config(
    *,
    mode: str,
    l2_budget_bytes: int,
    tma_chunk_bytes: int,
    threads: int | None = None,
    grid_x: int | None = None,
) -> None:
    if mode not in CHRONO_PREFETCH_MODES:
        raise ValueError(f"mode must be one of {CHRONO_PREFETCH_MODES}, got {mode!r}")
    if l2_budget_bytes <= 0 or l2_budget_bytes > CHRONO_MAX_L2_BUDGET_BYTES:
        raise ValueError(
            f"l2_budget_bytes must be in [1, {CHRONO_MAX_L2_BUDGET_BYTES}], got {l2_budget_bytes}"
        )
    if (
        tma_chunk_bytes < 16
        or tma_chunk_bytes > CHRONO_MAX_TMA_CHUNK_BYTES
        or tma_chunk_bytes % 16 != 0
    ):
        raise ValueError(
            f"tma_chunk_bytes must be a multiple of 16 in [16, {CHRONO_MAX_TMA_CHUNK_BYTES}], "
            f"got {tma_chunk_bytes}"
        )
    if threads is not None:
        if threads <= 0 or threads > CHRONO_MAX_THREADS or threads % 32 != 0:
            raise ValueError(
                f"threads must be a positive multiple of 32 <= {CHRONO_MAX_THREADS}, got {threads}"
            )
    if grid_x is not None:
        if grid_x <= 0 or grid_x > CHRONO_MAX_GRID_CTAS:
            raise ValueError(
                f"grid_x must be in [1, {CHRONO_MAX_GRID_CTAS}], got {grid_x}"
            )


@dataclass(frozen=True)
class ChronoPrewarmPlan:
    """Bounded SM120 L2 pre-warm geometry matching device-side ``Int64`` math."""

    num_experts: int
    expert_stride_bytes: int
    max_predicted_experts: int
    effective_experts: int
    mode: str
    chunk_bytes: int
    chunks_per_expert: int
    total_chunks: int
    total_prefetch_bytes: int
    l2_budget_bytes: int


def compute_chrono_prewarm_plan(
    *,
    num_experts: int,
    expert_stride_bytes: int,
    max_predicted_experts: int,
    l2_budget_bytes: int = CHRONO_DEFAULT_L2_BUDGET_BYTES,
    mode: str = "tma_bulk",
    tma_chunk_bytes: int = CHRONO_DEFAULT_TMA_CHUNK_BYTES,
) -> ChronoPrewarmPlan:
    """Compute a strictly L2-budgeted, alignment-checked SM120 pre-warm plan."""
    num_experts = int(num_experts)
    expert_stride_bytes = int(expert_stride_bytes)
    max_predicted_experts = int(max_predicted_experts)
    l2_budget_bytes = int(l2_budget_bytes)
    tma_chunk_bytes = int(tma_chunk_bytes)

    _validate_chrono_config(
        mode=mode,
        l2_budget_bytes=l2_budget_bytes,
        tma_chunk_bytes=tma_chunk_bytes,
    )
    if num_experts <= 0 or num_experts > CHRONO_MAX_EXPERTS:
        raise ValueError(
            f"num_experts must be in [1, {CHRONO_MAX_EXPERTS}], got {num_experts}"
        )
    if max_predicted_experts < 0 or max_predicted_experts > CHRONO_MAX_EXPERTS:
        raise ValueError(
            f"max_predicted_experts must be in [0, {CHRONO_MAX_EXPERTS}], got {max_predicted_experts}"
        )
    req_align = 16 if mode == "tma_bulk" else 128
    if expert_stride_bytes <= 0 or expert_stride_bytes % req_align != 0:
        raise ValueError(
            f"expert_stride_bytes must be a positive multiple of {req_align} for "
            f"mode={mode!r}, got {expert_stride_bytes}"
        )
    chunk_bytes = (
        tma_chunk_bytes if mode == "tma_bulk" else CHRONO_EVICT_LAST_LINE_BYTES
    )

    if max_predicted_experts == 0:
        return ChronoPrewarmPlan(
            num_experts=num_experts,
            expert_stride_bytes=expert_stride_bytes,
            max_predicted_experts=0,
            effective_experts=0,
            mode=mode,
            chunk_bytes=chunk_bytes,
            chunks_per_expert=0,
            total_chunks=0,
            total_prefetch_bytes=0,
            l2_budget_bytes=l2_budget_bytes,
        )

    # Identical formula to chrono_compute_device_geometry on device.
    budget_experts = max(1, l2_budget_bytes // expert_stride_bytes)
    effective_experts = min(max_predicted_experts, num_experts, budget_experts)
    per_expert_bytes = min(expert_stride_bytes, l2_budget_bytes // effective_experts)
    granule = 16 if mode == "tma_bulk" else 128
    per_expert_bytes = (per_expert_bytes // granule) * granule
    if per_expert_bytes <= 0:
        return ChronoPrewarmPlan(
            num_experts=num_experts,
            expert_stride_bytes=expert_stride_bytes,
            max_predicted_experts=max_predicted_experts,
            effective_experts=0,
            mode=mode,
            chunk_bytes=chunk_bytes,
            chunks_per_expert=0,
            total_chunks=0,
            total_prefetch_bytes=0,
            l2_budget_bytes=l2_budget_bytes,
        )
    chunks_per_expert = (per_expert_bytes + chunk_bytes - 1) // chunk_bytes
    total_chunks = effective_experts * chunks_per_expert
    total_prefetch_bytes = effective_experts * per_expert_bytes
    return ChronoPrewarmPlan(
        num_experts=num_experts,
        expert_stride_bytes=expert_stride_bytes,
        max_predicted_experts=max_predicted_experts,
        effective_experts=effective_experts,
        mode=mode,
        chunk_bytes=chunk_bytes,
        chunks_per_expert=chunks_per_expert,
        total_chunks=total_chunks,
        total_prefetch_bytes=total_prefetch_bytes,
        l2_budget_bytes=l2_budget_bytes,
    )


@cute.jit
def chrono_compute_device_geometry(
    num_predicted: Int32,
    next_num_experts: Int32,
    expert_stride_bytes: Int64,
    *,
    use_tma_bulk: cutlass.Constexpr,
    l2_budget_bytes: cutlass.Constexpr,
    tma_chunk_bytes: cutlass.Constexpr = CHRONO_DEFAULT_TMA_CHUNK_BYTES,
) -> Tuple[Int64, Int64, Int64, Int64]:
    """Compute ``(eff_experts, per_exp_bytes, chunks_per_exp, total_chunks)`` in ``Int64``.

    Matches :func:`compute_chrono_prewarm_plan` identically so host plan and
    device loops always execute the exact same geometry without 32-bit wrap.
    """
    step = Int64(tma_chunk_bytes if use_tma_bulk else CHRONO_EVICT_LAST_LINE_BYTES)
    granule = Int64(16 if use_tma_bulk else 128)
    eff_experts = Int64(0)
    per_exp_bytes = Int64(0)
    chunks_per_exp = Int64(0)
    total_chunks = Int64(0)
    if (
        num_predicted > Int32(0)
        and next_num_experts > Int32(0)
        and expert_stride_bytes >= granule
    ):
        budget_e = Int64(l2_budget_bytes) // expert_stride_bytes
        if budget_e < Int64(1):
            budget_e = Int64(1)
        eff_experts = Int64(num_predicted)
        if Int64(next_num_experts) < eff_experts:
            eff_experts = Int64(next_num_experts)
        if budget_e < eff_experts:
            eff_experts = budget_e
        raw_per_e = Int64(l2_budget_bytes) // eff_experts
        if raw_per_e > expert_stride_bytes:
            raw_per_e = expert_stride_bytes
        per_exp_bytes = (raw_per_e // granule) * granule
        if per_exp_bytes > Int64(0):
            chunks_per_exp = (per_exp_bytes + step - Int64(1)) // step
            total_chunks = eff_experts * chunks_per_exp
        else:
            eff_experts = Int64(0)
    return eff_experts, per_exp_bytes, chunks_per_exp, total_chunks


@cute.jit
def chrono_prefetch_one_chunk(
    next_w13_base: Int64,
    next_expert_ids_base: Int64,
    eff_experts: Int64,
    next_num_experts: Int32,
    expert_stride_bytes: Int64,
    max_bytes_per_expert: Int64,
    chunk_cursor: Int64,
    chunks_per_expert: Int64,
    *,
    use_tma_bulk: cutlass.Constexpr,
    chunk_bytes: cutlass.Constexpr,
) -> Int32:
    """Issue one strictly bounds-checked, non-blocking SM120 L2 expert prefetch chunk.

    Returns ``Int32(1)`` when ``chunk_cursor`` was in ``[0, total_chunks)``,
    or ``Int32(0)`` once all chunks are exhausted. Invalid or out-of-bounds
    expert IDs (``< 0`` or ``>= next_num_experts``) or unaligned bases are
    skipped with zero global weight access.
    """
    issued = Int32(0)
    align_mask = Int64(15 if use_tma_bulk else 127)
    if (
        chunks_per_expert > Int64(0)
        and eff_experts > Int64(0)
        and next_num_experts > Int32(0)
        and max_bytes_per_expert > Int64(0)
        and (next_w13_base & align_mask) == Int64(0)
        and (expert_stride_bytes & align_mask) == Int64(0)
        and chunk_cursor >= Int64(0)
    ):
        total_chunks = eff_experts * chunks_per_expert
        if chunk_cursor < total_chunks:
            issued = Int32(1)
            pred_idx = chunk_cursor // chunks_per_expert
            chunk_in_expert = chunk_cursor - pred_idx * chunks_per_expert
            eid = _ld_global_ca_i32_ro(next_expert_ids_base + pred_idx * Int64(4))
            if eid >= Int32(0) and eid < next_num_experts:
                limit_bytes = (
                    max_bytes_per_expert
                    if max_bytes_per_expert < expert_stride_bytes
                    else expert_stride_bytes
                )
                byte_off = chunk_in_expert * Int64(chunk_bytes)
                if byte_off < limit_bytes:
                    rem = limit_bytes - byte_off
                    addr = next_w13_base + Int64(eid) * expert_stride_bytes + byte_off
                    if cutlass.const_expr(use_tma_bulk):
                        nbytes_i64 = (
                            Int64(chunk_bytes) if rem >= Int64(chunk_bytes) else rem
                        )
                        nbytes_aligned = nbytes_i64 & Int64(~15)
                        if nbytes_aligned >= Int64(16):
                            cp_async_bulk_prefetch_l2(addr, nbytes_aligned.to(Uint32))
                    else:
                        if rem >= Int64(256):
                            prefetch_global_l2_evict_last_256b(addr)
                        elif rem >= Int64(128):
                            prefetch_global_l2_evict_last(addr)
    return issued


@cute.jit
def chrono_prefetch_bubble_drain(
    bid: Int32,
    tid: Int32,
    start_bid: Int32,
    grid_ctas: Int32,
    xf_done_ptr: Int64,
    target_done: Uint32,
    next_w13_base: Int64,
    next_expert_ids_base: Int64,
    num_predicted: Int32,
    next_num_experts: Int32,
    expert_stride_bytes: Int64,
    *,
    use_tma_bulk: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    l2_budget_bytes: cutlass.Constexpr,
    tma_chunk_bytes: cutlass.Constexpr = CHRONO_DEFAULT_TMA_CHUNK_BYTES,
    active_xf_chunks: cutlass.Constexpr = PUSH_V2_CHUNKS,
) -> None:
    """Idle-CTA cooperative AllReduce-shadow L2 expert pre-warm.

    Partitioned disjointly from active ``J_XF`` pollers: active chunks own
    residues ``0 .. active_xf_chunks - 1 (mod grid_ctas)``, while idle CTAs
    (``bid >= start_bid``) own ``active_xf_chunks + (bid - start_bid)``
    striding by ``Int64(grid_ctas)``. Checks ``xf_done_ptr`` before every
    chunk for prompt best-effort exit when AllReduce completes. Uses no shared
    memory and no CTA barriers.
    """
    eff_pred, per_exp_bytes, chunks_per_exp, total_chunks = (
        chrono_compute_device_geometry(
            num_predicted,
            next_num_experts,
            expert_stride_bytes,
            use_tma_bulk=use_tma_bulk,
            l2_budget_bytes=l2_budget_bytes,
            tma_chunk_bytes=tma_chunk_bytes,
        )
    )
    if total_chunks > Int64(0) and bid >= start_bid and grid_ctas > Int32(0):
        idle_slot = Int64(active_xf_chunks) + Int64(bid - start_bid)
        if idle_slot < Int64(grid_ctas):
            if cutlass.const_expr(use_tma_bulk):
                # Single-thread TMA bulk issuer per idle CTA: 4 KiB per hardware command.
                if tid == Int32(0):
                    cursor = idle_slot
                    stride = Int64(grid_ctas)
                    while (
                        cursor < total_chunks
                        and ld_relaxed_gpu_u32(xf_done_ptr) < target_done
                    ):
                        chrono_prefetch_one_chunk(
                            next_w13_base,
                            next_expert_ids_base,
                            eff_pred,
                            next_num_experts,
                            expert_stride_bytes,
                            per_exp_bytes,
                            cursor,
                            chunks_per_exp,
                            use_tma_bulk=True,
                            chunk_bytes=tma_chunk_bytes,
                        )
                        cursor = cursor + stride
            else:
                # 256-byte evict_last sector pairs strided across idle CTA threads.
                # Partition by residue mod grid_ctas so idle threads own
                # {idle_slot + (tid + k*threads) * grid_ctas}, strictly disjoint
                # from active pollers {chunk_k + n * grid_ctas} with full coverage.
                stride_lines = Int64(grid_ctas) * Int64(threads)
                cursor = idle_slot + Int64(tid) * Int64(grid_ctas)
                while (
                    cursor < total_chunks
                    and ld_relaxed_gpu_u32(xf_done_ptr) < target_done
                ):
                    chrono_prefetch_one_chunk(
                        next_w13_base,
                        next_expert_ids_base,
                        eff_pred,
                        next_num_experts,
                        expert_stride_bytes,
                        per_exp_bytes,
                        cursor,
                        chunks_per_exp,
                        use_tma_bulk=False,
                        chunk_bytes=CHRONO_EVICT_LAST_LINE_BYTES,
                    )
                    cursor = cursor + stride_lines


@cute.jit
def push_v2_poll_and_reduce_v4_chrono(
    vs0: Uint32,
    vs1: Uint32,
    vs2: Uint32,
    vs3: Uint32,
    rank: Int32,
    self_base: Int64,
    epoch_base_bytes: Int64,
    poff: Int64,
    tid: Int32,
    next_w13_base: Int64,
    next_expert_ids_base: Int64,
    eff_experts: Int64,
    next_num_experts: Int32,
    expert_stride_bytes: Int64,
    max_bytes_per_expert: Int64,
    prefetch_cursor: Int64,
    chunks_per_expert: Int64,
    *,
    world_size: cutlass.Constexpr,
    slot_bytes: cutlass.Constexpr,
    use_tma_bulk: cutlass.Constexpr,
    chunk_bytes: cutlass.Constexpr,
    prefetch_stride: Int64 = Int64(1),
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Int64]:
    """Single-issuer Push-v2 poll + canonical reduce with bounded L2 prefetch on misses.

    Zero prefetch instructions are emitted when peer data has already arrived.
    On a poll miss, ONLY ``tid == 0`` issues at most one bounds-checked L2
    prefetch chunk and advances ``cur`` by ``prefetch_stride`` (``Int64(grid_ctas)``),
    preventing 256x per-lane amplification and avoiding warp collectives inside
    divergent polling.
    """
    cur = prefetch_cursor
    if cutlass.const_expr(world_size == 1):
        return vs0, vs1, vs2, vs3, cur

    if cutlass.const_expr(world_size == 2):
        peer = rank ^ Int32(1)
        ptr0 = self_base + epoch_base_bytes + peer.to(Int64) * Int64(slot_bytes) + poff
        v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
        while v4_has_zero_bf16(v00, v01, v02, v03) != Uint32(0):
            if tid == Int32(0):
                did = chrono_prefetch_one_chunk(
                    next_w13_base,
                    next_expert_ids_base,
                    eff_experts,
                    next_num_experts,
                    expert_stride_bytes,
                    max_bytes_per_expert,
                    cur,
                    chunks_per_expert,
                    use_tma_bulk=use_tma_bulk,
                    chunk_bytes=chunk_bytes,
                )
                if did != Int32(0):
                    cur = cur + prefetch_stride
            v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
        st_global_cg_v4_u32(ptr0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = vs0, vs1, vs2, vs3
        if rank == Int32(0):
            a00, a01, a02, a03 = vs0, vs1, vs2, vs3
            a10, a11, a12, a13 = v00, v01, v02, v03
        r0, r1, r2, r3 = sum2_bf16x8_canonical(a00, a01, a02, a03, a10, a11, a12, a13)
        return r0, r1, r2, r3, cur

    if cutlass.const_expr(world_size == 3):
        r0 = Int32(1) if rank == Int32(0) else Int32(0)
        r1 = Int32(1) if rank == Int32(2) else Int32(2)
        ptr0 = self_base + epoch_base_bytes + r0.to(Int64) * Int64(slot_bytes) + poff
        ptr1 = self_base + epoch_base_bytes + r1.to(Int64) * Int64(slot_bytes) + poff
        v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
        v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
        z0 = v4_has_zero_bf16(v00, v01, v02, v03)
        z1 = v4_has_zero_bf16(v10, v11, v12, v13)
        while (z0 | z1) != Uint32(0):
            if tid == Int32(0):
                did = chrono_prefetch_one_chunk(
                    next_w13_base,
                    next_expert_ids_base,
                    eff_experts,
                    next_num_experts,
                    expert_stride_bytes,
                    max_bytes_per_expert,
                    cur,
                    chunks_per_expert,
                    use_tma_bulk=use_tma_bulk,
                    chunk_bytes=chunk_bytes,
                )
                if did != Int32(0):
                    cur = cur + prefetch_stride
            if z0 != Uint32(0):
                v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
                z0 = v4_has_zero_bf16(v00, v01, v02, v03)
            if z1 != Uint32(0):
                v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
                z1 = v4_has_zero_bf16(v10, v11, v12, v13)
        st_global_cg_v4_u32(ptr0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        st_global_cg_v4_u32(ptr1, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = v10, v11, v12, v13
        a20, a21, a22, a23 = vs0, vs1, vs2, vs3
        if rank == Int32(0):
            a00, a01, a02, a03 = vs0, vs1, vs2, vs3
            a10, a11, a12, a13 = v00, v01, v02, v03
            a20, a21, a22, a23 = v10, v11, v12, v13
        elif rank == Int32(1):
            a00, a01, a02, a03 = v00, v01, v02, v03
            a10, a11, a12, a13 = vs0, vs1, vs2, vs3
            a20, a21, a22, a23 = v10, v11, v12, v13
        s0, s1, s2, s3 = sum3_bf16x8_canonical(
            a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23
        )
        return s0, s1, s2, s3, cur

    # world_size == 4
    p0_r = Int32(1) if rank == Int32(0) else Int32(0)
    p1_r = Int32(2) if rank <= Int32(1) else Int32(1)
    p2_r = Int32(2) if rank == Int32(3) else Int32(3)
    ptr0 = self_base + epoch_base_bytes + p0_r.to(Int64) * Int64(slot_bytes) + poff
    ptr1 = self_base + epoch_base_bytes + p1_r.to(Int64) * Int64(slot_bytes) + poff
    ptr2 = self_base + epoch_base_bytes + p2_r.to(Int64) * Int64(slot_bytes) + poff
    v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
    v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
    v20, v21, v22, v23 = ld_relaxed_sys_v4_u32(ptr2)
    z0 = v4_has_zero_bf16(v00, v01, v02, v03)
    z1 = v4_has_zero_bf16(v10, v11, v12, v13)
    z2 = v4_has_zero_bf16(v20, v21, v22, v23)
    while (z0 | z1 | z2) != Uint32(0):
        if tid == Int32(0):
            did = chrono_prefetch_one_chunk(
                next_w13_base,
                next_expert_ids_base,
                eff_experts,
                next_num_experts,
                expert_stride_bytes,
                max_bytes_per_expert,
                cur,
                chunks_per_expert,
                use_tma_bulk=use_tma_bulk,
                chunk_bytes=chunk_bytes,
            )
            if did != Int32(0):
                cur = cur + prefetch_stride
        if z0 != Uint32(0):
            v00, v01, v02, v03 = ld_relaxed_sys_v4_u32(ptr0)
            z0 = v4_has_zero_bf16(v00, v01, v02, v03)
        if z1 != Uint32(0):
            v10, v11, v12, v13 = ld_relaxed_sys_v4_u32(ptr1)
            z1 = v4_has_zero_bf16(v10, v11, v12, v13)
        if z2 != Uint32(0):
            v20, v21, v22, v23 = ld_relaxed_sys_v4_u32(ptr2)
            z2 = v4_has_zero_bf16(v20, v21, v22, v23)
    st_global_cg_v4_u32(ptr0, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    st_global_cg_v4_u32(ptr1, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    st_global_cg_v4_u32(ptr2, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

    a00, a01, a02, a03 = v00, v01, v02, v03
    a10, a11, a12, a13 = v10, v11, v12, v13
    a20, a21, a22, a23 = v20, v21, v22, v23
    a30, a31, a32, a33 = vs0, vs1, vs2, vs3
    if rank == Int32(0):
        a00, a01, a02, a03 = vs0, vs1, vs2, vs3
        a10, a11, a12, a13 = v00, v01, v02, v03
        a20, a21, a22, a23 = v10, v11, v12, v13
        a30, a31, a32, a33 = v20, v21, v22, v23
    elif rank == Int32(1):
        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = vs0, vs1, vs2, vs3
        a20, a21, a22, a23 = v10, v11, v12, v13
        a30, a31, a32, a33 = v20, v21, v22, v23
    elif rank == Int32(2):
        a00, a01, a02, a03 = v00, v01, v02, v03
        a10, a11, a12, a13 = v10, v11, v12, v13
        a20, a21, a22, a23 = vs0, vs1, vs2, vs3
        a30, a31, a32, a33 = v20, v21, v22, v23
    r0, r1, r2, r3 = sum4_bf16x8_canonical(
        a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33
    )
    return r0, r1, r2, r3, cur


@cute.jit
def push_v2_poll_s1_v4_chrono(
    s1_ptr: Int64,
    tid: Int32,
    next_w13_base: Int64,
    next_expert_ids_base: Int64,
    eff_experts: Int64,
    next_num_experts: Int32,
    expert_stride_bytes: Int64,
    max_bytes_per_expert: Int64,
    prefetch_cursor: Int64,
    chunks_per_expert: Int64,
    *,
    use_tma_bulk: cutlass.Constexpr,
    chunk_bytes: cutlass.Constexpr,
    prefetch_stride: Int64 = Int64(1),
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Int64]:
    """Single-issuer 2-shot stage-1 broadcast poll with bounded L2 prefetch on misses."""
    cur = prefetch_cursor
    v0, v1, v2, v3 = ld_relaxed_sys_v4_u32(s1_ptr)
    while v4_has_zero_bf16(v0, v1, v2, v3) != Uint32(0):
        if tid == Int32(0):
            did = chrono_prefetch_one_chunk(
                next_w13_base,
                next_expert_ids_base,
                eff_experts,
                next_num_experts,
                expert_stride_bytes,
                max_bytes_per_expert,
                cur,
                chunks_per_expert,
                use_tma_bulk=use_tma_bulk,
                chunk_bytes=chunk_bytes,
            )
            if did != Int32(0):
                cur = cur + prefetch_stride
        v0, v1, v2, v3 = ld_relaxed_sys_v4_u32(s1_ptr)
    st_global_cg_v4_u32(s1_ptr, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
    r0, r1, r2, r3 = pack8_poszero(v0, v1, v2, v3)
    return r0, r1, r2, r3, cur


class ChronoExpertL2PrewarmKernel:
    """Standalone CUDA-graph-capturable SM120 L2 expert weight pre-warm kernel."""

    def __init__(
        self,
        *,
        mode: str = "tma_bulk",
        l2_budget_bytes: int = CHRONO_DEFAULT_L2_BUDGET_BYTES,
        tma_chunk_bytes: int = CHRONO_DEFAULT_TMA_CHUNK_BYTES,
        has_done_flag: bool = False,
        threads: int = CHRONO_PREWARM_THREADS,
    ) -> None:
        _validate_chrono_config(
            mode=mode,
            l2_budget_bytes=int(l2_budget_bytes),
            tma_chunk_bytes=int(tma_chunk_bytes),
            threads=int(threads),
        )
        self._mode = str(mode)
        self._use_tma_bulk = self._mode == "tma_bulk"
        self._l2_budget_bytes = int(l2_budget_bytes)
        self._tma_chunk_bytes = int(tma_chunk_bytes)
        self._has_done_flag = bool(has_done_flag)
        self._threads = int(threads)

    @cute.jit
    def __call__(
        self,
        w13_rp: cute.Pointer,
        expert_ids: cute.Pointer,
        done_flag: cute.Pointer,
        num_predicted: Int32,
        num_experts: Int32,
        expert_stride_bytes: Int64,
        target_done: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            w13_rp,
            expert_ids,
            done_flag,
            num_predicted,
            num_experts,
            expert_stride_bytes,
            target_done,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        w13_rp: cute.Pointer,
        expert_ids: cute.Pointer,
        done_flag: cute.Pointer,
        num_predicted: Int32,
        num_experts: Int32,
        expert_stride_bytes: Int64,
        target_done: Uint32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        bid = Int32(bidx)
        grid_ctas = Int32(gdim)

        w13_base = Int64(w13_rp.toint())
        ids_base = Int64(expert_ids.toint())
        flag_base = Int64(done_flag.toint())

        eff_pred, per_exp_bytes, chunks_per_exp, total_chunks = (
            chrono_compute_device_geometry(
                num_predicted,
                num_experts,
                expert_stride_bytes,
                use_tma_bulk=self._use_tma_bulk,
                l2_budget_bytes=self._l2_budget_bytes,
                tma_chunk_bytes=self._tma_chunk_bytes,
            )
        )
        if total_chunks > Int64(0) and grid_ctas > Int32(0):
            if cutlass.const_expr(self._use_tma_bulk):
                if tid == Int32(0):
                    cursor = Int64(bid)
                    stride = Int64(grid_ctas)
                    while cursor < total_chunks:
                        if cutlass.const_expr(self._has_done_flag):
                            if ld_relaxed_gpu_u32(flag_base) >= target_done:
                                cursor = total_chunks
                            else:
                                chrono_prefetch_one_chunk(
                                    w13_base,
                                    ids_base,
                                    eff_pred,
                                    num_experts,
                                    expert_stride_bytes,
                                    per_exp_bytes,
                                    cursor,
                                    chunks_per_exp,
                                    use_tma_bulk=True,
                                    chunk_bytes=self._tma_chunk_bytes,
                                )
                                cursor = cursor + stride
                        else:
                            chrono_prefetch_one_chunk(
                                w13_base,
                                ids_base,
                                eff_pred,
                                num_experts,
                                expert_stride_bytes,
                                per_exp_bytes,
                                cursor,
                                chunks_per_exp,
                                use_tma_bulk=True,
                                chunk_bytes=self._tma_chunk_bytes,
                            )
                            cursor = cursor + stride
            else:
                stride_lines = Int64(grid_ctas) * Int64(self._threads)
                cursor = Int64(bid) * Int64(self._threads) + Int64(tid)
                while cursor < total_chunks:
                    if cutlass.const_expr(self._has_done_flag):
                        if ld_relaxed_gpu_u32(flag_base) >= target_done:
                            cursor = total_chunks
                        else:
                            chrono_prefetch_one_chunk(
                                w13_base,
                                ids_base,
                                eff_pred,
                                num_experts,
                                expert_stride_bytes,
                                per_exp_bytes,
                                cursor,
                                chunks_per_exp,
                                use_tma_bulk=False,
                                chunk_bytes=CHRONO_EVICT_LAST_LINE_BYTES,
                            )
                            cursor = cursor + stride_lines
                    else:
                        chrono_prefetch_one_chunk(
                            w13_base,
                            ids_base,
                            eff_pred,
                            num_experts,
                            expert_stride_bytes,
                            per_exp_bytes,
                            cursor,
                            chunks_per_exp,
                            use_tma_bulk=False,
                            chunk_bytes=CHRONO_EVICT_LAST_LINE_BYTES,
                        )
                        cursor = cursor + stride_lines


@program_cache
def _compile_chrono_prewarm_cached(
    device_index: int,
    mode: str,
    l2_budget_bytes: int,
    tma_chunk_bytes: int,
    has_done_flag: bool,
    threads: int,
):
    kernel = ChronoExpertL2PrewarmKernel(
        mode=mode,
        l2_budget_bytes=l2_budget_bytes,
        tma_chunk_bytes=tma_chunk_bytes,
        has_done_flag=has_done_flag,
        threads=threads,
    )
    key = (
        str(mode),
        int(l2_budget_bytes),
        int(tma_chunk_bytes),
        bool(has_done_flag),
        int(threads),
    )
    with torch.cuda.device(device_index):
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=(device_index, *key)
        )
        compiled = b12x_compile(
            kernel,
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int32(0),
            Int32(0),
            Int64(0),
            Uint32(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.chrono_expert.l2_prewarm", 2, key
            ),
        )
        materialize_default_executor(compiled)
    attach_compiled_meta(
        compiled,
        "chrono_expert_l2_prewarm",
        {
            "device_index": int(device_index),
            "mode": str(mode),
            "l2_budget_bytes": int(l2_budget_bytes),
            "tma_chunk_bytes": int(tma_chunk_bytes),
            "has_done_flag": bool(has_done_flag),
            "threads": int(threads),
        },
    )
    return compiled


def compile_chrono_expert_l2_prewarm(
    *,
    device: torch.device | int | None = None,
    mode: str = "tma_bulk",
    l2_budget_bytes: int = CHRONO_DEFAULT_L2_BUDGET_BYTES,
    tma_chunk_bytes: int = CHRONO_DEFAULT_TMA_CHUNK_BYTES,
    has_done_flag: bool = False,
    threads: int = CHRONO_PREWARM_THREADS,
) -> Any:
    """Compile or return the cached SM120 L2 expert weight pre-warm program."""
    _validate_chrono_config(
        mode=str(mode),
        l2_budget_bytes=int(l2_budget_bytes),
        tma_chunk_bytes=int(tma_chunk_bytes),
        threads=int(threads),
    )
    device_index = resolve_cuda_device_index(device)
    cap = torch.cuda.get_device_capability(device_index)
    if cap < (12, 0):
        raise RuntimeError(
            f"CHRONO-EXPERT requires Blackwell SM120 (sm_120+), got sm_{cap[0]}{cap[1]}"
        )
    return _compile_chrono_prewarm_cached(
        device_index,
        str(mode),
        int(l2_budget_bytes),
        int(tma_chunk_bytes),
        bool(has_done_flag),
        int(threads),
    )


def launch_chrono_expert_l2_prewarm(
    w13_rp: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    num_experts: int | None = None,
    expert_stride_bytes: int | None = None,
    num_predicted: int | None = None,
    mode: str = "tma_bulk",
    l2_budget_bytes: int = CHRONO_DEFAULT_L2_BUDGET_BYTES,
    tma_chunk_bytes: int = CHRONO_DEFAULT_TMA_CHUNK_BYTES,
    done_flag: torch.Tensor | None = None,
    target_done: int = 1,
    threads: int = CHRONO_PREWARM_THREADS,
    grid_x: int | None = None,
    compiled: Any | None = None,
) -> ChronoPrewarmPlan:
    """Launch bounded SM120 L2 pre-warming for predicted next-layer experts.

    Validates tensor device, contiguity, alignment, safe scalar bounds,
    backing size, and any precompiled handle metadata so device-side TMA/L2
    prefetches can never access out-of-bounds memory or run the wrong variant.
    """
    _validate_chrono_config(
        mode=str(mode),
        l2_budget_bytes=int(l2_budget_bytes),
        tma_chunk_bytes=int(tma_chunk_bytes),
        threads=int(threads),
        grid_x=None if grid_x is None else int(grid_x),
    )
    if not w13_rp.is_cuda or not w13_rp.is_contiguous():
        raise ValueError("w13_rp must be a contiguous CUDA tensor")
    req_align = 16 if mode == "tma_bulk" else 128
    if int(w13_rp.data_ptr()) % req_align != 0:
        raise ValueError(f"w13_rp must be {req_align}-byte aligned for mode={mode!r}")
    if not expert_ids.is_cuda or not expert_ids.is_contiguous():
        raise ValueError("expert_ids must be a contiguous CUDA tensor")
    if expert_ids.device != w13_rp.device:
        raise ValueError(
            f"expert_ids must reside on {w13_rp.device}, got {expert_ids.device}"
        )
    if expert_ids.dtype != torch.int32:
        raise ValueError(f"expert_ids must be int32, got {expert_ids.dtype}")
    if int(expert_ids.data_ptr()) % 4 != 0:
        raise ValueError("expert_ids must be 4-byte aligned")

    if num_experts is None and w13_rp.ndim < 1:
        raise ValueError("w13_rp must have ndim >= 1 when num_experts is omitted")
    resolved_num_experts = (
        int(w13_rp.shape[0]) if num_experts is None else int(num_experts)
    )
    total_w13_bytes = int(w13_rp.numel()) * int(w13_rp.element_size())
    if resolved_num_experts <= 0 or resolved_num_experts > CHRONO_MAX_EXPERTS:
        raise ValueError(
            f"num_experts must be in [1, {CHRONO_MAX_EXPERTS}], got {resolved_num_experts}"
        )
    if expert_stride_bytes is None:
        if total_w13_bytes % resolved_num_experts != 0:
            raise ValueError(
                f"w13_rp nbytes ({total_w13_bytes}) must divide num_experts ({resolved_num_experts})"
            )
        resolved_stride = total_w13_bytes // resolved_num_experts
    else:
        resolved_stride = int(expert_stride_bytes)
    if resolved_stride <= 0 or resolved_stride % req_align != 0:
        raise ValueError(
            f"expert_stride_bytes must be a positive multiple of {req_align} for "
            f"mode={mode!r}, got {resolved_stride}"
        )
    if resolved_num_experts * resolved_stride > total_w13_bytes:
        raise ValueError(
            f"w13_rp backing bytes ({total_w13_bytes}) < num_experts * stride "
            f"({resolved_num_experts * resolved_stride})"
        )

    resolved_predicted = (
        int(expert_ids.numel()) if num_predicted is None else int(num_predicted)
    )
    if resolved_predicted < 0 or resolved_predicted > int(expert_ids.numel()):
        raise ValueError(
            f"num_predicted ({resolved_predicted}) must be in [0, {expert_ids.numel()}]"
        )

    has_done_flag = done_flag is not None
    if has_done_flag:
        assert done_flag is not None
        if not done_flag.is_cuda or done_flag.device != w13_rp.device:
            raise ValueError(f"done_flag must reside on {w13_rp.device}")
        if not done_flag.is_contiguous() or done_flag.dtype not in (
            torch.int32,
            torch.uint32,
        ):
            raise ValueError("done_flag must be contiguous int32 or uint32")
        if int(done_flag.numel()) < 1 or int(done_flag.data_ptr()) % 4 != 0:
            raise ValueError("done_flag must have >= 1 element and 4-byte alignment")
        if int(target_done) < 0 or int(target_done) > 0xFFFFFFFF:
            raise ValueError(f"target_done out of uint32 range: {target_done}")

    plan = compute_chrono_prewarm_plan(
        num_experts=resolved_num_experts,
        expert_stride_bytes=resolved_stride,
        max_predicted_experts=resolved_predicted,
        l2_budget_bytes=l2_budget_bytes,
        mode=mode,
        tma_chunk_bytes=tma_chunk_bytes,
    )

    device_index = resolve_cuda_device_index(w13_rp.device)
    expected_meta = {
        "device_index": int(device_index),
        "mode": str(mode),
        "l2_budget_bytes": int(l2_budget_bytes),
        "tma_chunk_bytes": int(tma_chunk_bytes),
        "has_done_flag": bool(has_done_flag),
        "threads": int(threads),
    }
    if compiled is not None:
        validate_compiled_meta(compiled, "chrono_expert_l2_prewarm", expected_meta)

    if plan.total_chunks == 0:
        return plan

    with torch.cuda.device(device_index):
        prog = (
            compile_chrono_expert_l2_prewarm(
                device=device_index,
                mode=mode,
                l2_budget_bytes=l2_budget_bytes,
                tma_chunk_bytes=tma_chunk_bytes,
                has_done_flag=has_done_flag,
                threads=threads,
            )
            if compiled is None
            else compiled
        )
        sm_count = get_active_sm_count(w13_rp.device)
        resolved_grid = (
            min(max(1, sm_count), plan.total_chunks, CHRONO_MAX_GRID_CTAS)
            if grid_x is None
            else int(grid_x)
        )
        flag_ptr = (
            int(done_flag.data_ptr())
            if has_done_flag and done_flag is not None
            else int(expert_ids.data_ptr())
        )
        run_compiled(
            prog,
            (
                make_ptr(
                    Uint8,
                    int(w13_rp.data_ptr()),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    int(expert_ids.data_ptr()),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(Uint8, flag_ptr, cute.AddressSpace.gmem, assumed_align=4),
                Int32(plan.effective_experts),
                Int32(resolved_num_experts),
                Int64(resolved_stride),
                Uint32(int(target_done) if has_done_flag else 0),
                Int32(resolved_grid),
                current_cuda_stream(),
            ),
        )
    return plan


def prepare_chrono_prewarm_launch_args(
    *,
    chrono_next_w13_rp: torch.Tensor | None,
    chrono_next_expert_ids: torch.Tensor | None,
    chrono_num_predicted: int | None,
    chrono_prefetch_mode: str,
    device: torch.device,
    device_name: str,
    fallback_w13_rp: torch.Tensor,
    fallback_expert_ids: torch.Tensor,
) -> tuple[bool, torch.Tensor, torch.Tensor, int, int, int]:
    """Validate and normalize host CHRONO-EXPERT launch arguments for persistent FFN/Layer kernels.

    Returns ``(chrono_enabled, w13_tensor, ids_tensor, num_predicted, next_num_experts, stride_bytes)``.
    """
    if (chrono_next_w13_rp is None) != (chrono_next_expert_ids is None):
        raise ValueError(
            "chrono_next_w13_rp and chrono_next_expert_ids must both be provided or both be None"
        )
    if chrono_next_w13_rp is None:
        return (False, fallback_w13_rp, fallback_expert_ids, 0, 0, 0)

    assert chrono_next_expert_ids is not None
    if chrono_prefetch_mode not in CHRONO_PREFETCH_MODES:
        raise ValueError(
            f"chrono_prefetch_mode must be in {CHRONO_PREFETCH_MODES}, got {chrono_prefetch_mode!r}"
        )
    if not chrono_next_w13_rp.is_contiguous() or chrono_next_w13_rp.device != device:
        raise ValueError(f"chrono_next_w13_rp must be contiguous on {device_name}")
    req_align = 16 if chrono_prefetch_mode == "tma_bulk" else 128
    if int(chrono_next_w13_rp.data_ptr()) % req_align != 0:
        raise ValueError(
            f"chrono_next_w13_rp must be {req_align}-byte aligned for {chrono_prefetch_mode!r}"
        )
    if (
        not chrono_next_expert_ids.is_contiguous()
        or chrono_next_expert_ids.device != device
        or chrono_next_expert_ids.dtype != torch.int32
        or int(chrono_next_expert_ids.data_ptr()) % 4 != 0
    ):
        raise ValueError(
            f"chrono_next_expert_ids must be contiguous 4-byte aligned int32 on {device_name}"
        )
    num_predicted = (
        int(chrono_next_expert_ids.numel())
        if chrono_num_predicted is None
        else int(chrono_num_predicted)
    )
    if (
        num_predicted < 0
        or num_predicted > int(chrono_next_expert_ids.numel())
        or num_predicted > CHRONO_MAX_EXPERTS
    ):
        raise ValueError(
            f"chrono_num_predicted out of bounds (must be in [0, min(numel, {CHRONO_MAX_EXPERTS})])"
        )
    if chrono_next_w13_rp.ndim < 1:
        raise ValueError("chrono_next_w13_rp must have ndim >= 1")
    next_num_experts = int(chrono_next_w13_rp.shape[0])
    if next_num_experts <= 0:
        raise ValueError(
            f"chrono_next_w13_rp stride/backing bytes invalid for {req_align}-byte aligned prewarm"
        )
    if next_num_experts > CHRONO_MAX_EXPERTS:
        raise ValueError(
            f"chrono_next_w13_rp num_experts ({next_num_experts}) exceeds CHRONO_MAX_EXPERTS ({CHRONO_MAX_EXPERTS})"
        )
    total_bytes = int(chrono_next_w13_rp.numel()) * int(
        chrono_next_w13_rp.element_size()
    )
    stride_bytes = total_bytes // next_num_experts
    if (
        stride_bytes <= 0
        or stride_bytes % req_align != 0
        or next_num_experts * stride_bytes != total_bytes
    ):
        raise ValueError(
            f"chrono_next_w13_rp stride/backing bytes invalid for {req_align}-byte aligned prewarm"
        )
    return (
        True,
        chrono_next_w13_rp,
        chrono_next_expert_ids,
        num_predicted,
        next_num_experts,
        stride_bytes,
    )


__all__ = [
    "CHRONO_DEFAULT_L2_BUDGET_BYTES",
    "CHRONO_DEFAULT_TMA_CHUNK_BYTES",
    "CHRONO_EVICT_LAST_LINE_BYTES",
    "CHRONO_MAX_EXPERTS",
    "CHRONO_MAX_GRID_CTAS",
    "CHRONO_MAX_L2_BUDGET_BYTES",
    "CHRONO_MAX_THREADS",
    "CHRONO_MAX_TMA_CHUNK_BYTES",
    "CHRONO_PREFETCH_MODES",
    "CHRONO_PREWARM_THREADS",
    "ChronoExpertL2PrewarmKernel",
    "ChronoPrewarmPlan",
    "chrono_compute_device_geometry",
    "chrono_prefetch_bubble_drain",
    "chrono_prefetch_one_chunk",
    "compile_chrono_expert_l2_prewarm",
    "compute_chrono_prewarm_plan",
    "cp_async_bulk_prefetch_l2",
    "launch_chrono_expert_l2_prewarm",
    "prefetch_global_l2_evict_last_256b",
    "prepare_chrono_prewarm_launch_args",
    "push_v2_poll_and_reduce_v4_chrono",
    "push_v2_poll_s1_v4_chrono",
    "w4a8_expert_w13_stride_bytes",
]
