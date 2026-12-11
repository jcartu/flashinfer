#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 L2 pre-warming benchmark for CHRONO-EXPERT.

Measures two distinct, honestly labeled quantities on Blackwell SM120:
  1. **Standalone L2 pre-warm & cold-vs-warm read latency** across realized
     lookahead hit counts (``0/top_k`` all-wrong prefetch from the strict
     complement of active experts, partial hits, and ``top_k/top_k`` exact
     hits) compared against a cold-L2 no-prefetch baseline. Uses preallocated
     output buffers (zero tensor allocations inside timed regions) and flushes
     SM120's 128 MiB L2 with a 256 MiB eviction buffer between iterations.
  2. **Integrated FFN A/B (`--integrated-ffn`)**:
     - Under ``torchrun --standalone --nproc_per_node=4`` (``WORLD_SIZE in {2,3,4}``):
       benchmarks real multi-GPU Push-v2 ``W4A8PersistentFFNMegakernel``
       (exercising BOTH active poll-miss prefetch and idle-CTA bubble drain)
       plus immediate next-layer FC1 slab read with CHRONO off vs ``tma_bulk``
       vs ``evict_last``, verifying bit-exact FFN parity.
     - Single-GPU (``WORLD_SIZE=1``): explicitly labeled as single-rank
       compile/zero-overhead sanity (no Push-v2 AllReduce bubble).

Examples:
    # Standalone SM120 L2 pre-warm sweep (single GPU):
    python3 benchmarks/experimental/b12x/bench_chrono_expert_l2_prewarm.py \
        --intermediate 576 --num-experts 64 --top-k 6 --iters 50

    # Integrated 4-GPU TP4 Push-v2 AllReduce-bubble A/B:
    torchrun --standalone --nproc_per_node=4 \
        benchmarks/experimental/b12x/bench_chrono_expert_l2_prewarm.py \
        --integrated-ffn --intermediate 576 --num-experts 384 --top-k 6 --iters 50
"""

from __future__ import annotations

import argparse
import os
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist

from b12x.comm.pcie._cuda_ipc import CudaRTLibrary
from b12x.moe import persistent
from b12x.moe._shared.kernels.persistent_layer._chrono_prefetch import (
    CHRONO_PREFETCH_MODES,
    compile_chrono_expert_l2_prewarm,
    compute_chrono_prewarm_plan,
    launch_chrono_expert_l2_prewarm,
    w4a8_expert_w13_stride_bytes,
)


def _flush_l2(evict_buf: torch.Tensor) -> None:
    evict_buf.add_(1)


def build_lookahead_predictions(
    *,
    num_experts: int,
    actual_ids: list[int],
    requested_hits: int,
) -> tuple[list[int], int]:
    """Construct prediction IDs with exact non-overlapping misses from the complement."""
    actual_set = set(actual_ids)
    miss_pool = [e for e in range(num_experts) if e not in actual_set]
    top_k = len(actual_ids)
    min_possible_hits = max(0, top_k - len(miss_pool))
    hits = max(min_possible_hits, min(top_k, int(requested_hits)))
    misses = top_k - hits
    pred = list(actual_ids[:hits]) + list(miss_pool[:misses])
    realized = len(set(pred) & actual_set)
    return pred, realized


def _time_read_selected_experts_us(
    w13_i32: torch.Tensor,
    actual_ids: list[int],
    sink: torch.Tensor,
    tmp_scalar: torch.Tensor,
    *,
    evict_buf: torch.Tensor,
    prewarm_fn=None,
    iters: int,
    warmup: int,
) -> tuple[float, float]:
    """Return ``(median_prewarm_us, median_read_us)`` with zero allocations inside timing."""
    expert_views = [w13_i32[eid] for eid in actual_ids]

    def _run_read() -> None:
        sink.zero_()
        for view in expert_views:
            torch.sum(view, dim=0, dtype=torch.int64, out=tmp_scalar)
            sink.add_(tmp_scalar)

    for _ in range(warmup):
        _flush_l2(evict_buf)
        if prewarm_fn is not None:
            prewarm_fn()
        _run_read()
    torch.cuda.synchronize()

    prewarm_times: list[float] = []
    read_times: list[float] = []
    for _ in range(iters):
        _flush_l2(evict_buf)
        torch.cuda.synchronize()

        e_p0 = torch.cuda.Event(enable_timing=True)
        e_p1 = torch.cuda.Event(enable_timing=True)
        e_r0 = torch.cuda.Event(enable_timing=True)
        e_r1 = torch.cuda.Event(enable_timing=True)

        if prewarm_fn is not None:
            e_p0.record()
            prewarm_fn()
            e_p1.record()

        e_r0.record()
        _run_read()
        e_r1.record()
        torch.cuda.synchronize()

        prewarm_times.append(e_p0.elapsed_time(e_p1) * 1000.0 if prewarm_fn else 0.0)
        read_times.append(e_r0.elapsed_time(e_r1) * 1000.0)

    return statistics.median(prewarm_times), statistics.median(read_times)


def _run_standalone(args: argparse.Namespace, device: torch.device) -> None:
    stride_bytes = w4a8_expert_w13_stride_bytes(args.intermediate, args.hidden)
    assert stride_bytes % 4 == 0
    w13_rp = torch.randint(
        0, 255, (args.num_experts, stride_bytes), dtype=torch.uint8, device=device
    )
    # Reinterpret uint8 [E, stride_bytes] directly as int32 [E, stride_bytes // 4].
    w13_i32 = w13_rp.view(torch.int32)
    sink = torch.zeros((), dtype=torch.int64, device=device)
    tmp_scalar = torch.empty((), dtype=torch.int64, device=device)
    evict_buf = torch.zeros((256 << 20,), dtype=torch.uint8, device=device)

    actual_list = list(range(args.top_k))
    raw_targets = sorted(
        {
            0,
            max(0, min(args.top_k, round(args.top_k * 0.5))),
            max(0, min(args.top_k, round(args.top_k * 0.75))),
            max(0, min(args.top_k, round(args.top_k * 0.9))),
            args.top_k,
        }
    )

    _, cold_read_us = _time_read_selected_experts_us(
        w13_i32,
        actual_list,
        sink,
        tmp_scalar,
        evict_buf=evict_buf,
        prewarm_fn=None,
        iters=args.iters,
        warmup=args.warmup,
    )
    bytes_read_mb = (args.top_k * stride_bytes) / (1024.0 * 1024.0)
    cold_bw_gbs = (args.top_k * stride_bytes) / (cold_read_us * 1e3)

    print(
        f"CHRONO-EXPERT Standalone SM120 L2 Pre-Warm Benchmark | "
        f"inter={args.intermediate} hidden={args.hidden} top_k={args.top_k} "
        f"slab={bytes_read_mb:.2f} MiB ({stride_bytes / (1024 * 1024):.2f} MiB/expert) | "
        f"cold_no_prewarm={cold_read_us:.2f} us ({cold_bw_gbs:.1f} GB/s)"
    )
    print(
        f"{'mode':<12} {'hits':>8} {'realized':>9} {'prewarm_us':>11} "
        f"{'warm_read_us':>13} {'read_delta_us':>14} {'read_speedup':>13} {'serial_net_us':>14}"
    )

    for mode in args.modes:
        compiled = compile_chrono_expert_l2_prewarm(
            device=device, mode=mode, has_done_flag=False
        )
        seen_realized: set[int] = set()
        for req_hits in raw_targets:
            pred_list, _ = build_lookahead_predictions(
                num_experts=args.num_experts,
                actual_ids=actual_list,
                requested_hits=req_hits,
            )
            plan = compute_chrono_prewarm_plan(
                num_experts=args.num_experts,
                expert_stride_bytes=stride_bytes,
                max_predicted_experts=len(pred_list),
                mode=mode,
            )
            eff_realized = len(
                set(pred_list[: plan.effective_experts]) & set(actual_list)
            )
            if eff_realized in seen_realized:
                continue
            seen_realized.add(eff_realized)
            pred_ids = torch.tensor(pred_list, dtype=torch.int32, device=device)

            def _prewarm(p=pred_ids, m=mode, c=compiled) -> None:
                launch_chrono_expert_l2_prewarm(w13_rp, p, mode=m, compiled=c)

            prewarm_us, warm_read_us = _time_read_selected_experts_us(
                w13_i32,
                actual_list,
                sink,
                tmp_scalar,
                evict_buf=evict_buf,
                prewarm_fn=_prewarm,
                iters=args.iters,
                warmup=args.warmup,
            )
            read_delta_us = cold_read_us - warm_read_us
            read_speedup = cold_read_us / max(warm_read_us, 1e-6)
            serial_net_us = cold_read_us - (prewarm_us + warm_read_us)
            realized_pct = 100.0 * eff_realized / max(args.top_k, 1)
            print(
                f"{mode:<12} {f'{eff_realized}/{args.top_k}':>8} {realized_pct:>8.1f}% "
                f"{prewarm_us:>11.2f} {warm_read_us:>13.2f} "
                f"{read_delta_us:>+14.2f} {read_speedup:>12.2f}x {serial_net_us:>+14.2f}"
            )


def _run_integrated_ffn(
    args: argparse.Namespace,
    device: torch.device,
    *,
    rank: int,
    world_size: int,
) -> None:
    hidden = persistent.PERSISTENT_FFN_HIDDEN
    inter = args.intermediate
    max_rows = 8
    m_tokens = 4
    if (args.num_experts, args.top_k) not in ((384, 6), (128, 3)):
        raise ValueError(
            "--integrated-ffn requires (num_experts, top_k) in {(384, 6), (128, 3)}, "
            f"got ({args.num_experts}, {args.top_k})"
        )
    num_experts = args.num_experts
    stride_bytes = w4a8_expert_w13_stride_bytes(inter, hidden)

    g = torch.Generator(device="cpu").manual_seed(7 + rank)
    y_norm = (
        (torch.randn((m_tokens, hidden), generator=g) * 0.25)
        .to(torch.bfloat16)
        .to(device)
    )
    w_router = (
        (torch.randn((num_experts, hidden), generator=g) * 0.1)
        .to(torch.bfloat16)
        .to(device)
    )
    correction_bias = torch.zeros((num_experts,), dtype=torch.float32, device=device)
    w13_rp = torch.randint(
        0, 255, (num_experts, stride_bytes), dtype=torch.uint8, device=device
    )
    w13_sfb = torch.full(
        (num_experts, 2 * inter * (hidden // 32)), 127, dtype=torch.uint8, device=device
    )
    w2_rp = torch.randint(
        0, 255, (num_experts, hidden * (inter // 2)), dtype=torch.uint8, device=device
    )
    w2_sfb = torch.full(
        (num_experts, hidden * (inter // 32)), 127, dtype=torch.uint8, device=device
    )
    sh_gu_vals = torch.zeros(
        (2 * inter, hidden), dtype=torch.float8_e4m3fn, device=device
    )
    sh_gu_scale_mma = torch.full(
        ((2 * inter // 128 + 1) * (hidden // 128) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    sh_dn_vals = torch.zeros((hidden, inter), dtype=torch.float8_e4m3fn, device=device)
    sh_dn_scale_mma = torch.full(
        ((hidden // 128) * ((inter + 127) // 128) * 512,),
        127,
        dtype=torch.uint8,
        device=device,
    )
    ws = torch.zeros(
        (persistent.persistent_ffn_workspace_nbytes(inter, max_rows),),
        dtype=torch.uint8,
        device=device,
    )
    out_ref = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=device)
    out = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=device)
    next_w13_rp = torch.randint(
        0, 255, (num_experts, stride_bytes), dtype=torch.uint8, device=device
    )
    next_w13_i32 = next_w13_rp.view(torch.int32)
    next_ids_list = list(range(args.top_k))
    next_ids = torch.tensor(next_ids_list, dtype=torch.int32, device=device)
    next_views = [next_w13_i32[e] for e in next_ids_list]
    sink = torch.zeros((), dtype=torch.int64, device=device)
    tmp_scalar = torch.empty((), dtype=torch.int64, device=device)
    evict_buf = torch.zeros((256 << 20,), dtype=torch.uint8, device=device)

    peer_ptrs = None
    ipc = None
    local_inbox_ptr = 0
    imported_ptrs: list[int] = []
    if world_size > 1:
        ipc = CudaRTLibrary()
        ipc.cudaSetDevice(device.index)
        inbox_bytes = persistent.persistent_layer_inbox_nbytes(
            max_rows, world_size=world_size
        )
        local_inbox_ptr = ipc.cudaMalloc(inbox_bytes)
        ipc.cudaMemset(local_inbox_ptr, 0, inbox_bytes)
        local_handle = ipc.cudaIpcGetMemHandleBytes(local_inbox_ptr)
        handles: list[bytes | None] = [None] * world_size
        dist.all_gather_object(handles, local_handle)
        ptrs: list[int] = []
        for r in range(world_size):
            if r == rank:
                ptrs.append(int(local_inbox_ptr))
            else:
                h = handles[r]
                assert h is not None
                rp = ipc.cudaIpcOpenMemHandleBytes(h)
                imported_ptrs.append(rp)
                ptrs.append(int(rp))
        peer_ptrs = persistent.pack_peer_ptrs_tensor(
            ptrs, device, world_size=world_size
        )
        dist.barrier()

    try:
        if rank == 0:
            if world_size == 1:
                print(
                    "\nCHRONO-EXPERT Integrated W4A8PersistentFFNMegakernel "
                    "(world_size=1 compile/zero-overhead sanity, no Push-v2 AllReduce bubble):"
                )
            else:
                print(
                    f"\nCHRONO-EXPERT Integrated TP{world_size} Push-v2 AllReduce-Bubble A/B "
                    f"(FFN + immediate next-layer FC1 slab read, m={m_tokens}, inter={inter}):"
                )
            print(
                f"  {'variant':<18} {'ffn_us':>10} {'next_fc1_us':>12} {'combined_us':>12} {'bit_exact':>10}"
            )

        for label, chrono_on, mode in [
            ("baseline_off", False, "tma_bulk"),
            *[(f"chrono_{m}", True, m) for m in args.modes],
        ]:
            compiled = persistent.compile_w4a8_persistent_ffn(
                device,
                num_experts=num_experts,
                top_k=args.top_k,
                hidden=hidden,
                intermediate=inter,
                max_rows=max_rows,
                ctas_per_sm=2,
                world_size=world_size,
                chrono_prewarm=chrono_on,
                chrono_prefetch_mode=mode,
            )
            if world_size > 1:
                dist.barrier()
            for _ in range(args.warmup):
                _flush_l2(evict_buf)
                persistent.launch_w4a8_persistent_ffn(
                    y_norm=y_norm,
                    w_router=w_router,
                    correction_bias=correction_bias,
                    w13_rp=w13_rp,
                    w13_sfb=w13_sfb,
                    w2_rp=w2_rp,
                    w2_sfb=w2_sfb,
                    sh_gu_vals=sh_gu_vals,
                    sh_gu_scale_mma=sh_gu_scale_mma,
                    sh_dn_vals=sh_dn_vals,
                    sh_dn_scale_mma=sh_dn_scale_mma,
                    workspace=ws,
                    out=out,
                    top_k=args.top_k,
                    routed_scaling_factor=1.0,
                    intermediate=inter,
                    max_rows=max_rows,
                    ctas_per_sm=2,
                    allreduce_peer_ptrs=peer_ptrs,
                    allreduce_rank=rank,
                    allreduce_world_size=world_size,
                    chrono_next_w13_rp=next_w13_rp if chrono_on else None,
                    chrono_next_expert_ids=next_ids if chrono_on else None,
                    chrono_prefetch_mode=mode,
                    compiled=compiled,
                )
                for view in next_views:
                    torch.sum(view, dim=0, dtype=torch.int64, out=tmp_scalar)
                    sink.add_(tmp_scalar)
            torch.cuda.synchronize()
            if not chrono_on:
                out_ref.copy_(out)
            exact = bool(torch.equal(out, out_ref))

            ffn_times: list[float] = []
            fc1_times: list[float] = []
            for _ in range(args.iters):
                _flush_l2(evict_buf)
                torch.cuda.synchronize()
                if world_size > 1:
                    dist.barrier()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e0.record()
                persistent.launch_w4a8_persistent_ffn(
                    y_norm=y_norm,
                    w_router=w_router,
                    correction_bias=correction_bias,
                    w13_rp=w13_rp,
                    w13_sfb=w13_sfb,
                    w2_rp=w2_rp,
                    w2_sfb=w2_sfb,
                    sh_gu_vals=sh_gu_vals,
                    sh_gu_scale_mma=sh_gu_scale_mma,
                    sh_dn_vals=sh_dn_vals,
                    sh_dn_scale_mma=sh_dn_scale_mma,
                    workspace=ws,
                    out=out,
                    top_k=args.top_k,
                    routed_scaling_factor=1.0,
                    intermediate=inter,
                    max_rows=max_rows,
                    ctas_per_sm=2,
                    allreduce_peer_ptrs=peer_ptrs,
                    allreduce_rank=rank,
                    allreduce_world_size=world_size,
                    chrono_next_w13_rp=next_w13_rp if chrono_on else None,
                    chrono_next_expert_ids=next_ids if chrono_on else None,
                    chrono_prefetch_mode=mode,
                    compiled=compiled,
                )
                e1.record()
                sink.zero_()
                for view in next_views:
                    torch.sum(view, dim=0, dtype=torch.int64, out=tmp_scalar)
                    sink.add_(tmp_scalar)
                e2.record()
                torch.cuda.synchronize()
                ffn_times.append(e0.elapsed_time(e1) * 1000.0)
                fc1_times.append(e1.elapsed_time(e2) * 1000.0)
            if rank == 0:
                ffn_m = statistics.median(ffn_times)
                fc1_m = statistics.median(fc1_times)
                print(
                    f"  {label:<18} {ffn_m:>10.2f} {fc1_m:>12.2f} {ffn_m + fc1_m:>12.2f} {str(exact):>10}"
                )
    finally:
        if world_size > 1 and ipc is not None:
            torch.cuda.synchronize()
            dist.barrier()
            for rp in imported_ptrs:
                ipc.cudaIpcCloseMemHandle(rp)
            dist.barrier()
            if local_inbox_ptr:
                ipc.cudaFree(local_inbox_ptr)
            dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CHRONO-EXPERT SM120 L2 pre-warm benchmark"
    )
    parser.add_argument("--intermediate", type=int, default=576)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--num-experts", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(CHRONO_PREFETCH_MODES),
        choices=CHRONO_PREFETCH_MODES,
    )
    parser.add_argument(
        "--integrated-ffn",
        action="store_true",
        help="Time W4A8PersistentFFNMegakernel CHRONO off vs on (run under torchrun for TP2/3/4 Push-v2)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required to run bench_chrono_expert_l2_prewarm.py")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo", timeout=timedelta(seconds=120))

    try:
        if rank == 0 and not args.integrated_ffn:
            _run_standalone(args, device)
        if args.integrated_ffn:
            _run_integrated_ffn(args, device, rank=rank, world_size=world_size)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
