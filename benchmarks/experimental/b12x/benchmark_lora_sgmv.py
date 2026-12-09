#!/usr/bin/env python3
"""Benchmark SM120 CuTe-DSL multi-LoRA SGMV/BGMV vs PyTorch eager and Triton.

Measures CUDA-graph replay latency (median us) across decode (T=1, 4, 16, 64)
and prefill (T=256, 1024, 4096) for ranks 16, 32, 64 on heterogeneous 4-adapter
batches with K=4096, N=4096.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import torch
import triton
import triton.language as tl

from b12x.gemm import lora_sgmv
from b12x.preparation import PreparationSession, PreparedCall


@triton.jit
def _triton_lora_shrink_kernel(
    x_ptr,
    a_ptr,
    h_ptr,
    slot_ids_ptr,
    scales_ptr,
    K: tl.constexpr,
    R: tl.constexpr,
    NUM_SLOTS,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    r = tl.program_id(1)
    slot = tl.load(slot_ids_ptr + t)
    scale = tl.load(scales_ptr + t)
    if slot < 0 or slot >= NUM_SLOTS or scale == 0.0:
        return
    acc = tl.zeros((), dtype=tl.float32)
    x_row = x_ptr + t.to(tl.int64) * K
    a_row = a_ptr + slot.to(tl.int64) * SLOT_STRIDE + r * K
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        av = tl.load(a_row + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(xv * av, axis=0)
    tl.store(h_ptr + t.to(tl.int64) * R + r, acc)


@triton.jit
def _triton_lora_expand_nr_kernel(
    h_ptr,
    b_ptr,
    y_ptr,
    slot_ids_ptr,
    scales_ptr,
    N: tl.constexpr,
    R: tl.constexpr,
    NUM_SLOTS,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0)
    nb = tl.program_id(1)
    slot = tl.load(slot_ids_ptr + t)
    scale = tl.load(scales_ptr + t)
    if slot < 0 or slot >= NUM_SLOTS or scale == 0.0:
        return
    n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    r_offs = tl.arange(0, R)
    hv = tl.load(h_ptr + t.to(tl.int64) * R + r_offs)
    b_tile = tl.load(
        b_ptr
        + slot.to(tl.int64) * SLOT_STRIDE
        + n_offs[:, None].to(tl.int64) * R
        + r_offs[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(b_tile * hv[None, :], axis=1)
    y_offs = t.to(tl.int64) * N + n_offs.to(tl.int64)
    yv = tl.load(y_ptr + y_offs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + y_offs, (yv + scale * delta).to(tl.bfloat16), mask=n_mask)


def _triton_run(x, a_w, b_w, y, slot_ids, scales, inter):
    t, k = x.shape
    num_slots, r, _ = a_w.shape
    n = y.shape[1]
    _triton_lora_shrink_kernel[(t, r)](
        x,
        a_w,
        inter,
        slot_ids,
        scales,
        K=k,
        R=r,
        NUM_SLOTS=num_slots,
        SLOT_STRIDE=a_w.stride(0),
        BLOCK_K=256,
    )
    _triton_lora_expand_nr_kernel[(t, triton.cdiv(n, 64))](
        inter,
        b_w,
        y,
        slot_ids,
        scales,
        N=n,
        R=r,
        NUM_SLOTS=num_slots,
        SLOT_STRIDE=b_w.stride(0),
        BLOCK_N=64,
    )


def _torch_eager_run(x, a_w, b_w, y, slot_ids, scales, slot_groups):
    for s, idx in slot_groups:
        xs = x.index_select(0, idx)
        h = torch.matmul(xs, a_w[s].t())
        delta = torch.matmul(h, b_w[s].t())
        sc = scales.index_select(0, idx).unsqueeze(-1).to(delta.dtype)
        y.index_add_(0, idx, delta * sc)


def _bench_graph(fn, *, warmup=15, iters=60, batch_replays=1):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(batch_replays):
            fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        samples.append((s.elapsed_time(e) * 1000.0) / batch_replays)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--num-slots", type=int, default=4)
    parser.add_argument(
        "--shared-weight-storage",
        action="store_true",
        help="Interleave A and B matrices in each slot",
    )
    parser.add_argument(
        "--pattern", choices=("grouped", "interleaved"), default="grouped"
    )
    args = parser.parse_args()

    device = torch.device("cuda")
    print(
        f"Device: {torch.cuda.get_device_name(device)} | K={args.k} N={args.n} S={args.num_slots} "
        f"pattern={args.pattern} shared_weight_storage={args.shared_weight_storage}"
    )
    print(
        f"{'T':>5} {'R':>3} | {'PyTorch(us)':>11} {'Triton(us)':>11} {'CuTe PDL=0':>11} {'CuTe PDL=1':>11} | {'vs Torch':>9} {'vs Triton':>10}"
    )
    print("-" * 82)

    for rank in (16, 32, 64):
        if args.shared_weight_storage:
            rows = torch.empty(
                (args.num_slots, rank * (args.k + args.n)),
                dtype=torch.bfloat16,
                device=device,
            )
            a_w = rows[:, : rank * args.k].view(args.num_slots, rank, args.k)
            b_w = rows[:, rank * args.k :].view(args.num_slots, args.n, rank)
            rows.normal_(std=0.05)
        else:
            a_w = (
                torch.randn((args.num_slots, rank, args.k), device=device) * 0.05
            ).to(torch.bfloat16)
            b_w = (
                torch.randn((args.num_slots, args.n, rank), device=device) * 0.05
            ).to(torch.bfloat16)
        for t in (1, 4, 16, 64, 256, 1024, 4096):
            x = (torch.randn((t, args.k), device=device) * 0.25).to(torch.bfloat16)
            y = torch.zeros((t, args.n), dtype=torch.bfloat16, device=device)
            inter = torch.empty((t, rank), dtype=torch.float32, device=device)
            if args.pattern == "grouped":
                # Contiguous adapter segments (realistic serving / prefill batching)
                slot_ids = (
                    torch.arange(t, device=device, dtype=torch.int32) * args.num_slots
                ) // max(t, 1)
                slot_ids = slot_ids.clamp_(0, args.num_slots - 1)
            else:
                slot_ids = (
                    torch.arange(t, device=device, dtype=torch.int32) % args.num_slots
                )
            scales = torch.full((t,), 0.5, dtype=torch.float32, device=device)
            slot_groups = [
                (s, torch.nonzero(slot_ids == s, as_tuple=False).squeeze(-1))
                for s in range(args.num_slots)
                if (slot_ids == s).any()
            ]
            replays = 16 if t <= 64 else 4

            torch_us = _bench_graph(
                lambda: _torch_eager_run(x, a_w, b_w, y, slot_ids, scales, slot_groups),
                batch_replays=replays,
            )
            triton_us = _bench_graph(
                lambda: _triton_run(x, a_w, b_w, y, slot_ids, scales, inter),
                batch_replays=replays,
            )

            pdl_times = {}
            prev_pdl_env = os.environ.get("B12X_LORA_SGMV_PDL")
            try:
                for pdl_val in ("0", "1"):
                    os.environ["B12X_LORA_SGMV_PDL"] = pdl_val
                    lora_sgmv.clear_caches()
                    q = lora_sgmv.query_from_call(
                        x, a_w, b_w, y, max_tokens=t, b_layout="nr"
                    )
                    pl = lora_sgmv.plan(q, device=device)
                    with PreparationSession(
                        device=device, autotune=False, compile_workers=1
                    ) as sess:
                        sess.prepare(
                            (
                                pl.request(
                                    name=f"bench_{t}_{rank}_{pdl_val}",
                                    prepare_call=lambda st: PreparedCall(
                                        run=lambda: st.run(
                                            x,
                                            a_w,
                                            b_w,
                                            y,
                                            slot_ids,
                                            scales,
                                            intermediate=inter,
                                        ),
                                        output=y,
                                    ),
                                ),
                            )
                        )
                        pdl_times[pdl_val] = _bench_graph(
                            lambda: lora_sgmv.run(
                                x,
                                a_w,
                                b_w,
                                y,
                                slot_ids,
                                scales,
                                intermediate=inter,
                                plan=pl,
                            ),
                            batch_replays=replays,
                        )
            finally:
                if prev_pdl_env is None:
                    os.environ.pop("B12X_LORA_SGMV_PDL", None)
                else:
                    os.environ["B12X_LORA_SGMV_PDL"] = prev_pdl_env

            best_us = pdl_times["1"]
            print(
                f"{t:>5} {rank:>3} | {torch_us:>11.2f} {triton_us:>11.2f} "
                f"{pdl_times['0']:>11.2f} {best_us:>11.2f} | "
                f"{torch_us / best_us:>8.2f}x {triton_us / best_us:>9.2f}x"
            )


if __name__ == "__main__":
    main()
