"""Benchmark native TP4 MoE finalize with sparse routes and full-row controls.

Run on one node with four peer-accessible GPUs:
PET_NPROC_PER_NODE=4 torchrun benchmarks/comm/bench_trtllm_moe_finalize_tp4.py out.json
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from flashinfer.comm import (
    TRTLLMAllReduceFusionWorkspace,
    trtllm_moe_finalize_allreduce_fusion,
)

TP = 4
CAPACITY = 129
WORKLOADS = {
    label: (label,)
    for label in (
        "1-one",
        "16-one",
        "128-one",
        "16-two",
        "128-two",
        "16-hotspot",
        "16-empty",
        "16-random4",
        "128-random8",
        "16-dense",
        "128-dense",
        "16-shared",
        "129-one",
    )
}
WORKLOADS["mix"] = (
    "1-one",
    "16-two",
    "16-random4",
    "128-random8",
    "128-dense",
    "16-one",
)
WORKLOADS["transition"] = (
    "16-one",
    "129-one",
    "1-one",
    "16-shared",
    "16-two",
    "16-dense",
)


def _indices(label: str, rank: int) -> torch.Tensor:
    count, pattern = label.split("-")
    rows = int(count)
    k = 4 if pattern == "random4" else 8
    indices = torch.arange(rows * k, dtype=torch.int32).view(rows, k)
    if pattern == "dense":
        return indices
    if pattern == "empty":
        return indices.fill_(-1)
    if pattern.startswith("random"):
        # Every rank must draw the same owner for a given token and route.
        generator = torch.Generator().manual_seed(42)
        owners = torch.randint(TP, (rows, k), generator=generator)
    elif pattern == "hotspot":
        owners = torch.zeros((rows, 1), dtype=torch.int32)
    else:
        owners = torch.arange(rows)[:, None]
        if pattern == "two":
            owners = owners + torch.arange(k) % 2
        owners = owners % TP
    return indices.masked_fill_(owners != rank, -1)


def _inputs(label, workspace, dtype, hidden, pdl):
    indices = _indices(label, workspace.rank).cuda()
    rows, k = indices.shape
    generator = torch.Generator(device="cuda").manual_seed(42 + workspace.rank)

    def rand(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=dtype)

    residual = rand(rows, hidden)
    return dict(
        allreduce_in=rand(rows * k, hidden),
        residual_in=residual,
        norm_weight=torch.ones(hidden, device="cuda", dtype=dtype),
        expanded_idx_to_permuted_idx=indices,
        norm_out=torch.empty_like(residual),
        residual_out=torch.empty_like(residual),
        quant_out=None,
        scale_out=None,
        workspace_ptrs=workspace.workspace_tensor,
        launch_with_pdl=pdl,
        world_rank=workspace.rank,
        world_size=TP,
        eps=1e-5,
        shared_expert_output=rand(rows, hidden) if label.endswith("-shared") else None,
        expert_scale_factor=torch.full((rows, k), 1 / k, device="cuda", dtype=dtype),
        routed_scaling_factor=None,
    )


def _measure(calls, flush, events):
    def eager():
        for inputs in calls:
            trtllm_moe_finalize_allreduce_fusion(**inputs)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            eager()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        eager()

    times = {}
    digest = hashlib.sha256()
    for mode, run, repeats in (
        ("cold", graph.replay, 10),
        ("warm", graph.replay, 10),
        ("eager", eager, 1),
    ):
        for _ in range(5):
            run()
        torch.cuda.synchronize()
        dist.barrier()
        for start, end in events:
            if mode == "cold":
                flush.zero_()
            start.record()
            for _ in range(repeats):
                run()
            end.record()
        torch.cuda.synchronize()
        times[mode] = 1000 * median(s.elapsed_time(e) for s, e in events) / repeats
        for inputs in calls:
            for key in ("residual_out", "norm_out"):
                digest.update(inputs[key].view(torch.uint8).cpu().numpy())
    return times, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("-d", dest="dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "-H", dest="hidden", type=int, choices=(7168, 6144), default=7168
    )
    parser.add_argument("-p", dest="pdl", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "-w", dest="workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS)
    )
    args = parser.parse_args()
    if os.getenv("WORLD_SIZE") != "4" or os.getenv("LOCAL_WORLD_SIZE") != "4":
        parser.error("launch with four torchrun workers on one node")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    workspace = TRTLLMAllReduceFusionWorkspace(TP, rank, CAPACITY, args.hidden, dtype)
    try:
        flush = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(40)
        ]
        results = {}
        for name in args.workloads:
            calls = [
                _inputs(label, workspace, dtype, args.hidden, bool(args.pdl))
                for label in WORKLOADS[name]
            ]
            results[name] = _measure(calls, flush, events)
        ranks = [None] * TP
        dist.all_gather_object(ranks, results)
        if rank == 0:
            report = {}
            for name, (times, _) in results.items():
                report[name] = {
                    "p50_us": {m: max(r[name][0][m] for r in ranks) for m in times},
                    "sha256": [r[name][1] for r in ranks],
                }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        workspace.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
