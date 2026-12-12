# SPDX-License-Identifier: Apache-2.0
"""Time one experimental SM12x attention launch per CUDA graph replay.

    python benchmarks/experimental/b12x/bench_sage3_full_nvfp4.py --cache-mode cold --masked

Use --dry-run to print the workload without loading kernels or accessing CUDA.
"""

import argparse
import json
import statistics

import torch


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--queries", type=int, default=1024)
    parser.add_argument("--keys", type=int, default=1024)
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=128)
    parser.add_argument("--masked", action="store_true")
    parser.add_argument(
        "--use-pdl", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (
        min(args.batch, args.heads, args.queries, args.keys, args.samples, args.warmup)
        <= 0
    ):
        parser.error("shapes and iteration counts must be positive")
    return args


@torch.no_grad()
def _measure(args, flush_bytes):
    from b12x.attention.sage3_full_nvfp4 import run
    from b12x.attention.sage3_full_nvfp4._reference import reference

    torch.manual_seed(17)
    q = torch.randn(
        args.batch,
        args.heads,
        args.queries,
        args.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        args.batch, args.heads, args.keys, args.head_dim, device="cuda", dtype=q.dtype
    )
    v = torch.randn_like(k)
    mask = (
        torch.rand(args.batch, args.keys, device="cuda") > 0.1 if args.masked else None
    )
    out = torch.empty_like(q)

    def launch():
        run(q, k, v, key_valid=mask, out=out, use_pdl=args.use_pdl)

    launch()
    # Check a bounded query sample outside both graphs, retaining the full KV axis.
    sample = q[:1, :1, :16]
    ref = reference(
        sample, k[:1, :1], v[:1, :1], key_valid=None if mask is None else mask[:1]
    )
    torch.testing.assert_close(out[:1, :1, :16], ref, atol=0.015625, rtol=0.02)
    flush = (
        torch.zeros(flush_bytes, device="cuda", dtype=torch.uint8)
        if flush_bytes
        else None
    )
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(args.samples)
    ]
    kernel_graph = torch.cuda.CUDAGraph()
    flush_graph = torch.cuda.CUDAGraph() if flush is not None else None
    try:
        with torch.cuda.graph(kernel_graph):
            launch()
        if flush_graph is not None:
            with torch.cuda.graph(flush_graph):
                flush.add_(1)
        for _ in range(args.warmup):
            if flush_graph is not None:
                flush_graph.replay()
            kernel_graph.replay()
        for start, end in events:
            if flush_graph is not None:
                flush_graph.replay()
            start.record()
            kernel_graph.replay()
            end.record()
        events[-1][1].synchronize()
        return statistics.median(start.elapsed_time(end) for start, end in events)
    finally:
        kernel_graph.reset()
        if flush_graph is not None:
            flush_graph.reset()


def main():
    args = _parse_args()
    flush_bytes = 256 * 1024**2 if args.cache_mode == "cold" else 0
    report = dict(vars(args), flush_bytes=flush_bytes)
    if not args.dry_run:
        report["median_ms"] = _measure(args, flush_bytes)
        report["gpu"] = torch.cuda.get_device_name()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
