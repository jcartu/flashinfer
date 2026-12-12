"""CUDA graph latency for experimental SM12x sampling.

python -m benchmarks.experimental.b12x.bench_fused_topk_topp_minp_sampling \
    --batch 8 --vocab 163840 --top-k 64 --cache-mode cold
"""

import argparse
import json
import statistics

import torch

from b12x.sampling._fused_topk_topp_minp_sampling import (
    _validate_parameters,
    fused_topk_topp_minp_sampling,
)
from b12x.sampling._fused_topk_topp_minp_sampling_reference import (
    fused_topk_topp_minp_sampling_reference,
)


@torch.no_grad()
def _measure(args, flush_bytes):
    generator = torch.Generator(device="cuda").manual_seed(42)
    logits = torch.randn(
        (args.batch, args.vocab),
        dtype=getattr(torch, args.dtype),
        device="cuda",
        generator=generator,
    )
    out = torch.empty(args.batch, device="cuda", dtype=torch.int32)
    filters = dict(
        temperature=args.temperature,
        min_p=args.min_p,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=42,
        offset=0,
    )
    for _ in range(args.warmup):
        fused_topk_topp_minp_sampling(logits, out=out, **filters)
    expected = fused_topk_topp_minp_sampling_reference(logits, **filters)
    torch.testing.assert_close(out, expected)
    kernel_graph = torch.cuda.CUDAGraph()
    flush_graph = torch.cuda.CUDAGraph() if flush_bytes else None
    try:
        with torch.cuda.graph(kernel_graph):
            fused_topk_topp_minp_sampling(logits, out=out, **filters)
        if flush_graph is not None:
            buffer = torch.zeros(flush_bytes, device="cuda", dtype=torch.uint8)
            with torch.cuda.graph(flush_graph):
                buffer.add_(1)
            flush_graph.replay()
        out.fill_(-1)
        kernel_graph.replay()
        torch.testing.assert_close(out, expected)
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(args.iters)
        ]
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=128256)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    if min(args.batch, args.warmup, args.iters) < 1:
        parser.error("batch, warmup and iters must be positive")
    try:
        _validate_parameters(
            args.vocab, args.temperature, args.min_p, args.top_k, args.top_p
        )
    except ValueError as exc:
        parser.error(str(exc))
    flush_bytes = 128 * 1024**2 if args.cache_mode == "cold" else 0
    result = dict(vars(args), flush_bytes=flush_bytes)
    if not args.dry_run:
        result["device"] = torch.cuda.get_device_name()
        result["median_ms"] = _measure(args, flush_bytes)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
