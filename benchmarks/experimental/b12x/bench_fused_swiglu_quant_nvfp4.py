# SPDX-License-Identifier: Apache-2.0
"""Time one experimental gated NVFP4 launch per CUDA graph replay.

python benchmarks/experimental/b12x/bench_fused_swiglu_quant_nvfp4.py --dry-run
python benchmarks/experimental/b12x/bench_fused_swiglu_quant_nvfp4.py --cache-mode cold
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

from b12x.quantization._fused_swiglu_quant_nvfp4 import (
    _geometry,
    allocate_outputs,
    fused_swiglu_quant_nvfp4,
)
from b12x.quantization._fused_swiglu_quant_nvfp4_reference import (
    canonicalize_e2m1,
    fused_swiglu_quant_nvfp4_reference,
)


def _case(args) -> dict:
    if args.m <= 0 or args.warmup <= 0 or args.iters <= 0:
        raise ValueError("m, warmup and iters must be positive")
    groups, row_tiles, quartets = _geometry(args.m, args.n, args.sf_layout)
    scale_bytes = (
        args.m * groups if args.sf_layout == "linear" else row_tiles * quartets * 512
    )
    return {
        **vars(args),
        "flush_bytes": 128 * 1024**2 if args.cache_mode == "cold" else 0,
        "input_bytes": 4 * args.m * args.n + 4,
        "packed_bytes": args.m * args.n // 2,
        "scale_bytes": scale_bytes,
        "intermediate_bytes_avoided": 4 * args.m * args.n,
    }


def _sample(run, *, warmup: int, iters: int, flush_bytes: int) -> list[float]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        flush = (
            torch.zeros(flush_bytes, dtype=torch.uint8, device="cuda")
            if flush_bytes
            else None
        )
        for _ in range(warmup):
            run()
        stream.synchronize()
        kernel_graph = torch.cuda.CUDAGraph()
        flush_graph = torch.cuda.CUDAGraph() if flush is not None else None
        try:
            with torch.cuda.graph(kernel_graph, stream=stream):
                run()
            if flush_graph is not None:
                with torch.cuda.graph(flush_graph, stream=stream):
                    flush.add_(1)
                flush_graph.replay()
            kernel_graph.replay()
            pairs = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(iters)
            ]
            # Initialize the lazy events before recording the measured pairs.
            for start, end in pairs:
                start.record(stream)
                end.record(stream)
            stream.synchronize()
            for start, end in pairs:
                if flush_graph is not None:
                    flush_graph.replay()
                start.record(stream)
                kernel_graph.replay()
                end.record(stream)
            stream.synchronize()
            return [start.elapsed_time(end) * 1000.0 for start, end in pairs]
        finally:
            kernel_graph.reset()
            if flush_graph is not None:
                flush_graph.reset()


@torch.no_grad()
def _measure(args, case: dict) -> dict:
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(
        (args.m, 2 * args.n), dtype=dtype, device="cuda", generator=generator
    )
    scale = torch.tensor([128.0], device="cuda", dtype=torch.float32)
    out, sf = allocate_outputs(args.m, args.n, sf_layout=args.sf_layout)
    options = dict(
        activation=args.activation,
        input_layout=args.input_layout,
        sf_layout=args.sf_layout,
    )

    def run():
        fused_swiglu_quant_nvfp4(
            x, scale, out=out, out_sf=sf, use_pdl=args.pdl, **options
        )

    run()
    ref, ref_sf = fused_swiglu_quant_nvfp4_reference(x, scale, **options)
    torch.testing.assert_close(canonicalize_e2m1(out), ref, rtol=0, atol=0)
    torch.testing.assert_close(
        sf.view(torch.uint8), ref_sf.view(torch.uint8), rtol=0, atol=0
    )
    samples = _sample(
        run, warmup=args.warmup, iters=args.iters, flush_bytes=case["flush_bytes"]
    )
    return {
        "device": torch.cuda.get_device_name(),
        "median_us": statistics.median(samples),
        "samples_us": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--activation", choices=("swiglu", "geglu"), default="swiglu")
    parser.add_argument(
        "--input-layout", choices=("split", "interleaved"), default="split"
    )
    parser.add_argument("--sf-layout", choices=("linear", "mma"), default="mma")
    parser.add_argument("--pdl", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    case = _case(args)
    if not args.dry_run:
        case.update(_measure(args, case))
    print(json.dumps(case, allow_nan=False))


if __name__ == "__main__":
    main()
