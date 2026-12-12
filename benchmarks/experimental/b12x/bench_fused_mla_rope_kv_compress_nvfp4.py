# SPDX-License-Identifier: Apache-2.0

"""Benchmark one experimental SM12x combined MLA cache write per graph replay.

Example: python -m benchmarks.experimental.b12x.bench_fused_mla_rope_kv_compress_nvfp4 \
    --m 256 --page-size 64 --cache-mode cold --mma-sf
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch


def make_inputs(m: int, page_size: int, mma_sf: bool, device: torch.device):
    """A split BF16 projection with unique, shuffled physical destinations."""
    rng = torch.Generator(device=device).manual_seed(42)
    pages = (m + page_size - 1) // page_size
    capacity = pages * page_size
    x = torch.randn((m, 576), device=device, dtype=torch.bfloat16, generator=rng)
    angles = torch.randn((m, 32), device=device, generator=rng)
    if mma_sf:
        from b12x._lib.intrinsics.reference import as_grouped_scale_view

        storage = torch.zeros(
            (1, (capacity + 127) // 128 * 128, 36), dtype=torch.uint8, device=device
        )
        scales = as_grouped_scale_view(storage, capacity, 576)
    else:
        scales = torch.zeros((pages, page_size, 36), dtype=torch.uint8, device=device)
    return dict(
        c_kv=x[:, :512],
        k_rope=x[:, 512:],
        weight=torch.randn(512, device=device, dtype=torch.bfloat16, generator=rng),
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=1),
        positions=torch.arange(m, device=device),
        slot_mapping=torch.randperm(capacity, device=device, generator=rng)[:m],
        out=torch.zeros((pages, page_size, 288), dtype=torch.uint8, device=device),
        out_sf=scales,
    )


def check_result(inputs):
    from b12x.attention._fused_mla_rope_kv_compress_nvfp4_reference import (
        canonical_e2m1,
        fused_mla_rope_kv_compress_nvfp4_reference,
    )

    expected = torch.zeros_like(inputs["out"])
    expected_sf = torch.zeros_like(inputs["out_sf"].view(torch.uint8))
    fused_mla_rope_kv_compress_nvfp4_reference(
        **(inputs | {"out": expected, "out_sf": expected_sf})
    )
    torch.testing.assert_close(
        canonical_e2m1(inputs["out"]), canonical_e2m1(expected), rtol=0, atol=0
    )
    torch.testing.assert_close(
        inputs["out_sf"].view(torch.uint8), expected_sf, rtol=0, atol=0
    )


@torch.no_grad()
def benchmark(args, flush_bytes):
    from b12x.attention._fused_mla_rope_kv_compress_nvfp4 import (
        fused_mla_rope_kv_compress_nvfp4,
        is_supported,
    )
    from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
    from benchmarks.experimental.b12x.common import make_l2_flush_fn

    device = torch.device("cuda", args.device)
    if not is_supported(device):
        raise SystemExit("requires SM120 or SM121 and CuTe DSL")
    with torch.cuda.device(device):
        use_pdl = args.use_pdl
        if use_pdl is None:
            use_pdl = sm120_consumer_pdl_enabled(device, default=False)
        inputs = make_inputs(args.m, args.page_size, args.mma_sf, device)
        flush = make_l2_flush_fn(flush_bytes > 0, bytes_hint=flush_bytes)
        kernel_graph = torch.cuda.CUDAGraph()
        flush_graph = torch.cuda.CUDAGraph() if flush is not None else None
        try:
            for _ in range(args.warmup):
                fused_mla_rope_kv_compress_nvfp4(**inputs, use_pdl=use_pdl)
            if flush_graph is not None:
                flush()
                with torch.cuda.graph(flush_graph):
                    flush()
            with torch.cuda.graph(kernel_graph):
                fused_mla_rope_kv_compress_nvfp4(**inputs, use_pdl=use_pdl)
            inputs["out"].zero_()
            inputs["out_sf"].view(torch.uint8).zero_()
            kernel_graph.replay()
            check_result(inputs)
            events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(args.replays)
            ]
            kernel_graph.replay()
            for start, end in events:
                if flush_graph is not None:
                    flush_graph.replay()
                start.record()
                kernel_graph.replay()
                end.record()
            events[-1][1].synchronize()
            samples = [start.elapsed_time(end) * 1000 for start, end in events]
        finally:
            kernel_graph.reset()
            if flush_graph is not None:
                flush_graph.reset()
    return dict(
        gpu=torch.cuda.get_device_name(device),
        use_pdl=use_pdl,
        median_us=statistics.median(samples),
        samples_us=samples,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--m", type=int, default=256, help="number of tokens")
    parser.add_argument("--page-size", type=int, choices=(16, 64), default=64)
    parser.add_argument(
        "--mma-sf", action="store_true", help="use the six-dimensional MMA scale view"
    )
    parser.add_argument(
        "--use-pdl", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--replays", type=int, default=50)
    args = parser.parse_args(argv)
    if not 0 < args.m < 2**31 or min(args.warmup, args.replays) <= 0:
        parser.error("m must fit positive int32; warmup and replays must be positive")
    if not 0 <= args.device <= 127:
        parser.error("device must be in [0, 127]")
    flush_bytes = 128 << 20 if args.cache_mode == "cold" else 0
    report = dict(
        benchmark="fused_mla_rope_kv_compress_nvfp4",
        **vars(args),
        l2_flush_bytes=flush_bytes,
        pages=(args.m + args.page_size - 1) // args.page_size,
        packed_bytes_per_token=288,
        scale_bytes_per_token=36,
    )
    if not args.dry_run:
        report.update(benchmark(args, flush_bytes))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
