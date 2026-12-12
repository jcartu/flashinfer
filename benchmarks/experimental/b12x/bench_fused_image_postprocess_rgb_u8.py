# SPDX-License-Identifier: Apache-2.0
"""Benchmark fused image postprocessing against the unfused PyTorch expression."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from benchmarks.experimental.b12x.common import (
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)
from b12x.sequence._fused_image_postprocess_rgb_u8 import (
    compile_fused_image_postprocess_rgb_u8,
    fused_image_postprocess_rgb_u8,
    launch_grid,
)


@dataclass(frozen=True)
class BenchCase:
    batch: int
    channels: int
    height: int
    width: int

    @property
    def name(self) -> str:
        kind = "rgb" if self.channels == 3 else "rgba"
        return f"b{self.batch}_{self.height}x{self.width}_{kind}"


DEFAULT_CASES = tuple(
    BenchCase(batch, channels, height, width)
    for height, width, channels in (
        (1024, 1024, 3),
        (1024, 1024, 4),
        (768, 1280, 3),
        (1024, 1536, 4),
        (2048, 2048, 3),
        (2048, 2048, 4),
    )
    for batch in (1, 2, 4)
)


def _unfused(source: torch.Tensor) -> torch.Tensor:
    return (
        ((source.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .contiguous()
    )


def _dry_run(cases: tuple[BenchCase, ...]) -> list[dict[str, object]]:
    sample = torch.tensor(
        [[[[-2.0, -1.0, 0.0, 1.0, 2.0, float("nan")]]]],
        dtype=torch.float32,
    ).expand(1, 3, 1, 6)
    actual = _unfused(sample)
    expected = torch.tensor([0, 0, 128, 255, 255, 0], dtype=torch.uint8)
    torch.testing.assert_close(actual[0, 0, :, 0], expected, rtol=0, atol=0)
    results = []
    for case in cases:
        grid = launch_grid(case.batch, case.height, case.width)
        results.append(
            {
                **asdict(case),
                "name": case.name,
                "grid": grid,
                "use_pdl": True,
                "dry_run": True,
            }
        )
    return results


def _benchmark(
    cases: tuple[BenchCase, ...],
    *,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    l2_flush_bytes: int,
    verify: bool,
) -> list[dict[str, object]]:
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes) if l2_flush_bytes > 0 else 0
    flush = make_l2_flush_fn(resolved_l2 > 0, resolved_l2)
    results = []
    for case in cases:
        compile_fused_image_postprocess_rgb_u8(
            case.channels, dtype, device=device, use_pdl=True
        )
        source = torch.randn(
            (case.batch, case.channels, case.height, case.width),
            dtype=torch.float32,
            device=device,
        ).to(dtype)
        output = torch.empty(
            (case.batch, case.height, case.width, case.channels),
            dtype=torch.uint8,
            device=device,
        )

        def run_fused() -> torch.Tensor:
            return fused_image_postprocess_rgb_u8(source, output=output, use_pdl=True)

        def run_unfused() -> torch.Tensor:
            return _unfused(source)

        run_fused()
        run_unfused()
        torch.cuda.synchronize(device)
        if verify:
            torch.testing.assert_close(run_fused(), _unfused(source), rtol=0, atol=0)
            torch.cuda.synchronize(device)

        fused_graph = capture_cuda_graph(run_fused, warmup=warmup)
        unfused_graph = capture_cuda_graph(run_unfused, warmup=warmup)
        fused_samples = bench_cuda_graph(fused_graph, replays=iters, l2_flush=flush)[
            "replay_us"
        ]
        unfused_samples = bench_cuda_graph(
            unfused_graph, replays=iters, l2_flush=flush
        )["replay_us"]
        fused_graph.reset()
        unfused_graph.reset()
        fused_us = statistics.median(fused_samples)
        unfused_us = statistics.median(unfused_samples)
        moved = source.numel() * source.element_size() + output.numel()
        results.append(
            {
                **asdict(case),
                "name": case.name,
                "device": str(device),
                "dtype": str(dtype),
                "grid": launch_grid(case.batch, case.height, case.width),
                "fused_us": fused_us,
                "unfused_us": unfused_us,
                "speedup": unfused_us / fused_us,
                "fused_gbps": moved / fused_us / 1000.0,
                "l2_flush_bytes": resolved_l2,
                "use_pdl": True,
                "dry_run": False,
            }
        )
        print(
            f"{case.name:<24} {str(device):<8} fused={fused_us:>9.2f} us "
            f"torch={unfused_us:>9.2f} us speedup={unfused_us / fused_us:>6.2f}x"
        )
    return results


def _dtype(name: str) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--filter", default="")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--json-out")
    args = parser.parse_args()
    if type(args.warmup) is not int or args.warmup < 0:
        parser.error("warmup must be a nonnegative int")
    if type(args.iters) is not int or args.iters <= 0:
        parser.error("iters must be a positive int")
    if type(args.l2_flush_bytes) is not int or args.l2_flush_bytes < 0:
        parser.error("l2-flush-bytes must be a nonnegative int")
    cases = tuple(case for case in DEFAULT_CASES if args.filter in case.name)
    if not cases:
        parser.error("case filter selected no benchmarks")

    if args.dry_run:
        results = _dry_run(cases)
        for result in results:
            print(f"{result['name']:<24} grid={result['grid']} [OK]")
    else:
        if not torch.cuda.is_available():
            parser.error("CUDA is required unless --dry-run is used")
        results = _benchmark(
            cases,
            dtype=_dtype(args.dtype),
            warmup=args.warmup,
            iters=args.iters,
            l2_flush_bytes=args.l2_flush_bytes,
            verify=not args.no_verify,
        )
    if args.json_out:
        destination = Path(args.json_out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
