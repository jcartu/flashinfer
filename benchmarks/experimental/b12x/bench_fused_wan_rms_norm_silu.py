"""Benchmark fused Wan RMS norm and SiLU against eager FP32 operations."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from b12x.norm._fused_wan_rms_norm_silu import (
    SUPPORTED_CHANNELS,
    compile_fused_wan_rms_norm_silu,
    fused_wan_rms_norm_silu,
    is_supported,
)
from benchmarks.experimental.b12x.common import (
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)

DEFAULT_CASES = ((144, 64), (288, 128), (576, 256), (1152, 512), (1152, 1024))
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _unfused(x, gamma, *, apply_silu=True, output_dtype=None, out=None):
    """FP32-accumulation baseline, executable on CPU and CUDA."""
    value = x.float()
    norm = value.square().sum(dim=1, keepdim=True).sqrt()
    value = value / norm.clamp_min(1.0e-12)
    value = value * math.sqrt(x.shape[1]) * gamma.float().view(1, -1, 1, 1)
    if apply_silu:
        value = F.silu(value)
    value = value.to(x.dtype if output_dtype is None else output_dtype)
    if out is not None:
        out.copy_(value)
        return out
    return value


def _dry_run(cases, args):
    x = torch.full((1, 144, 2, 3), 1.0e-14)
    gamma = torch.linspace(0.5, 1.5, 144)
    actual = _unfused(x, gamma, apply_silu=False)
    expected = x / 1.0e-12 * math.sqrt(144) * gamma.view(1, -1, 1, 1)
    torch.testing.assert_close(actual, expected, atol=1.0e-6, rtol=1.0e-6)
    silu = _unfused(x.to(memory_format=torch.channels_last), gamma)
    torch.testing.assert_close(silu, F.silu(expected), atol=1.0e-6, rtol=1.0e-6)
    return {
        "dry_run": True,
        "cpu_baseline": "passed",
        "cold_l2": args.cold_l2,
        "l2_flush_bytes": resolve_l2_flush_bytes(args.l2_flush_bytes)
        if args.cold_l2
        else 0,
        "fast_math": args.fast_math,
        "cases": [
            {"batch": args.batch, "channels": channels, "height": size, "width": size}
            for channels, size in cases
        ],
    }


def _gpu_benchmark(cases, args):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required unless --dry-run is used")
    device = torch.device("cuda", torch.cuda.current_device())
    if not is_supported(device):
        raise SystemExit("an SM120 or SM121 CUDA device is required")
    dtype = _DTYPES[args.dtype]
    l2_flush = make_l2_flush_fn(args.cold_l2, args.l2_flush_bytes)
    l2_bytes = resolve_l2_flush_bytes(args.l2_flush_bytes) if args.cold_l2 else 0
    records = []
    for channels, size in cases:
        shape = (args.batch, channels, size, size)
        x = torch.randn(shape, device=device, dtype=dtype)
        gamma = torch.randn((channels,), device=device, dtype=torch.float32)
        if args.channels_last:
            x = x.to(memory_format=torch.channels_last)
        fused_out = torch.empty_like(x)

        # Compile and warm both arms before graph capture or timing.
        compile_fused_wan_rms_norm_silu(
            channels,
            input_dtype=dtype,
            output_dtype=dtype,
            channels_last=args.channels_last,
            apply_silu=not args.no_silu,
            use_pdl=True,
            fast_math=args.fast_math,
            device=device,
        )

        def fused():
            return fused_wan_rms_norm_silu(
                x,
                gamma,
                out=fused_out,
                apply_silu=not args.no_silu,
                use_pdl=True,
                fast_math=args.fast_math,
            )

        def baseline():
            return _unfused(x, gamma, apply_silu=not args.no_silu)

        baseline_ref = None
        for _ in range(max(1, args.warmup)):
            fused()
            baseline_ref = baseline()
        if l2_flush is not None:
            l2_flush()
        torch.cuda.synchronize(device)
        assert baseline_ref is not None
        torch.testing.assert_close(fused_out, baseline_ref, atol=2.0e-2, rtol=2.0e-2)
        fused_graph = capture_cuda_graph(fused, warmup=args.warmup)
        baseline_graph = capture_cuda_graph(baseline, warmup=args.warmup)
        fused_samples = bench_cuda_graph(
            fused_graph,
            replays=args.iterations,
            l2_flush=l2_flush,
        )["replay_us"]
        baseline_samples = bench_cuda_graph(
            baseline_graph,
            replays=args.iterations,
            l2_flush=l2_flush,
        )["replay_us"]
        fused_us = statistics.median(fused_samples)
        baseline_us = statistics.median(baseline_samples)
        record = {
            "batch": args.batch,
            "channels": channels,
            "height": size,
            "width": size,
            "layout": "nhwc" if args.channels_last else "nchw",
            "dtype": args.dtype,
            "apply_silu": not args.no_silu,
            "fast_math": args.fast_math,
            "cold_l2": args.cold_l2,
            "l2_flush_bytes": l2_bytes,
            "fused_us": fused_us,
            "unfused_us": baseline_us,
            "speedup": baseline_us / fused_us,
            "fused_samples_us": fused_samples,
            "unfused_samples_us": baseline_samples,
        }
        records.append(record)
        print(json.dumps(record), flush=True)
        fused_graph.reset()
        baseline_graph.reset()
    return {"dry_run": False, "device": str(device), "records": records}


def _case(text):
    try:
        channels, size = map(int, text.split(":", 1))
    except ValueError as error:
        raise argparse.ArgumentTypeError("case must be CHANNELS:SIZE") from error
    if channels not in SUPPORTED_CHANNELS or size <= 0:
        raise argparse.ArgumentTypeError("unsupported channels or nonpositive size")
    return channels, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", type=_case, dest="cases")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--no-silu", action="store_true")
    parser.add_argument("--fast-math", action="store_true", default=False)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", "--output", type=Path)
    args = parser.parse_args()
    if args.batch <= 0 or args.warmup < 0 or args.iterations <= 0:
        parser.error(
            "batch and iterations must be positive; warmup must be nonnegative"
        )
    cases = tuple(args.cases) if args.cases else DEFAULT_CASES
    report = _dry_run(cases, args) if args.dry_run else _gpu_benchmark(cases, args)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
    elif args.dry_run:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
