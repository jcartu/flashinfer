# SPDX-License-Identifier: Apache-2.0
"""Compare experimental end-to-end NVFP4 diffusion attention with PyTorch SDPA.

Example: python -m benchmarks.experimental.b12x.bench_sage3_diffusion \
    --seq-len 4097 --dim 128 --mask --cache-mode cold --json result.json
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from b12x.attention.sage3_diffusion import sage3_diffusion_attn


@torch.inference_mode()
def _measure(args, sweep):
    from b12x.preparation import PreparedCall
    from b12x.testing.benchmark import measure_calls
    from benchmarks.experimental.b12x.common import (
        make_l2_flush_fn,
        resolve_l2_flush_bytes,
    )

    rng = torch.Generator(device="cuda").manual_seed(17)
    shape = (args.batch, args.seq_len, args.heads, args.dim)
    q, k, v = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        for _ in range(3)
    )
    mask = None
    if args.mask:
        mask = torch.rand(shape[:2], device="cuda", generator=rng) > 0.1
    sdpa_mask = None if mask is None else mask[:, None, None, :]

    def sdpa():
        return scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=sdpa_mask
        ).transpose(1, 2)

    def sage3():
        return sage3_diffusion_attn(
            q, k, v, key_valid=mask, fast_math=args.fast_math, use_pdl=args.use_pdl
        )

    # Resolve SDPA's backend and all four custom launches before creating
    # the sampler. Include K smoothing, packing and the output in every sample.
    reference = sdpa().float()
    actual = sage3().float()
    torch.cuda.synchronize()
    rel_l2 = float((actual - reference).norm() / reference.norm().clamp_min(1e-12))
    if not torch.isfinite(actual).all():
        raise RuntimeError("nonfinite attention output")
    actual_sweep = resolve_l2_flush_bytes(sweep) if sweep > 0 else 0
    flush = make_l2_flush_fn(actual_sweep > 0, actual_sweep)
    calls = {
        name: PreparedCall(run=fn, produce=lambda: None, owners=(q, k, v, mask))
        for name, fn in (("sdpa", sdpa), ("sage3", sage3))
    }
    result = measure_calls(
        calls,
        samples=args.samples,
        rounds=args.rounds,
        eviction=flush if flush else (lambda: None),
    )
    times = result.latencies_us
    return {
        "gpu": torch.cuda.get_device_name(),
        "method": result.method,
        "l2_sweep_bytes": actual_sweep,
        "relative_l2": rel_l2,
        "latency_us": times,
        "speedup": times["sdpa"] / times["sage3"],
        "samples_us": {name: result.raw_samples(name) for name in calls},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--dim", type=int, choices=(64, 128), default=128)
    p.add_argument("--mask", action="store_true")
    p.add_argument("--fast-math", action="store_true")
    p.add_argument("--use-pdl", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--cache-mode", choices=("cold", "warm"), default="warm")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    if min(args.batch, args.seq_len, args.heads, args.samples, args.rounds) < 1:
        p.error("sizes, samples and rounds must be positive")
    sweep = 128 << 20 if args.cache_mode == "cold" else 0
    report = {k: v for k, v in vars(args).items() if k != "json"}
    report.update(l2_sweep_bytes=sweep, dtype="bfloat16", arms=["sdpa", "sage3"])
    if not args.dry_run:
        report.update(_measure(args, sweep))
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
