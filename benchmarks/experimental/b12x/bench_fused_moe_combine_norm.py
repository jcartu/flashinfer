"""Cold-L2 CUDA-graph benchmark for the fused SM120 MoE exit.

The baseline is the realistic unfused PyTorch sequence: advanced-index gather,
FP32 weighted top-k reduction, optional shared-expert and residual additions,
and an optional FP32 or FP64 RMSNorm. Each timed CUDA-graph replay contains one
complete operation. L2 eviction happens before the start event and is excluded
from the reported operation time.
"""

from __future__ import annotations

import argparse
import json
import statistics


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=_positive_int, default=32)
    parser.add_argument("--hidden", type=_positive_int, default=4096)
    parser.add_argument("--top-k", type=int, choices=range(2, 17), default=8)
    parser.add_argument("--norm", choices=("none", "fp32", "fp64"), default="fp32")
    parser.add_argument("--norm-weight-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--shared-expert", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--residual", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--use-pdl", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--fast-math", action="store_true", default=False)
    parser.add_argument(
        "--cold-l2", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=_positive_int, default=30)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _configuration(args) -> dict[str, object]:
    return {
        "dry_run": bool(args.dry_run),
        "rows": args.rows,
        "hidden": args.hidden,
        "top_k": args.top_k,
        "norm": args.norm,
        "norm_weight_dtype": args.norm_weight_dtype,
        "shared_expert": args.shared_expert,
        "residual": args.residual,
        "use_pdl": args.use_pdl,
        "fast_math": args.fast_math,
        "cold_l2": args.cold_l2,
        "l2_flush_bytes": args.l2_flush_bytes,
        "warmup": args.warmup,
        "iters": args.iters,
        "seed": args.seed,
        "cuda_graph": True,
        "graph_replays_per_timing": 1,
        "has_b12x_unfused_baseline": (
            args.norm == "fp32"
            and args.norm_weight_dtype == "bf16"
            and args.hidden % 4 == 0
        ),
    }


def _reference(
    expert_outputs,
    indices64,
    weights,
    shared_expert,
    residual,
    norm_weight,
    norm,
):
    import torch

    combined = (expert_outputs[indices64].float() * weights.unsqueeze(-1)).sum(dim=1)
    if shared_expert is not None:
        combined = combined + shared_expert.float()
    if residual is not None:
        combined = combined + residual.float()
    if norm == "none":
        return combined.bfloat16()
    dtype = torch.float64 if norm == "fp64" else torch.float32
    values = combined.to(dtype)
    inverse = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1.0e-6)
    return (values * inverse * norm_weight.to(dtype)).bfloat16()


def _capture(fn):
    import torch

    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def _time_graph(graph, flush, warmup: int, iters: int) -> list[float]:
    import torch

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        if flush is not None:
            flush()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def _run(args, config) -> dict[str, object]:
    import torch

    from b12x.moe._fused_moe_combine_norm import (
        FusedMoeCombineResidualNormKernel,
        is_supported,
    )
    from benchmarks.experimental.b12x.common import (
        make_l2_flush_fn,
        resolve_l2_flush_bytes,
    )

    if not is_supported():
        raise SystemExit("SM120/SM121 with CuTe DSL is required")
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    rows, hidden, top_k = args.rows, args.hidden, args.top_k
    expert_outputs = (
        (torch.randn((rows * top_k, hidden), generator=generator) * 0.25)
        .bfloat16()
        .to(device)
    )
    indices = (
        torch.randperm(rows * top_k, generator=generator, dtype=torch.int32)
        .reshape(rows, top_k)
        .to(device)
    )
    indices64 = indices.long()
    weights = torch.softmax(torch.randn((rows, top_k), generator=generator), dim=-1).to(
        device
    )
    shared_expert = (
        (torch.randn((rows, hidden), generator=generator) * 0.2).bfloat16().to(device)
        if args.shared_expert
        else None
    )
    residual = (
        (torch.randn((rows, hidden), generator=generator) * 0.2).bfloat16().to(device)
        if args.residual
        else None
    )
    weight_dtype = torch.float32 if args.norm_weight_dtype == "fp32" else torch.bfloat16
    norm_weight = (
        (0.5 + torch.rand((hidden,), generator=generator)).to(weight_dtype).to(device)
    )
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    norm = None if args.norm == "none" else args.norm
    kernel = FusedMoeCombineResidualNormKernel(
        hidden,
        top_k,
        norm_dtype=norm,
        use_pdl=args.use_pdl,
        fast_math=args.fast_math,
    )

    def fused():
        return kernel.run(
            expert_outputs,
            indices,
            weights,
            output,
            shared_expert=shared_expert,
            residual=residual,
            norm_weight=norm_weight if norm is not None else None,
        )

    def baseline():
        return _reference(
            expert_outputs,
            indices64,
            weights,
            shared_expert,
            residual,
            norm_weight,
            args.norm,
        )

    actual = fused()
    expected = baseline()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    difference = (actual.float() - expected.float()).abs()
    max_abs = difference.max().item()
    max_rel = (difference / expected.float().abs().clamp_min(1.0e-12)).max().item()

    b12x_unfused_samples: list[float] | None = None
    fused_graph = _capture(fused)
    baseline_graph = _capture(baseline)
    b12x_graph = None
    try:
        resolved_l2_flush_bytes = (
            resolve_l2_flush_bytes(args.l2_flush_bytes) if args.cold_l2 else 0
        )
        flush = make_l2_flush_fn(args.cold_l2, resolved_l2_flush_bytes)
        fused_samples = _time_graph(fused_graph, flush, args.warmup, args.iters)
        baseline_samples = _time_graph(baseline_graph, flush, args.warmup, args.iters)
        b12x_max_abs = None
        if config["has_b12x_unfused_baseline"]:
            from b12x.norm import torch_rmsnorm
            from b12x.preparation import PreparationSession, PreparedCall

            sample_combined = torch.empty(
                (rows, hidden), dtype=torch.bfloat16, device=device
            )
            b12x_out = torch.empty_like(output)
            query = torch_rmsnorm.query_from_call(
                sample_combined, norm_weight, out=b12x_out, eps=1.0e-6
            )
            rmsnorm_plan = torch_rmsnorm.plan(query, device=device)
            with PreparationSession(
                device=device, autotune=False, reclaim_programs=False
            ) as session:
                session.prepare(
                    (
                        rmsnorm_plan.request(
                            name="norm",
                            prepare_call=lambda state: PreparedCall(
                                run=lambda: state.run(
                                    sample_combined,
                                    norm_weight,
                                    out=b12x_out,
                                    eps=1.0e-6,
                                ),
                                output=b12x_out,
                            ),
                        ),
                    )
                )

                def b12x_unfused():
                    combined = (
                        expert_outputs[indices64].float() * weights.unsqueeze(-1)
                    ).sum(dim=1)
                    if shared_expert is not None:
                        combined = combined + shared_expert.float()
                    if residual is not None:
                        combined = combined + residual.float()
                    return torch_rmsnorm.run(
                        combined.bfloat16(),
                        norm_weight,
                        out=b12x_out,
                        eps=1.0e-6,
                        plan=rmsnorm_plan,
                    )

                b12x_out.zero_()
                b12x_unfused()
                torch.cuda.synchronize()
                torch.testing.assert_close(b12x_out, expected, rtol=0.02, atol=0.02)
                b12x_max_abs = float(
                    (b12x_out.float() - expected.float()).abs().max().item()
                )

                b12x_graph = _capture(b12x_unfused)
                b12x_unfused_samples = _time_graph(
                    b12x_graph, flush, args.warmup, args.iters
                )
    finally:
        fused_graph.reset()
        baseline_graph.reset()
        if b12x_graph is not None:
            b12x_graph.reset()
    fused_us = statistics.median(fused_samples)
    baseline_us = statistics.median(baseline_samples)
    result: dict[str, object] = {
        **config,
        "l2_flush_bytes": resolved_l2_flush_bytes,
        "dry_run": False,
        "device": torch.cuda.get_device_name(device),
        "correct": True,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "fused_median_us": fused_us,
        "baseline_median_us": baseline_us,
        "speedup": baseline_us / fused_us,
        "fused_min_us": min(fused_samples),
        "fused_max_us": max(fused_samples),
        "baseline_min_us": min(baseline_samples),
        "baseline_max_us": max(baseline_samples),
    }
    if b12x_unfused_samples is not None:
        b12x_us = statistics.median(b12x_unfused_samples)
        result["b12x_unfused_correct"] = True
        result["b12x_unfused_max_abs_error"] = b12x_max_abs
        result["b12x_unfused_median_us"] = b12x_us
        result["speedup_vs_b12x_unfused"] = b12x_us / fused_us
        result["b12x_unfused_min_us"] = min(b12x_unfused_samples)
        result["b12x_unfused_max_us"] = max(b12x_unfused_samples)
    return result


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.hidden > 16384:
        parser.error("--hidden must be at most 16384")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if args.l2_flush_bytes < 0:
        parser.error("--l2-flush-bytes must be nonnegative")
    config = _configuration(args)
    if args.dry_run:
        print(json.dumps(config, sort_keys=True))
        return 0
    print(json.dumps(_run(args, config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
