"""Benchmark fused DiT gated residual, norm, and AdaLN against eager Torch."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.experimental.b12x.common import (
    _FALLBACK_L2_FLUSH_BYTES,
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    require_sm120,
    resolve_l2_flush_bytes,
)
from b12x.norm._fused_adaln_gate_residual_norm import (
    FusedAdaLnGateResidualNormKernel,
)


def _expand_rows(value: torch.Tensor, rows: int) -> torch.Tensor:
    if value.shape[0] == rows:
        return value
    return value.repeat_interleave(rows // value.shape[0], dim=0)


def _reference(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    norm_mode: str = "rms",
    eps: float = 1.0e-6,
    weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Independent FP32 reference with exact zero-gate residual selection."""
    rows = residual.shape[0]
    if rows == 0:
        empty_res = torch.empty_like(residual)
        return empty_res, None if norm_mode == "none" else torch.empty_like(residual)
    gate_rows = _expand_rows(gate, rows)
    residual_f32 = residual.to(torch.float32)
    sublayer_f32 = sublayer.to(torch.float32)
    if bias is not None:
        sublayer_f32 = sublayer_f32 + bias.to(torch.float32)
    value = residual_f32 + gate_rows.to(torch.float32) * sublayer_f32
    zero_gate = gate_rows == 0.0
    value = torch.where(zero_gate, residual_f32, value)
    residual_out = torch.where(zero_gate, residual, value.to(residual.dtype))
    if norm_mode == "none":
        return residual_out, None
    value_f64 = value.to(torch.float64)
    if norm_mode == "rms":
        variance = (value_f64 * value_f64).mean(dim=-1, keepdim=True)
        normalized = value_f64 / torch.sqrt(variance + eps)
        if weight is not None:
            normalized = normalized * weight.to(torch.float64)
    elif norm_mode == "layer":
        normalized = F.layer_norm(
            value_f64,
            (value_f64.shape[-1],),
            None if weight is None else weight.to(torch.float64),
            None if norm_bias is None else norm_bias.to(torch.float64),
            eps,
        )
    else:
        raise ValueError(f"unknown norm mode {norm_mode!r}")
    if norm_mode == "rms" and norm_bias is not None:
        normalized = normalized + norm_bias.to(torch.float64)
    if next_scale is not None:
        scale = _expand_rows(next_scale, rows).to(torch.float64)
        shift = _expand_rows(next_shift, rows).to(torch.float64)
        normalized = normalized * (1.0 + scale) + shift
    return residual_out, normalized.to(residual.dtype)


def _unfused(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    norm_mode: str = "rms",
    eps: float = 1.0e-6,
    weight: torch.Tensor | None = None,
    norm_bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Copy-free native-dtype eager baseline; outputs are newly allocated."""
    sublayer_value = sublayer if bias is None else sublayer + bias
    grouped = sublayer_value.view(gate.shape[0], -1, residual.shape[-1])
    residual_out = residual + (grouped * gate[:, None, :]).view_as(residual)
    if norm_mode == "none":
        return residual_out, None
    if norm_mode == "rms":
        out = F.rms_norm(residual_out, (residual.shape[-1],), weight, eps)
        if norm_bias is not None:
            out = out + norm_bias
    elif norm_mode == "layer":
        out = F.layer_norm(
            residual_out,
            (residual.shape[-1],),
            weight,
            norm_bias,
            eps,
        )
    else:
        raise ValueError(f"unknown norm mode {norm_mode!r}")
    if next_scale is not None:
        grouped = out.view(next_scale.shape[0], -1, out.shape[-1])
        out = (
            grouped * (1.0 + next_scale[:, None, :]) + next_shift[:, None, :]
        ).view_as(out)
    return residual_out, out


def _median(samples) -> float:
    return float(statistics.median(samples["replay_us"]))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[64, 256, 1024, 4096, 8192]
    )
    parser.add_argument(
        "--widths", type=int, nargs="+", default=[1536, 2560, 3072, 3840, 4096, 5120]
    )
    parser.add_argument(
        "--dtypes", choices=("bf16", "fp16", "fp32"), nargs="+", default=["bf16"]
    )
    parser.add_argument("--norm-mode", choices=("none", "rms", "layer"), default="rms")
    parser.add_argument("--eps", type=float, default=1.0e-6)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--fast-math", action="store_true")
    parser.add_argument("--no-pdl", action="store_true")
    parser.add_argument("--per-row-parameters", action="store_true")
    parser.add_argument("--torch-compile", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out")
    return parser


def _write_json(path: str | None, payload: dict) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> dict:
    args = _parser().parse_args(argv)
    if args.warmup < 0 or args.iters <= 0:
        raise ValueError("warmup must be nonnegative and iters must be positive")
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if args.dry_run:
        result = {
            "dry_run": True,
            "rows": args.rows,
            "widths": args.widths,
            "dtypes": args.dtypes,
            "norm_mode": args.norm_mode,
            "fast_math": args.fast_math,
            "cold_l2": args.cold_l2,
            "l2_flush_bytes": (args.l2_flush_bytes or _FALLBACK_L2_FLUSH_BYTES)
            if args.cold_l2
            else 0,
            "torch_compile": args.torch_compile,
        }
        _write_json(args.json_out, result)
        return result

    require_sm120()
    device = torch.device("cuda", torch.cuda.current_device())
    l2_bytes = resolve_l2_flush_bytes(args.l2_flush_bytes) if args.cold_l2 else 0
    flush = make_l2_flush_fn(args.cold_l2, l2_bytes) if args.cold_l2 else None
    records = []
    for dtype_name in args.dtypes:
        dtype = dtype_map[dtype_name]
        for width in args.widths:
            for rows in args.rows:
                parameter_rows = rows if args.per_row_parameters else 1
                generator = torch.Generator(device="cpu").manual_seed(
                    1709 + rows * 31 + width
                )
                values = [
                    torch.randn(shape, dtype=torch.float32, generator=generator).to(
                        device=device, dtype=dtype
                    )
                    for shape in (
                        (rows, width),
                        (rows, width),
                        (parameter_rows, width),
                        (width,),
                        (width,),
                        (width,),
                        (parameter_rows, width),
                        (parameter_rows, width),
                    )
                ]
                residual, sublayer, gate, bias, weight, norm_bias, scale, shift = values
                gate.mul_(0.25)
                if args.norm_mode == "none":
                    weight = norm_bias = scale = shift = None
                if scale is not None:
                    scale.mul_(0.1)
                    shift.mul_(0.1)
                kernel = FusedAdaLnGateResidualNormKernel(
                    width,
                    dtype,
                    norm_mode=args.norm_mode,
                    eps=args.eps,
                    use_pdl=not args.no_pdl,
                    fast_math=args.fast_math,
                    device=device,
                )
                fused_residual = torch.empty_like(residual)
                fused_out = (
                    None if args.norm_mode == "none" else torch.empty_like(residual)
                )

                def fused_call():
                    return kernel(
                        residual,
                        sublayer,
                        gate,
                        bias=bias,
                        residual_out=fused_residual,
                        weight=weight,
                        norm_bias=norm_bias,
                        next_scale=scale,
                        next_shift=shift,
                        out=fused_out,
                    )

                def eager_call():
                    return _unfused(
                        residual,
                        sublayer,
                        gate,
                        bias=bias,
                        norm_mode=args.norm_mode,
                        eps=args.eps,
                        weight=weight,
                        norm_bias=norm_bias,
                        next_scale=scale,
                        next_shift=shift,
                    )

                fused_call()
                expected_residual, expected_out = _reference(
                    residual,
                    sublayer,
                    gate,
                    bias=bias,
                    norm_mode=args.norm_mode,
                    eps=args.eps,
                    weight=weight,
                    norm_bias=norm_bias,
                    next_scale=scale,
                    next_shift=shift,
                )
                torch.testing.assert_close(
                    fused_residual, expected_residual, rtol=2e-2, atol=2e-2
                )
                if fused_out is not None:
                    torch.testing.assert_close(
                        fused_out, expected_out, rtol=3e-2, atol=3e-2
                    )
                eager_call()
                compiled_call = (
                    torch.compile(eager_call) if args.torch_compile else None
                )
                if compiled_call is not None:
                    compiled_call()
                torch.cuda.synchronize(device)

                arms = [("fused", fused_call), ("eager", eager_call)]
                if compiled_call is not None:
                    arms.append(("torch_compile", compiled_call))
                timings = {}
                for name, call in arms:
                    graph = capture_cuda_graph(call, warmup=args.warmup)
                    samples = bench_cuda_graph(
                        graph, replays=args.iters, l2_flush=flush
                    )
                    timings[name] = {
                        "median_replay_us": _median(samples),
                        "replay_us": list(samples["replay_us"]),
                    }
                    graph.reset()
                records.append(
                    {
                        "rows": rows,
                        "width": width,
                        "dtype": dtype_name,
                        "parameter_rows": parameter_rows,
                        "arms": timings,
                    }
                )
    result = {
        "dry_run": False,
        "device": str(device),
        "norm_mode": args.norm_mode,
        "eps": args.eps,
        "fast_math": args.fast_math,
        "use_pdl": not args.no_pdl,
        "cold_l2": args.cold_l2,
        "l2_flush_bytes": l2_bytes,
        "warmup": args.warmup,
        "iters": args.iters,
        "records": records,
    }
    _write_json(args.json_out, result)
    return result


if __name__ == "__main__":
    main()
