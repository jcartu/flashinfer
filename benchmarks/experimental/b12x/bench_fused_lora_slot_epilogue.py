"""Benchmark SM12x fused dynamic LoRA slot epilogue against eager Torch."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from benchmarks.experimental.b12x.common import (
    _FALLBACK_L2_FLUSH_BYTES,
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    require_sm120,
    resolve_l2_flush_bytes,
)
from b12x.gemm._fused_lora_slot_epilogue import (
    FusedLoraSlotEpilogueKernel,
    SUPPORTED_RANKS,
)
from b12x.gemm._fused_lora_slot_epilogue_reference import (
    fused_lora_slot_epilogue_reference,
)


def _parse_shape(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"shape must have format KxN, got {spec!r}")
    in_features, out_features = int(parts[0]), int(parts[1])
    if in_features <= 0 or out_features <= 0:
        raise ValueError(f"shape dimensions must be positive, got {spec!r}")
    return in_features, out_features


def _unfused_active_broadcast(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_index: int,
    scale_tensor: torch.Tensor,
) -> torch.Tensor:
    """Copy-free native-dtype eager baseline for single-slot broadcast LoRA."""
    a_slot = lora_a[slot_index]  # [R, K]
    b_slot = lora_b[slot_index]  # [R, N]
    hidden = torch.matmul(x, a_slot.transpose(0, 1))
    delta = torch.matmul(hidden, b_slot)
    return base_out + delta * scale_tensor.to(base_out.dtype)


def _unfused_dynamic_masked(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_indices: torch.Tensor,
    lora_scales: torch.Tensor,
) -> torch.Tensor:
    """Graph-capturable eager dynamic-slot baseline (no host sync on disabled slots)."""
    num_slots = lora_a.shape[0]
    safe_slot = slot_indices.clamp(0, num_slots - 1).to(torch.int64)
    active = (slot_indices >= 0) & (slot_indices < num_slots) & (lora_scales != 0.0)
    eff_scale = torch.where(active, lora_scales, torch.zeros_like(lora_scales))
    if slot_indices.shape[0] == 1:
        a_sel = lora_a.index_select(0, safe_slot).squeeze(0)  # [R, K]
        b_sel = lora_b.index_select(0, safe_slot).squeeze(0)  # [R, N]
        hidden = torch.matmul(x, a_sel.transpose(0, 1))
        delta = torch.matmul(hidden, b_sel)
        return base_out + delta * eff_scale.to(base_out.dtype)
    a_sel = lora_a.index_select(0, safe_slot)  # [M, R, K]
    b_sel = lora_b.index_select(0, safe_slot)  # [M, R, N]
    hidden = torch.bmm(x.unsqueeze(1), a_sel.transpose(1, 2))
    delta = torch.bmm(hidden, b_sel).squeeze(1)
    return base_out + delta * eff_scale.unsqueeze(1).to(base_out.dtype)


def _median(samples) -> float:
    return float(statistics.median(samples["replay_us"]))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 16, 64, 1024])
    parser.add_argument(
        "--shapes",
        type=str,
        nargs="+",
        default=["4096x4096", "4096x12288", "3072x3072"],
    )
    parser.add_argument(
        "--ranks",
        type=int,
        nargs="+",
        choices=SUPPORTED_RANKS,
        default=[8, 16, 32, 64],
    )
    parser.add_argument(
        "--dtypes", choices=("bf16", "fp16"), nargs="+", default=["bf16"]
    )
    parser.add_argument("--num-slots", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--no-pdl", action="store_true")
    parser.add_argument("--out-of-place", action="store_true")
    parser.add_argument("--per-row-slots", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out")
    return parser


def _format_summary_table(payload: dict) -> str:
    if payload.get("dry_run"):
        return (
            f"dry-run shapes={payload['shapes']} ranks={payload['ranks']} "
            f"rows={payload['rows']} cold_l2={payload['cold_l2']}"
        )
    header = (
        f"{'shape':>12} {'R':>3} {'M':>5} {'dtype':>5} "
        f"{'fused_act(us)':>13} {'eager_act(us)':>13} {'act_x':>7} "
        f"{'fused_off(us)':>13} {'eager_off(us)':>13} {'off_x':>7}"
    )
    lines = [header, "-" * len(header)]
    for rec in payload.get("records", []):
        arms = rec["arms"]
        shape = f"{rec['in_features']}x{rec['out_features']}"
        lines.append(
            f"{shape:>12} {rec['rank']:>3} {rec['rows']:>5} {rec['dtype']:>5} "
            f"{arms['fused_active']['median_replay_us']:>13.2f} "
            f"{arms['eager_active']['median_replay_us']:>13.2f} "
            f"{rec['active_speedup_x']:>6.2f}x "
            f"{arms['fused_disabled']['median_replay_us']:>13.2f} "
            f"{arms['eager_disabled']['median_replay_us']:>13.2f} "
            f"{rec['disabled_speedup_x']:>6.2f}x"
        )
    return "\n".join(lines)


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
    if args.num_slots <= 0:
        raise ValueError("num_slots must be positive")
    parsed_shapes = [_parse_shape(spec) for spec in args.shapes]
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    if args.dry_run:
        result = {
            "dry_run": True,
            "rows": args.rows,
            "shapes": [f"{k}x{n}" for k, n in parsed_shapes],
            "ranks": args.ranks,
            "dtypes": args.dtypes,
            "num_slots": args.num_slots,
            "use_pdl": not args.no_pdl,
            "in_place": not args.out_of_place,
            "per_row_slots": args.per_row_slots,
            "cold_l2": args.cold_l2,
            "l2_flush_bytes": (args.l2_flush_bytes or _FALLBACK_L2_FLUSH_BYTES)
            if args.cold_l2
            else 0,
            "warmup": args.warmup,
            "iters": args.iters,
        }
        _write_json(args.json_out, result)
        print(_format_summary_table(result))
        return result

    require_sm120()
    device = torch.device("cuda", torch.cuda.current_device())
    l2_bytes = resolve_l2_flush_bytes(args.l2_flush_bytes) if args.cold_l2 else 0
    flush = make_l2_flush_fn(args.cold_l2, l2_bytes) if args.cold_l2 else None
    in_place = not args.out_of_place
    records = []

    for dtype_name in args.dtypes:
        dtype = dtype_map[dtype_name]
        for in_features, out_features in parsed_shapes:
            for rank in args.ranks:
                kernel = FusedLoraSlotEpilogueKernel(
                    in_features=in_features,
                    out_features=out_features,
                    rank=rank,
                    dtype=dtype,
                    use_pdl=not args.no_pdl,
                    device=device,
                )
                gen = torch.Generator(device="cpu").manual_seed(
                    2026 + in_features * 7 + out_features * 13 + rank * 31
                )
                lora_a = (
                    torch.randn(
                        (args.num_slots, rank, in_features),
                        dtype=torch.float32,
                        generator=gen,
                    )
                    * 0.05
                ).to(device=device, dtype=dtype)
                lora_b = (
                    torch.randn(
                        (args.num_slots, rank, out_features),
                        dtype=torch.float32,
                        generator=gen,
                    )
                    * 0.05
                ).to(device=device, dtype=dtype)

                for rows in args.rows:
                    base_orig = (
                        torch.randn(
                            (rows, out_features), dtype=torch.float32, generator=gen
                        )
                        * 0.5
                    ).to(device=device, dtype=dtype)
                    x = (
                        torch.randn(
                            (rows, in_features), dtype=torch.float32, generator=gen
                        )
                        * 0.5
                    ).to(device=device, dtype=dtype)
                    base_work = base_orig.clone()
                    out_buf = base_work if in_place else torch.empty_like(base_work)

                    if args.per_row_slots:
                        active_slots = (
                            torch.arange(rows, dtype=torch.int32, device=device)
                            % args.num_slots
                        )
                        active_scales = torch.full(
                            (rows,), 1.0, dtype=torch.float32, device=device
                        )
                        disabled_slots = torch.full(
                            (rows,), -1, dtype=torch.int32, device=device
                        )
                        disabled_scales = torch.zeros(
                            (rows,), dtype=torch.float32, device=device
                        )
                    else:
                        active_slots = torch.tensor(
                            [0], dtype=torch.int32, device=device
                        )
                        active_scales = torch.tensor(
                            [1.0], dtype=torch.float32, device=device
                        )
                        disabled_slots = torch.tensor(
                            [-1], dtype=torch.int32, device=device
                        )
                        disabled_scales = torch.tensor(
                            [0.0], dtype=torch.float32, device=device
                        )

                    # Verify active & disabled parity before graph timing.
                    if args.verify:
                        base_work.copy_(base_orig)
                        got_active = kernel(
                            base_work,
                            x,
                            lora_a,
                            lora_b,
                            active_slots,
                            active_scales,
                            out=out_buf,
                        )
                        exp_active = fused_lora_slot_epilogue_reference(
                            base_orig,
                            x,
                            lora_a,
                            lora_b,
                            active_slots,
                            active_scales,
                        )
                        torch.testing.assert_close(
                            got_active, exp_active, rtol=3e-2, atol=3e-2
                        )
                        base_work.copy_(base_orig)
                        got_disabled = kernel(
                            base_work,
                            x,
                            lora_a,
                            lora_b,
                            disabled_slots,
                            disabled_scales,
                            out=out_buf,
                        )
                        assert torch.equal(got_disabled, base_orig)

                    def fused_active():
                        return kernel(
                            base_work,
                            x,
                            lora_a,
                            lora_b,
                            active_slots,
                            active_scales,
                            out=out_buf,
                        )

                    def fused_disabled():
                        return kernel(
                            base_work,
                            x,
                            lora_a,
                            lora_b,
                            disabled_slots,
                            disabled_scales,
                            out=out_buf,
                        )

                    def eager_active():
                        if args.per_row_slots:
                            return _unfused_dynamic_masked(
                                base_orig,
                                x,
                                lora_a,
                                lora_b,
                                active_slots,
                                active_scales,
                            )
                        return _unfused_active_broadcast(
                            base_orig, x, lora_a, lora_b, 0, active_scales
                        )

                    def eager_disabled():
                        return _unfused_dynamic_masked(
                            base_orig,
                            x,
                            lora_a,
                            lora_b,
                            disabled_slots,
                            disabled_scales,
                        )

                    # Pre-warm all arms and synchronize before CUDA graph capture.
                    if in_place:
                        base_work.copy_(base_orig)
                    fused_active()
                    if in_place:
                        base_work.copy_(base_orig)
                    fused_disabled()
                    eager_active()
                    eager_disabled()
                    torch.cuda.synchronize(device)

                    def _reset_before_flush() -> None:
                        base_work.copy_(base_orig)
                        if flush is not None:
                            flush()

                    arms = [
                        ("fused_active", fused_active),
                        ("eager_active", eager_active),
                        ("fused_disabled", fused_disabled),
                        ("eager_disabled", eager_disabled),
                    ]
                    timings = {}
                    for name, call in arms:
                        if in_place:
                            base_work.copy_(base_orig)
                        graph = capture_cuda_graph(call, warmup=args.warmup)
                        arm_eviction = (
                            _reset_before_flush
                            if (in_place and name == "fused_active")
                            else flush
                        )
                        try:
                            samples = bench_cuda_graph(
                                graph, replays=args.iters, l2_flush=arm_eviction
                            )
                        finally:
                            graph.reset()
                        timings[name] = {
                            "median_replay_us": _median(samples),
                            "replay_us": list(samples["replay_us"]),
                        }

                    active_speedup = (
                        timings["eager_active"]["median_replay_us"]
                        / timings["fused_active"]["median_replay_us"]
                    )
                    disabled_speedup = (
                        timings["eager_disabled"]["median_replay_us"]
                        / timings["fused_disabled"]["median_replay_us"]
                    )
                    records.append(
                        {
                            "rows": rows,
                            "in_features": in_features,
                            "out_features": out_features,
                            "rank": rank,
                            "dtype": dtype_name,
                            "in_place": in_place,
                            "per_row_slots": args.per_row_slots,
                            "active_speedup_x": active_speedup,
                            "disabled_speedup_x": disabled_speedup,
                            "arms": timings,
                        }
                    )

    result = {
        "dry_run": False,
        "device": str(device),
        "num_slots": args.num_slots,
        "use_pdl": not args.no_pdl,
        "in_place": in_place,
        "per_row_slots": args.per_row_slots,
        "cold_l2": args.cold_l2,
        "l2_flush_bytes": l2_bytes,
        "warmup": args.warmup,
        "iters": args.iters,
        "records": records,
    }
    _write_json(args.json_out, result)
    print(_format_summary_table(result))
    return result


if __name__ == "__main__":
    main()
