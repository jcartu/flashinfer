# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-Graph benchmark for single-launch Philox4x32-10 + open-(0, 1)
Box-Muller Gaussian noise generation vs an unfused multi-kernel PyTorch
Philox4x32-10 + Box-Muller baseline (plus an informational torch.Tensor.normal_
reference that does not accept device-resident per-sample int64 seeds).

Usage:
  python benchmarks/experimental/b12x/bench_fused_philox_box_muller_noise.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_philox_box_muller_noise.py --cache-mode cold --iters 100
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import statistics

import torch

from b12x.sequence._fused_philox_box_muller_noise import (
    FusedPhiloxBoxMullerNoiseKernel,
    MAX_STREAM_ID,
    PHILOX_M4x32_0,
    PHILOX_M4x32_1,
    PHILOX_ROUNDS,
    PHILOX_W32_0,
    PHILOX_W32_1,
    THREADS_PER_BLOCK,
    _INV_2POW32,
    _MAX_OPEN_U_F32,
    _TWO_PI,
    _mul_hilo_u32_i64,
    _validate_int,
    _validate_runtime_tensors,
    compile_fused_philox_box_muller_noise,
    compute_launch_grid,
    fused_philox_box_muller_noise,
    fused_philox_box_muller_noise_reference,
)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    shape: tuple[int, ...]
    dtype_name: str = "bf16"
    stream_id: int = 0

    @property
    def dtype(self) -> torch.dtype:
        return _DTYPE_MAP[self.dtype_name]

    @property
    def batch_size(self) -> int:
        return int(self.shape[0])

    @property
    def elements_per_batch(self) -> int:
        total = 1
        for dim in self.shape[1:]:
            total *= int(dim)
        return total

    @property
    def total_elements(self) -> int:
        return self.batch_size * self.elements_per_batch

    def fused_hbm_bytes(self) -> int:
        elem_bytes = 4 if self.dtype == torch.float32 else 2
        return self.batch_size * 8 + self.total_elements * elem_bytes


DEFAULT_CASES: tuple[BenchCase, ...] = (
    BenchCase("sd_1024x1024_b1_bf16", (1, 16, 128, 128), "bf16"),
    BenchCase("sd_1280x768_b1_bf16", (1, 16, 96, 160), "bf16"),
    BenchCase("qwen_image_1024x1024_b1_bf16", (1, 64, 64, 64), "bf16"),
    BenchCase("sd_2048x2048_b1_bf16", (1, 64, 128, 128), "bf16"),
    BenchCase("sd_1024x1024_b2_bf16", (2, 16, 128, 128), "bf16"),
    BenchCase("sd_1024x1024_b4_bf16", (4, 16, 128, 128), "bf16"),
    BenchCase("qwen_image_1024x1024_b2_bf16", (2, 64, 64, 64), "bf16"),
    BenchCase("sd_2048x2048_b4_bf16", (4, 64, 128, 128), "bf16"),
    BenchCase("sd_1024x1024_b1_fp16", (1, 16, 128, 128), "fp16"),
    BenchCase("sd_1024x1024_b1_fp32", (1, 16, 128, 128), "fp32"),
)


def _unfused_philox_box_muller_noise(
    *,
    seeds: torch.Tensor,
    out: torch.Tensor,
    stream_id: int = 0,
    quad_idx: torch.Tensor | None = None,
    c1_zero: torch.Tensor | None = None,
    c2_stream: torch.Tensor | None = None,
    c3_zero: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture-safe unfused multi-kernel PyTorch Philox4x32-10 + Box-Muller baseline.

    Works on both CPU and CUDA. Pre-pass ``quad_idx``, ``c1_zero``, ``c2_stream``,
    and ``c3_zero`` before CUDA-Graph capture so capture emits zero host-to-device
    copies or scalar tensor allocations.
    """
    sid = _validate_int("stream_id", stream_id, min_value=0, max_value=MAX_STREAM_ID)
    batch_size, elements_per_batch, batch_stride, _ = _validate_runtime_tensors(
        seeds=seeds, out=out, require_cuda=False
    )
    if batch_size == 0 or elements_per_batch == 0:
        return out

    quads_per_batch = (elements_per_batch + 3) // 4
    device = out.device

    if quad_idx is None:
        quad_idx = torch.arange(
            quads_per_batch, dtype=torch.int64, device=device
        ).unsqueeze(0)
    if c1_zero is None:
        c1_zero = torch.zeros((), dtype=torch.int64, device=device)
    if c2_stream is None:
        c2_stream = torch.full((), sid, dtype=torch.int64, device=device)
    if c3_zero is None:
        c3_zero = torch.zeros((), dtype=torch.int64, device=device)

    mask32 = 0xFFFFFFFF
    x0 = quad_idx.expand(batch_size, quads_per_batch) & mask32
    x1 = c1_zero.expand(batch_size, quads_per_batch)
    x2 = c2_stream.expand(batch_size, quads_per_batch)
    x3 = c3_zero.expand(batch_size, quads_per_batch)

    rk0 = (seeds & mask32).unsqueeze(1)
    rk1 = ((seeds >> 32) & mask32).unsqueeze(1)

    for _ in range(PHILOX_ROUNDS):
        hi0, lo0 = _mul_hilo_u32_i64(PHILOX_M4x32_0, x0)
        hi1, lo1 = _mul_hilo_u32_i64(PHILOX_M4x32_1, x2)
        next_x0 = (hi1 ^ x1 ^ rk0) & mask32
        next_x1 = lo1
        next_x2 = (hi0 ^ x3 ^ rk1) & mask32
        next_x3 = lo0
        x0, x1, x2, x3 = next_x0, next_x1, next_x2, next_x3
        rk0 = (rk0 + PHILOX_W32_0) & mask32
        rk1 = (rk1 + PHILOX_W32_1) & mask32

    def midpoint(r):
        value = (r & 0xFFFF0000).float() + ((r & 0xFFFF).float() + 0.5)
        return torch.clamp(value * _INV_2POW32, max=_MAX_OPEN_U_F32)

    u0, u1, u2, u3 = map(midpoint, (x0, x1, x2, x3))

    rad0 = torch.sqrt(torch.clamp(-2.0 * torch.log(u0), min=0.0))
    theta0 = _TWO_PI * u1
    z0 = rad0 * torch.cos(theta0)
    z1 = rad0 * torch.sin(theta0)

    rad2 = torch.sqrt(torch.clamp(-2.0 * torch.log(u2), min=0.0))
    theta2 = _TWO_PI * u3
    z2 = rad2 * torch.cos(theta2)
    z3 = rad2 * torch.sin(theta2)

    trimmed = torch.stack((z0, z1, z2, z3), dim=-1).reshape(
        batch_size, quads_per_batch * 4
    )[:, :elements_per_batch]

    # Zero-copy 2D batch-strided view preserves trailing sentinel columns if out is sliced.
    out_2d = out.as_strided((batch_size, elements_per_batch), (batch_stride, 1))
    out_2d.copy_(trimmed.to(out.dtype))
    return out


def _write_json_report(json_out: str | None, payload: dict[str, object]) -> None:
    if json_out is None:
        return
    path = Path(json_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _resolve_repeats_per_graph(cache_mode: str, repeats_per_graph: int) -> int:
    """Resolve per-graph launch count (auto: 1 for cold-L2, 16 for warm-L2)."""
    if repeats_per_graph < 0:
        raise ValueError(f"repeats_per_graph must be >= 0, got {repeats_per_graph}")
    if repeats_per_graph > 0:
        return int(repeats_per_graph)
    return 1 if cache_mode == "cold" else 16


def _time_cuda_graph_single_replay(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush: Callable[[], None] | None,
    repeats_per_graph: int = 1,
) -> list[float]:
    """Capture ``repeats_per_graph`` launches of ``fn`` in a CUDA Graph and time per-launch us."""
    if repeats_per_graph <= 0:
        raise ValueError(f"repeats_per_graph must be > 0, got {repeats_per_graph}")
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(max(1, warmup)):
            fn()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(repeats_per_graph):
                fn()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()

        samples_us: list[float] = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            for _ in range(iters):
                if l2_flush is not None:
                    l2_flush()
                start.record(stream)
                graph.replay()
                end.record(stream)
                end.synchronize()
                samples_us.append(
                    float(start.elapsed_time(end)) * 1000.0 / float(repeats_per_graph)
                )
        return samples_us
    finally:
        graph.reset()


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    fast_math: bool,
    cache_mode: str,
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
    repeats_per_graph: int = 0,
    json_out: str | None = None,
) -> dict[str, object]:
    """Validate kernel geometry, launch grids, and CPU reference without GPU queries."""
    resolved_repeats = _resolve_repeats_per_graph(cache_mode, repeats_per_graph)
    header = (
        f"{'case':<30} {'shape':<18} {'dtype':<5} "
        f"{'grid_x':>6} {'grid_y':>6} {'hbm_MB':>8}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, object]] = []
    for case in cases:
        FusedPhiloxBoxMullerNoiseKernel(
            out_dtype=case.dtype,
            fast_math=fast_math,
            use_pdl=True,
        )
        grid_x, grid_y = compute_launch_grid(
            batch_size=case.batch_size,
            elements_per_batch=case.elements_per_batch,
            out_dtype=case.dtype,
        )
        hbm_bytes = case.fused_hbm_bytes()
        print(
            f"{case.name:<30} {str(case.shape):<18} {case.dtype_name:<5} "
            f"{grid_x:>6} {grid_y:>6} {hbm_bytes / (1024.0 * 1024.0):>8.2f} [OK]"
        )
        rows.append(
            {
                "name": case.name,
                "shape": list(case.shape),
                "dtype": case.dtype_name,
                "stream_id": case.stream_id,
                "grid_x": grid_x,
                "grid_y": grid_y,
                "threads_per_block": THREADS_PER_BLOCK,
                "fused_hbm_bytes": hbm_bytes,
            }
        )

    # Pure-CPU smoke verifying unfused baseline matches reference on batched odd tail.
    smoke_seeds = torch.tensor([-1, 0, 0x123456789ABCDEF], dtype=torch.int64)
    smoke_out = torch.empty((3, 13), dtype=torch.float32)
    _unfused_philox_box_muller_noise(seeds=smoke_seeds, out=smoke_out, stream_id=7)
    smoke_ref = fused_philox_box_muller_noise_reference(
        seeds=smoke_seeds, shape=(3, 13), dtype=torch.float32, stream_id=7
    )
    torch.testing.assert_close(smoke_out, smoke_ref, atol=0.0, rtol=0.0)

    report: dict[str, object] = {
        "mode": "dry-run",
        "fast_math": fast_math,
        "cache_mode": cache_mode,
        "l2_flush_bytes": l2_flush_bytes if l2_flush_bytes > 0 else None,
        "warmup": warmup,
        "iters": iters,
        "repeats_per_graph": resolved_repeats,
        "cases": rows,
    }
    _write_json_report(json_out, report)
    return report


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    fast_math: bool,
    cache_mode: str,
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
    repeats_per_graph: int = 0,
    verify: bool,
    json_out: str | None = None,
) -> dict[str, object]:
    """Run SM120 CUDA-Graph benchmark with explicit L2 cache control."""
    from b12x.preparation import PreparationSession
    from benchmarks.experimental.b12x.common import (
        make_l2_flush_fn,
        require_sm120,
        resolve_l2_flush_bytes,
    )

    require_sm120()
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_repeats = _resolve_repeats_per_graph(cache_mode, repeats_per_graph)
    resolved_l2_bytes = (
        resolve_l2_flush_bytes(l2_flush_bytes) if cache_mode == "cold" else 0
    )
    l2_flush = make_l2_flush_fn(cache_mode == "cold", resolved_l2_bytes)

    # Pre-allocate buffers, warm unfused baselines, and pre-compile all fused kernels
    # strictly BEFORE entering PreparationSession(..., reclaim_programs=False) / freeze().
    prepared_cases: list[dict[str, object]] = []
    seen_dtypes: set[torch.dtype] = set()
    for idx, case in enumerate(cases):
        if case.dtype not in seen_dtypes:
            seen_dtypes.add(case.dtype)
            for use_pdl in (False, True):
                compile_fused_philox_box_muller_noise(
                    out_dtype=case.dtype,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    device=device,
                )
        seeds = torch.tensor(
            [0x123456789ABCDEF + idx * 97 + b * 1009 for b in range(case.batch_size)],
            dtype=torch.int64,
            device=device,
        )
        out_fused = torch.empty(case.shape, dtype=case.dtype, device=device)
        out_fused_pdl = torch.empty(case.shape, dtype=case.dtype, device=device)
        out_unfused = torch.empty(case.shape, dtype=case.dtype, device=device)
        out_randn = torch.empty(case.shape, dtype=case.dtype, device=device)

        quads_per_batch = (case.elements_per_batch + 3) // 4
        quad_idx = torch.arange(
            quads_per_batch, dtype=torch.int64, device=device
        ).unsqueeze(0)
        c1_zero = torch.zeros((), dtype=torch.int64, device=device)
        c2_stream = torch.full((), case.stream_id, dtype=torch.int64, device=device)
        c3_zero = torch.zeros((), dtype=torch.int64, device=device)

        # Warm standalone unfused and informational baselines before freeze().
        _unfused_philox_box_muller_noise(
            seeds=seeds,
            out=out_unfused,
            stream_id=case.stream_id,
            quad_idx=quad_idx,
            c1_zero=c1_zero,
            c2_stream=c2_stream,
            c3_zero=c3_zero,
        )
        out_randn.normal_()
        prepared_cases.append(
            {
                "case": case,
                "seeds": seeds,
                "out_fused": out_fused,
                "out_fused_pdl": out_fused_pdl,
                "out_unfused": out_unfused,
                "out_randn": out_randn,
                "quad_idx": quad_idx,
                "c1_zero": c1_zero,
                "c2_stream": c2_stream,
                "c3_zero": c3_zero,
            }
        )
    torch.cuda.synchronize(device)

    print(
        f"Mode: gpu | cache_mode={cache_mode} | l2_flush_bytes={resolved_l2_bytes} | "
        f"repeats_per_graph={resolved_repeats} | fast_math={fast_math} | "
        f"warmup={warmup} | iters={iters}"
    )
    print(
        "Note: unfused_us = capture-safe PyTorch Philox4x32-10 + Box-Muller baseline "
        "on device int64 seeds; randn_us = informational torch.Tensor.normal_() "
        "(does not accept device-resident per-sample int64 seeds)."
    )
    header = (
        f"{'case':<30} {'fused_us':>9} {'pdl_us':>8} {'unfused_us':>11} "
        f"{'vs_unfused':>10} {'randn_us':>9} {'fused_GB/s':>11}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    with PreparationSession(
        device=device,
        autotune=False,
        compile_workers=0,
        reclaim_programs=False,
    ) as session:
        session.freeze()
        for entry in prepared_cases:
            case: BenchCase = entry["case"]  # type: ignore[assignment]
            seeds: torch.Tensor = entry["seeds"]  # type: ignore[assignment]
            out_fused: torch.Tensor = entry["out_fused"]  # type: ignore[assignment]
            out_fused_pdl: torch.Tensor = entry["out_fused_pdl"]  # type: ignore[assignment]
            out_unfused: torch.Tensor = entry["out_unfused"]  # type: ignore[assignment]
            out_randn: torch.Tensor = entry["out_randn"]  # type: ignore[assignment]
            quad_idx: torch.Tensor = entry["quad_idx"]  # type: ignore[assignment]
            c1_zero: torch.Tensor = entry["c1_zero"]  # type: ignore[assignment]
            c2_stream: torch.Tensor = entry["c2_stream"]  # type: ignore[assignment]
            c3_zero: torch.Tensor = entry["c3_zero"]  # type: ignore[assignment]

            def _run_fused() -> None:
                fused_philox_box_muller_noise(
                    seeds=seeds,
                    out=out_fused,
                    stream_id=case.stream_id,
                    fast_math=fast_math,
                    use_pdl=False,
                )

            def _run_fused_pdl() -> None:
                fused_philox_box_muller_noise(
                    seeds=seeds,
                    out=out_fused_pdl,
                    stream_id=case.stream_id,
                    fast_math=fast_math,
                    use_pdl=True,
                )

            def _run_unfused() -> None:
                _unfused_philox_box_muller_noise(
                    seeds=seeds,
                    out=out_unfused,
                    stream_id=case.stream_id,
                    quad_idx=quad_idx,
                    c1_zero=c1_zero,
                    c2_stream=c2_stream,
                    c3_zero=c3_zero,
                )

            def _run_randn() -> None:
                out_randn.normal_()

            # Always execute at least one correctness launch even when --warmup 0.
            max_abs_err = 0.0
            if verify:
                _run_fused()
                _run_fused_pdl()
                _run_unfused()
                torch.cuda.synchronize(device)
                atol = 1e-4 if case.dtype == torch.float32 else 2e-2
                rtol = 1e-4 if case.dtype == torch.float32 else 2e-2
                torch.testing.assert_close(
                    out_fused.float(), out_unfused.float(), atol=atol, rtol=rtol
                )
                torch.testing.assert_close(
                    out_fused_pdl.float(), out_unfused.float(), atol=atol, rtol=rtol
                )
                max_abs_err = float(
                    (out_fused.float() - out_unfused.float()).abs().max().item()
                )

            fused_samples = _time_cuda_graph_single_replay(
                _run_fused,
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
                repeats_per_graph=resolved_repeats,
            )
            pdl_samples = _time_cuda_graph_single_replay(
                _run_fused_pdl,
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
                repeats_per_graph=resolved_repeats,
            )
            unfused_samples = _time_cuda_graph_single_replay(
                _run_unfused,
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
                repeats_per_graph=1,
            )
            randn_samples = _time_cuda_graph_single_replay(
                _run_randn,
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
                repeats_per_graph=resolved_repeats,
            )

            fused_us = statistics.median(fused_samples)
            pdl_us = statistics.median(pdl_samples)
            unfused_us = statistics.median(unfused_samples)
            randn_us = statistics.median(randn_samples)
            speedup = unfused_us / fused_us if fused_us > 0 else 0.0
            bw_gbs = (
                case.fused_hbm_bytes() / (fused_us * 1e-6) / 1e9
                if fused_us > 0
                else 0.0
            )
            print(
                f"{case.name:<30} {fused_us:>9.2f} {pdl_us:>8.2f} "
                f"{unfused_us:>11.2f} {speedup:>9.2f}x {randn_us:>9.2f} {bw_gbs:>11.1f}"
            )
            grid_x, grid_y = compute_launch_grid(
                batch_size=case.batch_size,
                elements_per_batch=case.elements_per_batch,
                out_dtype=case.dtype,
            )
            results.append(
                {
                    "name": case.name,
                    "shape": list(case.shape),
                    "dtype": case.dtype_name,
                    "stream_id": case.stream_id,
                    "grid_x": grid_x,
                    "grid_y": grid_y,
                    "fused_hbm_bytes": case.fused_hbm_bytes(),
                    "fused_us": fused_us,
                    "fused_pdl_us": pdl_us,
                    "unfused_us": unfused_us,
                    "torch_randn_us": randn_us,
                    "speedup_vs_unfused": speedup,
                    "fused_gb_s": bw_gbs,
                    "max_abs_err": max_abs_err,
                }
            )

    report: dict[str, object] = {
        "mode": "gpu",
        "device": str(device),
        "fast_math": fast_math,
        "cache_mode": cache_mode,
        "l2_flush_bytes": resolved_l2_bytes,
        "warmup": warmup,
        "iters": iters,
        "repeats_per_graph": resolved_repeats,
        "cases": results,
    }
    _write_json_report(json_out, report)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SM120 benchmark for FusedPhiloxBoxMullerNoiseKernel"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry, launch grids, and CPU smoke without GPU queries",
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        default=False,
        help="Enable CuTe fastmath for log/sqrt/sincos (default: False)",
    )
    parser.add_argument(
        "--cache-mode",
        choices=("cold", "warm"),
        default="cold",
        help="L2 cache mode: cold flushes L2 before each replay, warm skips flush",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Explicit L2 eviction buffer size in bytes (0 = auto on GPU)",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--repeats-per-graph",
        type=int,
        default=0,
        help="Launches captured per CUDA graph replay (0 = auto: 1 for cold, 16 for warm)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip numerical parity verification before timing",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write JSON benchmark report (creates parent dirs)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    if args.warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {args.warmup}")
    if args.iters <= 0:
        raise ValueError(f"iters must be > 0, got {args.iters}")
    if args.l2_flush_bytes < 0:
        raise ValueError(f"l2_flush_bytes must be >= 0, got {args.l2_flush_bytes}")
    if args.repeats_per_graph < 0:
        raise ValueError(
            f"repeats_per_graph must be >= 0, got {args.repeats_per_graph}"
        )
    if args.dry_run:
        return run_dry_run(
            DEFAULT_CASES,
            fast_math=bool(args.fast_math),
            cache_mode=args.cache_mode,
            l2_flush_bytes=int(args.l2_flush_bytes),
            warmup=int(args.warmup),
            iters=int(args.iters),
            repeats_per_graph=int(args.repeats_per_graph),
            json_out=args.json_out,
        )
    return run_gpu_benchmark(
        DEFAULT_CASES,
        fast_math=bool(args.fast_math),
        cache_mode=args.cache_mode,
        l2_flush_bytes=int(args.l2_flush_bytes),
        warmup=int(args.warmup),
        iters=int(args.iters),
        repeats_per_graph=int(args.repeats_per_graph),
        verify=not args.no_verify,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
