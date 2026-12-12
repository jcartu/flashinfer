# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark for single-launch fused GroupNorm(G=32) + SiLU vs unfused PyTorch.

Targets Flux and Z-Image VAE decoder bottleneck shapes (128/256/512 channels at
128x128 through 1024x1024), measuring single-CTA (cluster_size=1), 4-CTA DSMEM
cluster (cluster_size=4), and PDL-enabled variants against unfused PyTorch
``F.group_norm`` + ``F.silu`` (+ optional residual add) via CUDA Graph replay.

Usage:
  python benchmarks/experimental/b12x/bench_fused_group_norm_silu.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_group_norm_silu.py --cold-l2 --json-out out/gn.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.norm._fused_group_norm_silu import (
    DEFAULT_EPS,
    DEFAULT_NUM_GROUPS,
    FusedGroupNormSiluKernel,
    compile_fused_group_norm_silu,
    fused_group_norm_silu,
    fused_group_norm_silu_reference,
    select_vec_width,
)
from benchmarks.experimental.b12x.common import (
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)

_FALLBACK_DRY_RUN_L2_FLUSH_BYTES = 128 << 20
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    batch_size: int
    channels: int
    height: int
    width: int
    num_groups: int = DEFAULT_NUM_GROUPS
    dtype: str = "bfloat16"
    apply_silu: bool = True
    has_residual: bool = False
    has_residual_out: bool = False
    eps: float = DEFAULT_EPS

    def elem_bytes(self) -> int:
        return 4 if self.dtype == "float32" else 2

    def tensor_bytes(self) -> int:
        return (
            self.batch_size
            * self.channels
            * self.height
            * self.width
            * self.elem_bytes()
        )

    def fused_hbm_bytes(self) -> int:
        """Minimum logical bytes transferred (read inputs once + write outputs once)."""
        tb = self.tensor_bytes()
        reads = 2 if self.has_residual else 1
        writes = 2 if self.has_residual_out else 1
        param_bytes = 2 * self.channels * self.elem_bytes()
        return (reads + writes) * tb + param_bytes

    def unfused_hbm_bytes(self) -> int:
        """Logical bytes for separate residual add + GroupNorm + SiLU kernels."""
        tb = self.tensor_bytes()
        total = 0
        if self.has_residual:
            total += 3 * tb  # read x, read residual, write h
        total += 2 * tb  # GroupNorm: read h, write gn
        if self.apply_silu:
            total += 2 * tb  # SiLU: read gn, write out
        return total + 2 * self.channels * self.elem_bytes()


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Flux & Z-Image VAE decoder canonical stages (B=1, G=32, BF16)
    BenchCase("vae_512ch_128x128_bf16", 1, 512, 128, 128),
    BenchCase("vae_512ch_256x256_bf16", 1, 512, 256, 256),
    BenchCase("vae_256ch_512x512_bf16", 1, 256, 512, 512),
    BenchCase("vae_128ch_1024x1024_bf16", 1, 128, 1024, 1024),
    # Residual-fused VAE ResNet block boundary stages
    BenchCase(
        "vae_256ch_512x512_res_bf16",
        1,
        256,
        512,
        512,
        has_residual=True,
        has_residual_out=True,
    ),
    BenchCase(
        "vae_128ch_1024x1024_res_bf16",
        1,
        128,
        1024,
        1024,
        has_residual=True,
        has_residual_out=True,
    ),
    # Dtype, activation, and batch variants on the #1 bottleneck resolution
    BenchCase("vae_128ch_1024x1024_fp16", 1, 128, 1024, 1024, dtype="float16"),
    BenchCase("vae_128ch_1024x1024_fp32", 1, 128, 1024, 1024, dtype="float32"),
    BenchCase(
        "vae_128ch_1024x1024_nosilu_bf16",
        1,
        128,
        1024,
        1024,
        apply_silu=False,
    ),
    BenchCase("vae_b2_128ch_1024x1024_bf16", 2, 128, 1024, 1024),
)


def _unfused_group_norm_silu(
    x: torch.Tensor,
    *,
    num_groups: int,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    eps: float,
    apply_silu: bool,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unfused eager PyTorch baseline (separate residual add, GroupNorm, and SiLU)."""
    if residual is not None:
        if residual_out is not None:
            torch.add(x, residual, out=residual_out)
            inp = residual_out
        else:
            inp = x + residual
    else:
        inp = x
    gn = F.group_norm(inp, num_groups, weight, bias, eps=eps)
    result = F.silu(gn) if apply_silu else gn
    if out is not None:
        out.copy_(result)
        return out
    return result


def _summarize_us(samples_us: list[float]) -> dict[str, float]:
    ordered = sorted(samples_us)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "median_us": float(statistics.median(ordered)),
        "mean_us": float(statistics.fmean(ordered)),
        "min_us": float(ordered[0]),
        "p95_us": float(ordered[p95_idx]),
    }


def _time_cuda_graph(
    fn,
    *,
    warmup: int,
    iters: int,
    device: torch.device,
    l2_flush=None,
) -> dict[str, float]:
    """Capture ``fn`` in one CUDA Graph and record per-replay GPU event timings."""
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            fn()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        with torch.cuda.stream(stream):
            for idx in range(iters):
                if l2_flush is not None:
                    l2_flush()
                starts[idx].record(stream)
                graph.replay()
                ends[idx].record(stream)
        stream.synchronize()
        samples_us = [
            float(start.elapsed_time(end)) * 1000.0
            for start, end in zip(starts, ends, strict=True)
        ]
        return _summarize_us(samples_us)
    finally:
        graph.reset()


def _write_json(path: Path | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _dry_run_l2_flush_bytes(cold_l2: bool, bytes_hint: int) -> int:
    if not cold_l2:
        return 0
    # An explicit size avoids probing a device during CPU-only geometry checks.
    return resolve_l2_flush_bytes(bytes_hint or _FALLBACK_DRY_RUN_L2_FLUSH_BYTES)


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes_hint: int,
    json_out: Path | None,
) -> dict[str, object]:
    """Validate case configs, kernel construction, and CPU baseline parity without CUDA."""
    header = (
        f"{'case':<32} {'shape':<18} {'dtype':<9} {'vw':>2} "
        f"{'fused_MB':>9} {'unfused_MB':>10}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, object]] = []
    for case in cases:
        vw = select_vec_width(case.dtype, case.height * case.width)
        for cluster_size in (1, 4):
            FusedGroupNormSiluKernel(
                dtype=case.dtype,
                param_dtype=case.dtype,
                has_weight=True,
                has_bias=True,
                has_residual=case.has_residual,
                has_residual_out=case.has_residual_out,
                apply_silu=case.apply_silu,
                vec_width=vw,
                cluster_size=cluster_size,
                use_pdl=(cluster_size == 4),
                fast_math=fast_math,
            )
        shape_str = f"{case.batch_size}x{case.channels}x{case.height}x{case.width}"
        fused_mb = case.fused_hbm_bytes() / (1024.0 * 1024.0)
        unfused_mb = case.unfused_hbm_bytes() / (1024.0 * 1024.0)
        print(
            f"{case.name:<32} {shape_str:<18} {case.dtype:<9} {vw:>2} "
            f"{fused_mb:>9.2f} {unfused_mb:>10.2f} [OK]"
        )
        rows.append(
            {
                **asdict(case),
                "vec_width": vw,
                "fused_hbm_bytes": case.fused_hbm_bytes(),
                "unfused_hbm_bytes": case.unfused_hbm_bytes(),
                "status": "dry_run_ok",
            }
        )

    # CPU smoke check verifying benchmark unfused baseline matches FP32 reference.
    gen = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.randn((1, 128, 8, 8), dtype=torch.float32, generator=gen)
    res = torch.randn((1, 128, 8, 8), dtype=torch.float32, generator=gen)
    w = torch.randn((128,), dtype=torch.float32, generator=gen)
    b = torch.randn((128,), dtype=torch.float32, generator=gen)
    out_buf = torch.empty_like(x)
    res_buf = torch.empty_like(x)
    unfused = _unfused_group_norm_silu(
        x,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=w,
        bias=b,
        residual=res,
        eps=DEFAULT_EPS,
        apply_silu=True,
        out=out_buf,
        residual_out=res_buf,
    )
    ref_out, ref_res = fused_group_norm_silu_reference(
        x,
        num_groups=DEFAULT_NUM_GROUPS,
        weight=w,
        bias=b,
        residual=res,
        eps=DEFAULT_EPS,
        apply_silu=True,
        return_residual=True,
    )
    torch.testing.assert_close(unfused, ref_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(res_buf, ref_res, atol=0.0, rtol=0.0)

    resolved_l2 = _dry_run_l2_flush_bytes(cold_l2, l2_flush_bytes_hint)
    payload: dict[str, object] = {
        "benchmark": "fused_group_norm_silu",
        "dry_run": True,
        "fast_math": fast_math,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2,
        "cases": rows,
    }
    _write_json(json_out, payload)
    return payload


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    verify: bool,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes_hint: int,
    json_out: Path | None,
) -> dict[str, object]:
    """Run CUDA Graph latency/bandwidth benchmark on SM120 hardware."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required when --dry-run is not set")
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes_hint) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2) if cold_l2 else None
    if l2_flush is not None:
        l2_flush()
        torch.cuda.synchronize(device)

    header = (
        f"{'case':<32} {'c1_us':>8} {'c4_us':>8} {'c4_pdl':>8} "
        f"{'torch_us':>9} {'vs_torch':>8} {'c4_GB/s':>9}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    for case in cases:
        dtype = _DTYPE_MAP[case.dtype]
        gen = torch.Generator(device="cpu").manual_seed(
            404 + case.channels + case.height
        )
        shape = (case.batch_size, case.channels, case.height, case.width)
        x = torch.randn(shape, dtype=torch.float32, generator=gen).to(
            device=device, dtype=dtype
        )
        residual = (
            torch.randn(shape, dtype=torch.float32, generator=gen).to(
                device=device, dtype=dtype
            )
            if case.has_residual
            else None
        )
        weight = (
            torch.ones((case.channels,), dtype=torch.float32)
            + 0.1 * torch.randn((case.channels,), dtype=torch.float32, generator=gen)
        ).to(device=device, dtype=dtype)
        bias = (
            0.05 * torch.randn((case.channels,), dtype=torch.float32, generator=gen)
        ).to(device=device, dtype=dtype)
        out = torch.empty_like(x)
        residual_out = torch.empty_like(x) if case.has_residual_out else None
        res_unfused = torch.empty_like(x) if case.has_residual_out else None

        active_ptrs = [int(x.data_ptr()), int(out.data_ptr())]
        if residual is not None:
            active_ptrs.append(int(residual.data_ptr()))
        if residual_out is not None:
            active_ptrs.append(int(residual_out.data_ptr()))
        vw = select_vec_width(case.dtype, case.height * case.width, tuple(active_ptrs))

        # Pre-compile all fused variants and warm unfused PyTorch strictly before
        # freezing kernel resolution and entering CUDA Graph capture.
        for cs, pdl in ((1, False), (4, False), (4, True)):
            compile_fused_group_norm_silu(
                dtype=case.dtype,
                param_dtype=case.dtype,
                has_weight=True,
                has_bias=True,
                has_residual=case.has_residual,
                has_residual_out=case.has_residual_out,
                apply_silu=case.apply_silu,
                vec_width=vw,
                cluster_size=cs,
                use_pdl=pdl,
                fast_math=fast_math,
                device=device,
            )

        out_unfused = _unfused_group_norm_silu(
            x,
            num_groups=case.num_groups,
            weight=weight,
            bias=bias,
            residual=residual,
            eps=case.eps,
            apply_silu=case.apply_silu,
            out=None,
            residual_out=res_unfused,
        )
        torch.cuda.synchronize(device)

        if verify:
            ref = fused_group_norm_silu_reference(
                x,
                num_groups=case.num_groups,
                weight=weight,
                bias=bias,
                residual=residual,
                eps=case.eps,
                apply_silu=case.apply_silu,
                return_residual=case.has_residual_out,
            )
            if case.has_residual_out:
                ref_out, ref_res = ref
            else:
                ref_out, ref_res = ref, None
            atol, rtol = (
                (2e-2, 2e-2)
                if dtype == torch.bfloat16
                else ((5e-3, 5e-3) if dtype == torch.float16 else (1e-4, 1e-4))
            )
            for cs, pdl in ((1, False), (4, False), (4, True)):
                fused_group_norm_silu(
                    x,
                    num_groups=case.num_groups,
                    weight=weight,
                    bias=bias,
                    residual=residual,
                    out=out,
                    residual_out=residual_out,
                    eps=case.eps,
                    apply_silu=case.apply_silu,
                    cluster_size=cs,
                    use_pdl=pdl,
                    fast_math=fast_math,
                )
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out, ref_out, atol=atol, rtol=rtol)
                if ref_res is not None and residual_out is not None:
                    torch.testing.assert_close(
                        residual_out, ref_res, atol=atol, rtol=rtol
                    )

        def _make_fused_fn(cs: int, pdl: bool):
            def _run() -> None:
                fused_group_norm_silu(
                    x,
                    num_groups=case.num_groups,
                    weight=weight,
                    bias=bias,
                    residual=residual,
                    out=out,
                    residual_out=residual_out,
                    eps=case.eps,
                    apply_silu=case.apply_silu,
                    cluster_size=cs,
                    use_pdl=pdl,
                    fast_math=fast_math,
                )

            return _run

        def _run_unfused() -> None:
            _unfused_group_norm_silu(
                x,
                num_groups=case.num_groups,
                weight=weight,
                bias=bias,
                residual=residual,
                eps=case.eps,
                apply_silu=case.apply_silu,
                out=None,
                residual_out=res_unfused,
            )

        with kernel_resolution_guard("bench_fused_group_norm_silu"):
            c1_stats = _time_cuda_graph(
                _make_fused_fn(1, False),
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
            )
            c4_stats = _time_cuda_graph(
                _make_fused_fn(4, False),
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
            )
            pdl_stats = _time_cuda_graph(
                _make_fused_fn(4, True),
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
            )
            unfused_stats = _time_cuda_graph(
                _run_unfused,
                warmup=warmup,
                iters=iters,
                device=device,
                l2_flush=l2_flush,
            )

        c4_med = c4_stats["median_us"]
        unfused_med = unfused_stats["median_us"]
        speedup = unfused_med / c4_med
        eff_gb_s = (case.fused_hbm_bytes() / (c4_med * 1e-6)) / 1e9
        print(
            f"{case.name:<32} {c1_stats['median_us']:>8.1f} {c4_med:>8.1f} "
            f"{pdl_stats['median_us']:>8.1f} {unfused_med:>9.1f} "
            f"{speedup:>7.2f}x {eff_gb_s:>9.1f}"
        )
        results.append(
            {
                **asdict(case),
                "vec_width": vw,
                "fused_hbm_bytes": case.fused_hbm_bytes(),
                "unfused_hbm_bytes": case.unfused_hbm_bytes(),
                "fused_c1": c1_stats,
                "fused_c4": c4_stats,
                "fused_c4_pdl": pdl_stats,
                "unfused_torch": unfused_stats,
                "speedup_c4_vs_torch": speedup,
                "c4_effective_gb_s": eff_gb_s,
            }
        )

    payload: dict[str, object] = {
        "benchmark": "fused_group_norm_silu",
        "dry_run": False,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "fast_math": fast_math,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2,
        "warmup": warmup,
        "iters": iters,
        "cases": results,
    }
    _write_json(json_out, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry and CPU baseline without CUDA",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--fast-math", action="store_true", default=False)
    parser.add_argument("--cold-l2", action="store_true", default=False)
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Substring filter on case name",
    )
    parser.add_argument(
        "--json-out",
        "--output",
        dest="json_out",
        type=Path,
        default=None,
        help="Optional output JSON report path (parent directories created)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if not cases:
        raise SystemExit(f"No benchmark cases matched --filter={args.filter!r}")
    if args.dry_run:
        return run_dry_run(
            cases,
            fast_math=bool(args.fast_math),
            cold_l2=bool(args.cold_l2),
            l2_flush_bytes_hint=int(args.l2_flush_bytes),
            json_out=args.json_out,
        )
    return run_gpu_benchmark(
        cases,
        warmup=int(args.warmup),
        iters=int(args.iters),
        verify=not bool(args.no_verify),
        fast_math=bool(args.fast_math),
        cold_l2=bool(args.cold_l2),
        l2_flush_bytes_hint=int(args.l2_flush_bytes),
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
