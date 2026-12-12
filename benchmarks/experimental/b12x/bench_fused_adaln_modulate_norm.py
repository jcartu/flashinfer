# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-Graph benchmark for single-launch FusedAdaLnModulateNormKernel.

Compares ``b12x.norm._fused_adaln_modulate_norm`` (default and single-launch
SM120 PDL parity arm, without a preceding producer grid) against:
  - Native BF16 unfused PyTorch eager baseline (``F.layer_norm`` / ``F.rms_norm``
    in native BF16 + BF16 modulation + optional BF16 residual-gate epilogue,
    avoiding full-tensor FP32 materialization) across all DiT geometries.
  - In-repo ``b12x.norm.torch_rmsnorm`` + native BF16 PyTorch modulation and
    residual-gate epilogue on affine BF16 RMSNorm cases (prepared via
    ``PreparationSession`` with strict pre-freeze warming of all arms).

Usage:
  python benchmarks/experimental/b12x/bench_fused_adaln_modulate_norm.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_adaln_modulate_norm.py --dry-run --cold-l2 --json-out /tmp/adaln_dry.json
  python benchmarks/experimental/b12x/bench_fused_adaln_modulate_norm.py --cold-l2 --iters 100 --json-out /tmp/adaln_sm120.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from b12x.norm import torch_rmsnorm
from b12x.norm._fused_adaln_modulate_norm import (
    FusedAdaLnModulateNormKernel,
    compile_fused_adaln_modulate_norm,
    fused_adaln_modulate_norm,
)
from b12x.norm._fused_adaln_modulate_norm_reference import (
    fused_adaln_modulate_norm_reference,
)
from b12x.preparation import PreparationSession, PreparedCall
from benchmarks.experimental.b12x.common import (
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    batch_size: int
    seq_len: int
    hidden_size: int
    norm_type: str
    has_weight: bool = False
    has_scale: bool = True
    has_shift: bool = True
    has_residual_gate: bool = False
    gate_activation: str = "none"
    eps: float = 1e-6

    @property
    def num_tokens(self) -> int:
        return self.batch_size * self.seq_len

    def fused_hbm_bytes(self) -> int:
        """Minimum DRAM traffic for one single-launch fused pass (BF16 tensors)."""
        m, b, d = self.num_tokens, self.batch_size, self.hidden_size
        # Read x [M, D] BF16 + write out [M, D] BF16
        total = 2 * m * d * 2
        if self.has_weight:
            total += d * 2
        if self.has_scale:
            total += b * d * 2
        if self.has_shift:
            total += b * d * 2
        if self.has_residual_gate:
            # Read residual [M, D] BF16 + gate [B, D] BF16
            total += m * d * 2 + b * d * 2
        return total


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # FLUX (D=3072): LayerNorm(non-affine) + scale + shift
    BenchCase("flux_m256_d3072", 1, 256, 3072, "layernorm", False, True, True),
    BenchCase("flux_m1024_d3072", 1, 1024, 3072, "layernorm", False, True, True),
    BenchCase("flux_m4096_d3072", 1, 4096, 3072, "layernorm", False, True, True),
    BenchCase("flux_b2_m6144_d3072", 2, 3072, 3072, "layernorm", False, True, True),
    # Z-Image pre-norm (D=3840): affine RMSNorm + scale-only (shift=None)
    BenchCase("zimg_pre_m512_d3840", 1, 512, 3840, "rmsnorm", True, True, False),
    BenchCase("zimg_pre_m3840_d3840", 1, 3840, 3840, "rmsnorm", True, True, False),
    # Z-Image sandwiched post-norm (D=3840): affine RMSNorm + residual + tanh(gate)
    BenchCase(
        "zimg_post_m1024_d3840",
        1,
        1024,
        3840,
        "rmsnorm",
        True,
        False,
        False,
        True,
        "tanh",
        1e-5,
    ),
    BenchCase(
        "zimg_post_b2_m3840_d3840",
        2,
        1920,
        3840,
        "rmsnorm",
        True,
        False,
        False,
        True,
        "tanh",
        1e-5,
    ),
    # Qwen-Image (D=4096): LayerNorm(non-affine) + scale-only (shift=None)
    BenchCase("qwen_img_m512_d4096", 1, 512, 4096, "layernorm", False, True, False),
    BenchCase("qwen_img_m4096_d4096", 1, 4096, 4096, "layernorm", False, True, False),
    BenchCase(
        "qwen_img_b2_m6144_d4096", 2, 3072, 4096, "layernorm", False, True, False
    ),
    # DiT D=2560: full LayerNorm + scale + shift + linear residual gate
    BenchCase(
        "dit_m256_d2560_resgate",
        1,
        256,
        2560,
        "layernorm",
        False,
        True,
        True,
        True,
        "none",
    ),
    BenchCase(
        "dit_b2_m4096_d2560_resgate",
        2,
        2048,
        2560,
        "layernorm",
        False,
        True,
        True,
        True,
        "none",
    ),
)


def _summarize_samples_us(samples_us: list[float]) -> dict[str, float]:
    ordered = sorted(samples_us)
    n = len(ordered)
    p10 = ordered[min(n - 1, max(0, int(0.10 * (n - 1))))]
    p90 = ordered[min(n - 1, max(0, int(0.90 * (n - 1))))]
    return {
        "median_us": float(statistics.median(ordered)),
        "p10_us": float(p10),
        "p90_us": float(p90),
        "min_us": float(ordered[0]),
    }


def _time_captured_graph_us(
    graph: torch.cuda.CUDAGraph,
    *,
    stream: torch.cuda.Stream,
    warmup: int,
    iters: int,
    l2_flush,
) -> list[float]:
    """Time one replay per sample with CUDA events directly around graph.replay()."""
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            if l2_flush is not None:
                l2_flush()
            graph.replay()
    stream.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(stream):
        for i in range(iters):
            if l2_flush is not None:
                l2_flush()
            starts[i].record(stream)
            graph.replay()
            ends[i].record(stream)
    stream.synchronize()
    # Convert elapsed_time milliseconds to microseconds exactly once.
    return [
        float(s.elapsed_time(e)) * 1000.0 for s, e in zip(starts, ends, strict=True)
    ]


def _capture_graph(
    fn,
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
    warmup: int,
) -> torch.cuda.CUDAGraph:
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    return graph


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    cold_l2: bool,
    l2_flush_bytes_hint: int,
    fast_math: bool,
    json_out: Path | None,
) -> dict[str, object]:
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes_hint) if cold_l2 else 0
    header = (
        f"{'case':<26} {'B':>2} {'S':>4} {'M':>5} {'D':>5} {'norm':<10} "
        f"{'thr':>4} {'packs':>5} {'hbm_MB':>8}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, object]] = []
    for c in cases:
        k = FusedAdaLnModulateNormKernel(
            hidden_size=c.hidden_size,
            norm_type=c.norm_type,
            has_weight=c.has_weight,
            has_scale=c.has_scale,
            has_shift=c.has_shift,
            has_residual_gate=c.has_residual_gate,
            gate_activation=c.gate_activation,
            fast_math=fast_math,
            use_pdl=True,
        )
        hbm_bytes = c.fused_hbm_bytes()
        print(
            f"{c.name:<26} {c.batch_size:>2} {c.seq_len:>4} {c.num_tokens:>5} "
            f"{c.hidden_size:>5} {c.norm_type:<10} {k.threads:>4} {k.pack_items:>5} "
            f"{hbm_bytes / (1024.0 * 1024.0):>8.2f} [OK]"
        )
        rows.append(
            {
                **asdict(c),
                "num_tokens": c.num_tokens,
                "threads": k.threads,
                "pack_items": k.pack_items,
                "fused_hbm_bytes": hbm_bytes,
                "status": "dry_run_ok",
            }
        )

    # Lightweight CPU smoke of reference math on small shapes
    x_cpu = torch.randn((2, 4, 64), dtype=torch.bfloat16)
    sc_cpu = torch.randn((2, 64), dtype=torch.bfloat16) * 0.2
    ref_cpu = fused_adaln_modulate_norm_reference(
        x_cpu, norm_type="layernorm", scale=sc_cpu, shift=None, eps=1e-6
    )
    assert ref_cpu.shape == x_cpu.shape and torch.isfinite(ref_cpu).all()

    report: dict[str, object] = {
        "benchmark": "fused_adaln_modulate_norm",
        "dry_run": True,
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes": int(resolved_l2_bytes),
        "fast_math": bool(fast_math),
        "cases": rows,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


@torch.no_grad()
def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    verify: bool,
    cold_l2: bool,
    l2_flush_bytes_hint: int,
    fast_math: bool,
    json_out: Path | None,
) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required unless --dry-run is set")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes_hint) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, l2_flush_bytes_hint)

    print(
        f"GPU: {props.name} (SM{props.major}{props.minor}, {props.multi_processor_count} SMs) | "
        f"cold_l2={cold_l2} (l2_flush_bytes={resolved_l2_bytes}) | fast_math={fast_math} | "
        f"eff_rw_GB/s=ideal read+write bytes/s (Cold-L2 stores absorb into write-back L2)"
    )
    header = (
        f"{'case':<26} {'fused_us':>9} {'pdl_1x':>8} {'eager_us':>9} "
        f"{'vs_eager':>8} {'b12x_rms':>9} {'vs_rms':>7} {'eff_rw_GB/s':>11}"
    )
    print(header)
    print("-" * len(header))

    case_reports: list[dict[str, object]] = []
    stream = torch.cuda.Stream(device=device)

    for c in cases:
        gen = torch.Generator(device=device).manual_seed(
            202612 + c.num_tokens + c.hidden_size
        )
        x = torch.randn(
            (c.batch_size, c.seq_len, c.hidden_size),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        x_2d = x.view(c.num_tokens, c.hidden_size)
        weight = (
            torch.randn(
                (c.hidden_size,), dtype=torch.bfloat16, device=device, generator=gen
            )
            * 0.2
            + 1.0
            if c.has_weight
            else None
        )
        scale = (
            torch.randn(
                (c.batch_size, c.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * 0.2
            if c.has_scale
            else None
        )
        shift = (
            torch.randn(
                (c.batch_size, c.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * 0.2
            if c.has_shift
            else None
        )
        residual = (
            torch.randn(
                (c.batch_size, c.seq_len, c.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * 0.5
            if c.has_residual_gate
            else None
        )
        gate = (
            torch.randn(
                (c.batch_size, c.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * 0.3
            if c.has_residual_gate
            else None
        )
        out_fused = torch.empty_like(x)
        out_pdl = torch.empty_like(x)
        rmsnorm_tmp_2d = torch.empty_like(x_2d)

        # Pre-compute unsqueezed views outside CUDA Graph capture
        scale_3d = None if scale is None else scale.unsqueeze(1)
        shift_3d = None if shift is None else shift.unsqueeze(1)
        gate_3d = None if gate is None else gate.unsqueeze(1)

        def _run_fused(pdl: bool, dst: torch.Tensor) -> None:
            fused_adaln_modulate_norm(
                x,
                norm_type=c.norm_type,
                weight=weight,
                scale=scale,
                shift=shift,
                residual=residual,
                gate=gate,
                gate_activation=c.gate_activation,
                eps=c.eps,
                out=dst,
                fast_math=fast_math,
                use_pdl=pdl,
            )

        def _run_eager() -> torch.Tensor:
            if c.norm_type == "layernorm":
                y = F.layer_norm(
                    x,
                    (c.hidden_size,),
                    weight=weight,
                    eps=c.eps,
                )
            else:
                y = F.rms_norm(
                    x,
                    (c.hidden_size,),
                    weight=weight,
                    eps=c.eps,
                )
            if scale_3d is not None:
                y = y * (1.0 + scale_3d)
            if shift_3d is not None:
                y = y + shift_3d
            if residual is not None:
                assert gate_3d is not None
                g = torch.tanh(gate_3d) if c.gate_activation == "tanh" else gate_3d
                y = residual + g * y
            return y

        # Resolve every kernel before freezing the session for capture.
        for pdl in (False, True):
            compile_fused_adaln_modulate_norm(
                hidden_size=c.hidden_size,
                norm_type=c.norm_type,
                has_weight=c.has_weight,
                has_scale=c.has_scale,
                has_shift=c.has_shift,
                has_residual_gate=c.has_residual_gate,
                gate_activation=c.gate_activation,
                fast_math=fast_math,
                use_pdl=pdl,
                device=device,
            )
        _run_fused(False, out_fused)
        _run_fused(True, out_pdl)
        out_eager = _run_eager()
        if l2_flush is not None:
            l2_flush()
        torch.cuda.synchronize(device)

        has_b12x_rmsnorm = c.norm_type == "rmsnorm" and weight is not None
        graphs: list[torch.cuda.CUDAGraph] = []

        session = PreparationSession(
            device=device, autotune=False, compile_workers=1, reclaim_programs=False
        )
        try:
            rmsnorm_plan = None
            if has_b12x_rmsnorm:
                assert weight is not None
                rmsnorm_query = torch_rmsnorm.query_from_call(
                    x_2d, weight, out=rmsnorm_tmp_2d, eps=c.eps
                )
                rmsnorm_plan = torch_rmsnorm.plan(rmsnorm_query, device=device)
                session.prepare(
                    (
                        rmsnorm_plan.request(
                            name=f"torch_rmsnorm_{c.name}",
                            prepare_call=lambda state,
                            x_=x_2d,
                            w_=weight,
                            tmp_=rmsnorm_tmp_2d,
                            eps_=c.eps: PreparedCall(
                                run=lambda: state.run(x_, w_, out=tmp_, eps=eps_),
                                output=tmp_,
                            ),
                        ),
                    )
                )

                def _run_b12x_rmsnorm_unfused() -> torch.Tensor:
                    assert weight is not None and rmsnorm_plan is not None
                    torch_rmsnorm.run(
                        x_2d, weight, out=rmsnorm_tmp_2d, eps=c.eps, plan=rmsnorm_plan
                    )
                    y = rmsnorm_tmp_2d.view(c.batch_size, c.seq_len, c.hidden_size)
                    if scale_3d is not None:
                        y = y * (1.0 + scale_3d)
                    if shift_3d is not None:
                        y = y + shift_3d
                    if residual is not None:
                        assert gate_3d is not None
                        g = (
                            torch.tanh(gate_3d)
                            if c.gate_activation == "tanh"
                            else gate_3d
                        )
                        y = residual + g * y
                    return y

                out_rmsnorm_unfused = _run_b12x_rmsnorm_unfused()
                torch.cuda.synchronize(device)
            else:
                out_rmsnorm_unfused = None
                _run_b12x_rmsnorm_unfused = None

            if verify:
                ref = fused_adaln_modulate_norm_reference(
                    x,
                    norm_type=c.norm_type,
                    weight=weight,
                    scale=scale,
                    shift=shift,
                    residual=residual,
                    gate=gate,
                    gate_activation=c.gate_activation,
                    eps=c.eps,
                )
                torch.cuda.synchronize(device)
                tol = 3e-2 if fast_math else 2e-2
                torch.testing.assert_close(out_fused, ref, atol=tol, rtol=1e-2)
                torch.testing.assert_close(out_pdl, ref, atol=tol, rtol=1e-2)
                torch.testing.assert_close(out_eager, ref, atol=3e-2, rtol=2e-2)
                if has_b12x_rmsnorm:
                    assert out_rmsnorm_unfused is not None
                    torch.testing.assert_close(
                        out_rmsnorm_unfused, ref, atol=3e-2, rtol=2e-2
                    )

            session.freeze()

            try:
                g_fused = _capture_graph(
                    lambda: _run_fused(False, out_fused),
                    device=device,
                    stream=stream,
                    warmup=3,
                )
                graphs.append(g_fused)
                g_pdl = _capture_graph(
                    lambda: _run_fused(True, out_pdl),
                    device=device,
                    stream=stream,
                    warmup=3,
                )
                graphs.append(g_pdl)
                g_eager = _capture_graph(
                    _run_eager, device=device, stream=stream, warmup=3
                )
                graphs.append(g_eager)
                g_rms = None
                if _run_b12x_rmsnorm_unfused is not None:
                    g_rms = _capture_graph(
                        _run_b12x_rmsnorm_unfused,
                        device=device,
                        stream=stream,
                        warmup=3,
                    )
                    graphs.append(g_rms)

                fused_stats = _summarize_samples_us(
                    _time_captured_graph_us(
                        g_fused,
                        stream=stream,
                        warmup=warmup,
                        iters=iters,
                        l2_flush=l2_flush,
                    )
                )
                pdl_stats = _summarize_samples_us(
                    _time_captured_graph_us(
                        g_pdl,
                        stream=stream,
                        warmup=warmup,
                        iters=iters,
                        l2_flush=l2_flush,
                    )
                )
                eager_stats = _summarize_samples_us(
                    _time_captured_graph_us(
                        g_eager,
                        stream=stream,
                        warmup=warmup,
                        iters=iters,
                        l2_flush=l2_flush,
                    )
                )
                rms_stats = (
                    _summarize_samples_us(
                        _time_captured_graph_us(
                            g_rms,
                            stream=stream,
                            warmup=warmup,
                            iters=iters,
                            l2_flush=l2_flush,
                        )
                    )
                    if g_rms is not None
                    else None
                )
            finally:
                for g in graphs:
                    g.reset()
        finally:
            session.close()

        fused_us = fused_stats["median_us"]
        pdl_us = pdl_stats["median_us"]
        eager_us = eager_stats["median_us"]
        # Effective read+write bandwidth from ideal minimum bytes (Cold-L2 stores absorb into write-back L2).
        eff_gb_s = (c.fused_hbm_bytes() / (fused_us * 1e-6)) / 1e9
        vs_eager = eager_us / fused_us
        if rms_stats is not None:
            rms_us = rms_stats["median_us"]
            rms_s = f"{rms_us:>9.2f}"
            vs_rms_s = f"{rms_us / fused_us:>6.2f}x"
        else:
            rms_s = f"{'n/a':>9}"
            vs_rms_s = f"{'n/a':>7}"

        print(
            f"{c.name:<26} {fused_us:>9.2f} {pdl_us:>8.2f} {eager_us:>9.2f} "
            f"{vs_eager:>7.2f}x {rms_s} {vs_rms_s} {eff_gb_s:>11.1f}"
        )
        case_reports.append(
            {
                **asdict(c),
                "num_tokens": c.num_tokens,
                "fused_hbm_bytes": c.fused_hbm_bytes(),
                "fused_adaln_modulate_norm": fused_stats,
                "fused_adaln_modulate_norm_pdl": pdl_stats,
                "torch_eager_unfused": eager_stats,
                "b12x_torch_rmsnorm_plus_torch_epilogue": rms_stats,
                "speedup_vs_torch_eager": vs_eager,
                "speedup_vs_b12x_torch_rmsnorm_unfused": (
                    None if rms_stats is None else rms_stats["median_us"] / fused_us
                ),
                "effective_hbm_gb_s": eff_gb_s,
            }
        )

    report: dict[str, object] = {
        "benchmark": "fused_adaln_modulate_norm",
        "dry_run": False,
        "gpu": props.name,
        "sm": f"sm_{props.major}{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes": int(resolved_l2_bytes),
        "fast_math": bool(fast_math),
        "warmup": int(warmup),
        "iters": int(iters),
        "cases": case_reports,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate geometry on CPU without CUDA"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--cold-l2",
        action="store_true",
        help="Evict L2 cache on the same stream before each timed graph replay",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Explicit L2 flush size in bytes (0 = auto 2x device L2 via resolve_l2_flush_bytes)",
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Enable fastmath on rsqrt/tanh (default: False)",
    )
    parser.add_argument(
        "--filter", type=str, default="", help="Substring filter on case name"
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON report (supported for both --dry-run and GPU runs)",
    )
    args = parser.parse_args()

    if args.warmup < 0 or args.iters <= 0:
        parser.error("--warmup must be >= 0 and --iters must be > 0")
    if args.l2_flush_bytes < 0:
        parser.error("--l2-flush-bytes must be >= 0")

    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if not cases:
        parser.error(f"No benchmark cases matched --filter={args.filter!r}")

    if args.dry_run:
        run_dry_run(
            cases,
            cold_l2=args.cold_l2,
            l2_flush_bytes_hint=args.l2_flush_bytes,
            fast_math=args.fast_math,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            warmup=args.warmup,
            iters=args.iters,
            verify=not args.no_verify,
            cold_l2=args.cold_l2,
            l2_flush_bytes_hint=args.l2_flush_bytes,
            fast_math=args.fast_math,
            json_out=args.json_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
