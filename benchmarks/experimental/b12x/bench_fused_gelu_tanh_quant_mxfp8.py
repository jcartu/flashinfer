# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-Graph benchmark for ``FusedGeluTanhQuantMxfp8Kernel``.

Compares single-launch SM120 fused ungated ``GELU(tanh)`` + block-32 MXFP8
quantization (PDL off and PDL on) against:
  - Unfused PyTorch (optional ``torch.add`` for ``has_bias=True``, then
    ``aten.gelu.out(..., approximate='tanh')``) + ``b12x`` CuTe
    ``quantize_mxfp8_rows_cute`` (2-launch baseline without bias, 3-launch
    baseline with bias; ``linear`` cases also write ``base_scale_mma``
    alongside ``base_scale_rows`` for ~1% extra scale traffic).
  - Unfused PyTorch reference ``fused_gelu_tanh_quant_mxfp8_reference``.

Covers DiT FFN / single-stream MLP shapes for FLUX (``proj_mlp``/``FeedForward``)
and Qwen-Image (``txt_in``) with ``K in {3072, 4096, 12288, 15360}``.

Usage:
  python benchmarks/experimental/b12x/bench_fused_gelu_tanh_quant_mxfp8.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_gelu_tanh_quant_mxfp8.py --dry-run --json-out dry.json
  python benchmarks/experimental/b12x/bench_fused_gelu_tanh_quant_mxfp8.py --iters 100 --cold-l2
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization.mxfp8._fused_gelu_tanh_quant_mxfp8 import (
    DEFAULT_THREADS,
    FusedGeluTanhQuantMxfp8Kernel,
    FusedGeluTanhQuantMxfp8Query,
    dequantize_mxfp8,
    fused_gelu_tanh_quant_mxfp8,
    fused_gelu_tanh_quant_mxfp8_reference,
    is_supported,
    mxfp8_scale_nbytes,
    mxfp8_scale_shape,
    plan_fused_gelu_tanh_quant_mxfp8,
)
from benchmarks.experimental.b12x.common import (
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    m: int
    k: int
    input_dtype: str = "bf16"
    has_bias: bool = True
    bias_dtype: str | None = "bf16"
    scale_layout: str = "swizzled_128x4"

    def fused_hbm_bytes(self) -> int:
        # Read: x [M, K] (2B) + optional bias [K] (2B or 4B).
        # Write: y_fp8 [M, K] (1B) + UE8M0 scales.
        read_bytes = self.m * self.k * 2
        if self.has_bias:
            read_bytes += self.k * (4 if self.bias_dtype == "fp32" else 2)
        write_bytes = self.m * self.k + mxfp8_scale_nbytes(
            self.m, self.k, self.scale_layout
        )
        return read_bytes + write_bytes

    def unfused_hbm_bytes(self) -> int:
        # Unfused adds 1 BF16/FP16 [M, K] roundtrip (GELU -> quant) when
        # has_bias=False, or 2 roundtrips (add -> GELU -> quant) when has_bias=True.
        roundtrips = 2 if self.has_bias else 1
        return self.fused_hbm_bytes() + roundtrips * 2 * (self.m * self.k * 2)


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # FLUX proj_mlp / FeedForward (K=3072, 12288)
    BenchCase(
        "flux_m256_k3072_bf16_swz", 256, 3072, "bf16", True, "bf16", "swizzled_128x4"
    ),
    BenchCase(
        "flux_m1024_k3072_bf16_swz", 1024, 3072, "bf16", True, "bf16", "swizzled_128x4"
    ),
    BenchCase(
        "flux_m4096_k3072_bf16_swz", 4096, 3072, "bf16", True, "bf16", "swizzled_128x4"
    ),
    BenchCase(
        "flux_m1024_k12288_bf16_swz",
        1024,
        12288,
        "bf16",
        True,
        "bf16",
        "swizzled_128x4",
    ),
    BenchCase(
        "flux_m4096_k12288_bf16_swz",
        4096,
        12288,
        "bf16",
        True,
        "bf16",
        "swizzled_128x4",
    ),
    BenchCase(
        "flux_m4608_k12288_bf16_lin", 4608, 12288, "bf16", True, "bf16", "linear"
    ),
    # Qwen-Image txt_in / FFN (K=4096, 15360)
    BenchCase(
        "qwen_m256_k4096_bf16_swz", 256, 4096, "bf16", True, "bf16", "swizzled_128x4"
    ),
    BenchCase(
        "qwen_m4096_k4096_bf16_swz", 4096, 4096, "bf16", True, "bf16", "swizzled_128x4"
    ),
    BenchCase(
        "qwen_m1024_k15360_bf16_swz",
        1024,
        15360,
        "bf16",
        True,
        "bf16",
        "swizzled_128x4",
    ),
    BenchCase(
        "qwen_m4096_k15360_bf16_swz",
        4096,
        15360,
        "bf16",
        True,
        "bf16",
        "swizzled_128x4",
    ),
    # FP16 and no-bias coverage
    BenchCase(
        "dit_m4096_k12288_fp16_swz", 4096, 12288, "fp16", True, "fp16", "swizzled_128x4"
    ),
    BenchCase(
        "dit_m4096_k15360_bf16_nobias", 4096, 15360, "bf16", False, None, "linear"
    ),
)


def _torch_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype {name!r}")


def _time_graph_replays(
    graph: torch.cuda.CUDAGraph,
    *,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
    l2_flush,
) -> list[float]:
    """Time one CUDA graph replay per sample in microseconds with optional L2 eviction."""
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
    # Convert CUDA event elapsed_time (milliseconds) to microseconds exactly once.
    return [
        float(s.elapsed_time(e)) * 1000.0 for s, e in zip(starts, ends, strict=True)
    ]


def _capture_single_call(
    fn,
    *,
    warmup: int,
    stream: torch.cuda.Stream,
) -> torch.cuda.CUDAGraph:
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
    fast_math: bool,
    threads: int,
    cold_l2: bool,
    l2_flush_bytes: int,
    json_out: str | None,
) -> dict[str, object]:
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    header = (
        f"{'case':<30} {'M':>5} {'K':>6} {'in':>4} {'bias':>5} "
        f"{'layout':<14} {'fused_MB':>9} {'unfused_MB':>10}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, object]] = []
    for c in cases:
        kernel = FusedGeluTanhQuantMxfp8Kernel(
            k=c.k,
            input_dtype=c.input_dtype,
            has_bias=c.has_bias,
            bias_dtype=c.bias_dtype if c.has_bias else None,
            scale_layout=c.scale_layout,
            fast_math=fast_math,
            use_pdl=True,
            threads=threads,
        )
        fused_bytes = c.fused_hbm_bytes()
        unfused_bytes = c.unfused_hbm_bytes()
        bias_label = c.bias_dtype if c.has_bias else "none"
        print(
            f"{c.name:<30} {c.m:>5} {c.k:>6} {c.input_dtype:>4} {bias_label:>5} "
            f"{c.scale_layout:<14} {fused_bytes / 1e6:>9.2f} "
            f"{unfused_bytes / 1e6:>10.2f} [OK]"
        )
        rows.append(
            {
                **asdict(c),
                "groups_k": kernel.groups_k,
                "k_tiles": kernel.k_tiles,
                "group_tiles": kernel.group_tiles,
                "threads": kernel.threads,
                "fast_math": kernel.fast_math,
                "fused_hbm_bytes": fused_bytes,
                "unfused_hbm_bytes": unfused_bytes,
                "scale_shape": list(mxfp8_scale_shape(c.m, c.k, c.scale_layout)),
            }
        )

    # CPU reference smoke check across both scale layouts.
    torch.manual_seed(0)
    smoke_x = torch.randn((5, 128), dtype=torch.bfloat16)
    smoke_b = torch.randn((128,), dtype=torch.bfloat16) * 0.1
    for layout in ("linear", "swizzled_128x4"):
        y_ref, s_ref = fused_gelu_tanh_quant_mxfp8_reference(
            smoke_x, bias=smoke_b, scale_layout=layout
        )
        deq = dequantize_mxfp8(y_ref, s_ref, scale_layout=layout)
        assert torch.isfinite(deq).all()

    payload: dict[str, object] = {
        "mode": "dry_run",
        "fast_math": fast_math,
        "threads": threads,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2_bytes,
        "cases": rows,
    }
    if json_out is not None:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    fast_math: bool,
    threads: int,
    cold_l2: bool,
    l2_flush_bytes: int,
    verify: bool,
    json_out: str | None,
) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run GPU benchmarks")
    device = torch.device("cuda", torch.cuda.current_device())
    if not is_supported(device):
        raise SystemExit(
            f"SM120/SM121 with supported CuTe-DSL required, got {torch.cuda.get_device_name(device)}"
        )

    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2_bytes)

    print(
        f"Device: {torch.cuda.get_device_name(device)} | fast_math={fast_math} | "
        f"threads={threads} | cold_l2={cold_l2} (l2_flush_bytes={resolved_l2_bytes})"
    )
    print(
        "Arms: fused_us (PDL=False), pdl_us (PDL=True), "
        "unfused_cute_us (PyTorch GELU(tanh) + b12x quantize_mxfp8_rows_cute), "
        "unfused_ref_us (unfused PyTorch reference)."
    )
    header = (
        f"{'case':<30} {'fused_us':>9} {'pdl_us':>8} {'unfused_cute':>13} "
        f"{'vs_cute':>8} {'unfused_ref':>12} {'fused_GB/s':>10}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    for c in cases:
        torch.manual_seed(404 + c.m + c.k)
        in_dt = _torch_dtype(c.input_dtype)
        x = (torch.randn((c.m, c.k), dtype=torch.float32, device=device) * 1.25).to(
            in_dt
        )
        bias = (
            (torch.randn((c.k,), dtype=torch.float32, device=device) * 0.25).to(
                _torch_dtype(c.bias_dtype)  # type: ignore[arg-type]
            )
            if c.has_bias
            else None
        )
        bias_for_add = (
            bias.to(in_dt) if (bias is not None and bias.dtype != in_dt) else bias
        )

        # Fused output buffers.
        fused_y = torch.empty((c.m, c.k), dtype=torch.float8_e4m3fn, device=device)
        fused_scale = torch.empty(
            mxfp8_scale_shape(c.m, c.k, c.scale_layout),
            dtype=torch.uint8,
            device=device,
        )

        # Unfused CuTe baseline buffers (allocated & warmed STRICTLY BEFORE PreparationSession/freeze).
        act_buf = torch.empty((c.m, c.k), dtype=in_dt, device=device)
        gelu_buf = torch.empty((c.m, c.k), dtype=in_dt, device=device)
        base_y = torch.empty((c.m, c.k), dtype=torch.float8_e4m3fn, device=device)
        base_scale_rows = (
            torch.empty((c.m, c.k // 32), dtype=torch.uint8, device=device)
            if c.scale_layout == "linear"
            else None
        )
        base_scale_mma = torch.empty(
            mxfp8_scale_shape(c.m, c.k, "swizzled_128x4"),
            dtype=torch.uint8,
            device=device,
        )

        def _run_unfused_cute() -> None:
            if bias_for_add is not None:
                torch.add(x, bias_for_add, out=act_buf)
                torch.ops.aten.gelu.out(act_buf, approximate="tanh", out=gelu_buf)
            else:
                torch.ops.aten.gelu.out(x, approximate="tanh", out=gelu_buf)
            quantize_mxfp8_rows_cute(
                gelu_buf,
                base_y,
                base_scale_rows,
                base_scale_mma,
                expected_m=c.m,
            )

        def _run_unfused_ref() -> None:
            fused_gelu_tanh_quant_mxfp8_reference(
                x,
                bias=bias,
                scale_layout=c.scale_layout,
                scale_dtype=torch.uint8,
            )

        # CRITICAL: Warm/compile ALL unfused CuTe/b12x baselines and synchronize
        # strictly BEFORE entering PreparationSession / session.freeze() so zero
        # baseline launches ever trigger KernelResolutionFrozenError.
        for _ in range(max(2, warmup // 2)):
            _run_unfused_cute()
            _run_unfused_ref()
            if l2_flush is not None:
                l2_flush()
        torch.cuda.synchronize(device)

        plan_no_pdl = plan_fused_gelu_tanh_quant_mxfp8(
            FusedGeluTanhQuantMxfp8Query(
                k=c.k,
                input_dtype=c.input_dtype,
                has_bias=c.has_bias,
                bias_dtype=c.bias_dtype if c.has_bias else None,
                scale_layout=c.scale_layout,
                fast_math=fast_math,
                use_pdl=False,
                threads=threads,
            )
        )
        plan_pdl = plan_fused_gelu_tanh_quant_mxfp8(
            FusedGeluTanhQuantMxfp8Query(
                k=c.k,
                input_dtype=c.input_dtype,
                has_bias=c.has_bias,
                bias_dtype=c.bias_dtype if c.has_bias else None,
                scale_layout=c.scale_layout,
                fast_math=fast_math,
                use_pdl=True,
                threads=threads,
            )
        )

        # Keep reclaim_programs=False so pre-warmed quantize_mxfp8_rows_cute stays resident.
        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=1,
            reclaim_programs=False,
        ) as session:
            session.prepare(
                (
                    plan_no_pdl.request(
                        name=f"{c.name}:fused",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(x, fused_y, fused_scale, bias=bias),
                            owners=(x, fused_y, fused_scale)
                            + (() if bias is None else (bias,)),
                        ),
                    ),
                    plan_pdl.request(
                        name=f"{c.name}:fused_pdl",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(x, fused_y, fused_scale, bias=bias),
                            owners=(x, fused_y, fused_scale)
                            + (() if bias is None else (bias,)),
                        ),
                    ),
                )
            )
            session.freeze()

            if verify:
                ref_y, ref_scale = fused_gelu_tanh_quant_mxfp8_reference(
                    x,
                    bias=bias,
                    scale_layout=c.scale_layout,
                    scale_dtype=torch.uint8,
                )
                for p_label, p_plan in (("no_pdl", plan_no_pdl), ("pdl", plan_pdl)):
                    fused_y.view(torch.uint8).fill_(0xFF)
                    fused_scale.fill_(0xFF)
                    fused_gelu_tanh_quant_mxfp8(
                        x,
                        bias=bias,
                        y_fp8=fused_y,
                        scale_out=fused_scale,
                        plan=p_plan,
                    )
                    torch.cuda.synchronize(device)
                    if not fast_math:
                        torch.testing.assert_close(
                            fused_scale, ref_scale, rtol=0, atol=0
                        )
                    deq_act = dequantize_mxfp8(
                        fused_y, fused_scale, scale_layout=c.scale_layout
                    )
                    deq_ref = dequantize_mxfp8(
                        ref_y, ref_scale, scale_layout=c.scale_layout
                    )
                    cos = float(
                        F.cosine_similarity(
                            deq_act.flatten(), deq_ref.flatten(), dim=0
                        ).item()
                    )
                    assert cos > 0.9999, f"{c.name}[{p_label}] cosine={cos}"

            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            g_fused = _capture_single_call(
                lambda: fused_gelu_tanh_quant_mxfp8(
                    x, bias=bias, y_fp8=fused_y, scale_out=fused_scale, plan=plan_no_pdl
                ),
                warmup=warmup,
                stream=stream,
            )
            g_pdl = _capture_single_call(
                lambda: fused_gelu_tanh_quant_mxfp8(
                    x, bias=bias, y_fp8=fused_y, scale_out=fused_scale, plan=plan_pdl
                ),
                warmup=warmup,
                stream=stream,
            )
            g_unfused_cute = _capture_single_call(
                _run_unfused_cute,
                warmup=warmup,
                stream=stream,
            )
            g_unfused_ref = _capture_single_call(
                _run_unfused_ref,
                warmup=warmup,
                stream=stream,
            )
            try:
                fused_samples = _time_graph_replays(
                    g_fused,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                    l2_flush=l2_flush,
                )
                pdl_samples = _time_graph_replays(
                    g_pdl,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                    l2_flush=l2_flush,
                )
                unfused_cute_samples = _time_graph_replays(
                    g_unfused_cute,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                    l2_flush=l2_flush,
                )
                unfused_ref_samples = _time_graph_replays(
                    g_unfused_ref,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                    l2_flush=l2_flush,
                )
            finally:
                g_fused.reset()
                g_pdl.reset()
                g_unfused_cute.reset()
                g_unfused_ref.reset()

        fused_us = statistics.median(fused_samples)
        pdl_us = statistics.median(pdl_samples)
        unfused_cute_us = statistics.median(unfused_cute_samples)
        unfused_ref_us = statistics.median(unfused_ref_samples)
        speedup_vs_cute = unfused_cute_us / fused_us
        fused_gb_s = (c.fused_hbm_bytes() / (fused_us * 1e-6)) / 1e9

        print(
            f"{c.name:<30} {fused_us:>9.2f} {pdl_us:>8.2f} {unfused_cute_us:>13.2f} "
            f"{speedup_vs_cute:>7.2f}x {unfused_ref_us:>12.2f} {fused_gb_s:>10.1f}"
        )
        results.append(
            {
                **asdict(c),
                "fused_us": fused_us,
                "fused_pdl_us": pdl_us,
                "unfused_cute_us": unfused_cute_us,
                "unfused_torch_reference_us": unfused_ref_us,
                "speedup_vs_unfused_cute": speedup_vs_cute,
                "fused_hbm_bytes": c.fused_hbm_bytes(),
                "unfused_hbm_bytes": c.unfused_hbm_bytes(),
                "fused_effective_gb_s": fused_gb_s,
            }
        )

    payload: dict[str, object] = {
        "mode": "gpu",
        "device": torch.cuda.get_device_name(device),
        "fast_math": fast_math,
        "threads": threads,
        "warmup": warmup,
        "iters": iters,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2_bytes,
        "cases": results,
    }
    if json_out is not None:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate kernel geometry and CPU reference without CUDA",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument(
        "--fast-math",
        action="store_true",
        default=False,
        help="Enable approximate hardware tanh (default: False for exact FP32 GELU)",
    )
    parser.add_argument(
        "--cold-l2",
        action="store_true",
        default=False,
        help="Evict L2 cache before every timed CUDA graph replay",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Override L2 eviction buffer bytes (0 = auto via resolve_l2_flush_bytes)",
    )
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--filter", type=str, default="", help="Substring filter on case name"
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write JSON benchmark / dry-run summary",
    )
    args = parser.parse_args()

    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if not cases:
        raise SystemExit(f"No benchmark cases matched --filter {args.filter!r}")
    if args.dry_run:
        run_dry_run(
            cases,
            fast_math=args.fast_math,
            threads=args.threads,
            cold_l2=args.cold_l2,
            l2_flush_bytes=args.l2_flush_bytes,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            warmup=args.warmup,
            iters=args.iters,
            fast_math=args.fast_math,
            threads=args.threads,
            cold_l2=args.cold_l2,
            l2_flush_bytes=args.l2_flush_bytes,
            verify=not args.no_verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
