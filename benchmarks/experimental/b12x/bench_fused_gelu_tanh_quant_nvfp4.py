# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph benchmark for fused GELU(tanh) and NVFP4 quantization.

The eager arm evaluates FP32 GELU and NVFP4 with separate PyTorch operations.
The shipping arm evaluates BF16 GELU and calls the existing b12x TMA quantizer
(``Bf16ToFp4TmaKernel`` at base commit ``123e5bd3a``; note open PR #265 rewrites
the shipping TMA quantizer). That arm is emitted only for BF16 shapes with M and
N divisible by 128, matching the shipping quantizer's actual contract. Tail and
FP16 cases report it as unsupported rather than substituting another implementation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization._fused_gelu_tanh_quant_nvfp4 import (
    DEFAULT_THREADS,
    DIT_FFN_WIDTHS,
    FusedGeluTanhQuantNvfp4Kernel,
    FusedGeluTanhQuantNvfp4Query,
    _quantize_activated_nvfp4,
    dequantize_nvfp4,
    fused_gelu_tanh_quant_nvfp4,
    fused_gelu_tanh_quant_nvfp4_reference,
    is_supported,
    nvfp4_scale_shape,
    plan_fused_gelu_tanh_quant_nvfp4,
)
from b12x.quantization.nvfp4._impl import (
    allocate_bf16_to_fp4_tma_outputs,
    compile_bf16_to_fp4_tma,
)
from benchmarks.experimental.b12x.common import (
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    m: int
    n: int
    input_dtype: str = "bf16"
    bias_dtype: str | None = "bf16"
    scale_layout: str = "swizzled"

    @property
    def has_bias(self) -> bool:
        return self.bias_dtype is not None

    @property
    def shipping_supported(self) -> bool:
        return (
            self.input_dtype == "bf16"
            and self.bias_dtype in (None, "bf16")
            and self.scale_layout == "swizzled"
            and self.m % 128 == 0
            and self.n % 128 == 0
        )

    def fused_bytes(self) -> int:
        input_size = 2
        bias_size = (
            0 if self.bias_dtype is None else 4 if self.bias_dtype == "fp32" else 2
        )
        rows, cols = nvfp4_scale_shape(self.m, self.n, self.scale_layout)
        return (
            self.m * self.n * input_size
            + self.n * bias_size
            + self.m * self.n // 2
            + rows * cols
        )


DEFAULT_CASES = (
    BenchCase("tail_m32_n48", 32, 48),
    BenchCase("tail_m129_n80_fp16", 129, 80, "fp16", "fp16"),
    BenchCase("dit_m128_n3072", 128, 3072),
    BenchCase("dit_m256_n4096", 256, 4096, "bf16", "fp32"),
    BenchCase("llm_m128_n8192", 128, 8192, "bf16", None, "linear"),
    BenchCase("llm_m128_n8192_mma", 128, 8192, "bf16", None),
    BenchCase("llm_m128_n12288", 128, 12288),
    BenchCase("llm_m128_n14336", 128, 14336),
    BenchCase("llm_m128_n16384", 128, 16384),
)
assert {case.n for case in DEFAULT_CASES} >= {48, 80, *DIT_FFN_WIDTHS}


def _torch_dtype(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def _unfused(
    x: torch.Tensor,
    bias: torch.Tensor | None,
    global_scale: torch.Tensor | float,
    *,
    scale_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager FP32 GELU followed by separate PyTorch NVFP4 operations."""
    value = x.float()
    if bias is not None:
        value = value + bias.float().unsqueeze(0)
    activated = F.gelu(value, approximate="tanh")
    return _quantize_activated_nvfp4(activated, global_scale, scale_layout=scale_layout)


def _median_us(samples) -> float:
    return float(statistics.median(samples["replay_us"]))


def _write_json(path: str | None, payload: dict[str, object]) -> None:
    if path is not None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    fast_math: bool,
    threads: int,
    cold_l2: bool,
    l2_flush_bytes: int,
    json_out: str | None,
) -> dict[str, object]:
    if l2_flush_bytes < 0:
        raise ValueError("l2_flush_bytes must be non-negative")
    resolved_l2 = (l2_flush_bytes or (128 << 20)) if cold_l2 else 0
    rows = []
    for case in cases:
        kernel = FusedGeluTanhQuantNvfp4Kernel(
            n=case.n,
            input_dtype=case.input_dtype,
            has_bias=case.has_bias,
            bias_dtype=case.bias_dtype,
            scale_layout=case.scale_layout,
            fast_math=fast_math,
            threads=threads,
        )
        rows.append(
            {
                **asdict(case),
                "blocks": kernel.blocks,
                "scale_shape": list(
                    nvfp4_scale_shape(case.m, case.n, case.scale_layout)
                ),
                "fused_bytes": case.fused_bytes(),
                "shipping_b12x_supported": case.shipping_supported,
                "fast_math": fast_math,
                "threads": threads,
            }
        )
    x = torch.randn((5, 80), dtype=torch.bfloat16)
    bias = torch.randn((80,), dtype=torch.float32) * 0.1
    for layout in ("linear", "swizzled"):
        packed, scale = _unfused(x, bias, 1.25, scale_layout=layout)
        assert torch.isfinite(
            dequantize_nvfp4(packed, scale, scale_layout=layout)
        ).all()
    payload = {
        "mode": "dry_run",
        "fast_math": fast_math,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2,
        "l2_flush_resolution": "cpu_fallback"
        if cold_l2 and not l2_flush_bytes
        else "argument",
        "cases": rows,
    }
    _write_json(json_out, payload)
    print(f"Validated {len(rows)} cases on CPU; fast_math={fast_math}")
    return payload


def _global_scale(x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    value = x.float()
    if bias is not None:
        value = value + bias.float().unsqueeze(0)
    amax = F.gelu(value, approximate="tanh").abs().amax()
    return (448.0 * 6.0 / amax).reshape(1)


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
    if not torch.cuda.is_available() or not is_supported():
        raise SystemExit("SM120/SM121 CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2)
    print(f"Device ordinal: {device.index}; fast_math={fast_math}")
    results = []

    for case in cases:
        torch.manual_seed(500 + case.m + case.n)
        dtype = _torch_dtype(case.input_dtype)
        x = torch.randn((case.m, case.n), dtype=dtype, device=device)
        bias = (
            torch.randn((case.n,), dtype=_torch_dtype(case.bias_dtype), device=device)
            if case.bias_dtype is not None
            else None
        )
        gs = _global_scale(x, bias)
        packed = torch.empty((case.m, case.n // 2), dtype=torch.uint8, device=device)
        scale = torch.empty(
            nvfp4_scale_shape(case.m, case.n, case.scale_layout),
            dtype=torch.uint8,
            device=device,
        )

        def eager_arm():
            return _unfused(x, bias, gs, scale_layout=case.scale_layout)

        shipping_arm = None
        shipping_outputs = None
        if case.shipping_supported:
            shipping_outputs = allocate_bf16_to_fp4_tma_outputs(
                case.m, case.n, device=device
            )
            quantizer = compile_bf16_to_fp4_tma(
                case.m, case.n, liveness_strategy="packed"
            )
            activation = torch.empty(
                (case.m, case.n), dtype=torch.bfloat16, device=device
            )
            biased = torch.empty((case.m, case.n), dtype=torch.bfloat16, device=device)

            def shipping_arm():
                if bias is None:
                    source = x
                else:
                    torch.add(x, bias, out=biased)
                    source = biased
                torch.ops.aten.gelu.out(source, approximate="tanh", out=activation)
                quantizer(
                    activation,
                    gs,
                    shipping_outputs.packed_a_flat,
                    shipping_outputs.scale_flat,
                )

        # Every standalone baseline is compiled and launched before freezing.
        for _ in range(max(1, warmup)):
            eager_arm()
            if shipping_arm is not None:
                shipping_arm()
        torch.cuda.synchronize(device)

        query = FusedGeluTanhQuantNvfp4Query(
            n=case.n,
            input_dtype=case.input_dtype,
            has_bias=case.has_bias,
            bias_dtype=case.bias_dtype,
            scale_layout=case.scale_layout,
            fast_math=fast_math,
            use_pdl=False,
            threads=threads,
        )
        pdl_query = FusedGeluTanhQuantNvfp4Query(**{**asdict(query), "use_pdl": True})
        plan = plan_fused_gelu_tanh_quant_nvfp4(query)
        pdl_plan = plan_fused_gelu_tanh_quant_nvfp4(pdl_query)
        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=1,
            reclaim_programs=False,
        ) as session:
            requests = []
            for name, declaration in (("fused", plan), ("fused_pdl", pdl_plan)):
                requests.append(
                    declaration.request(
                        name=f"{case.name}:{name}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(x, gs, packed, scale, bias=bias),
                            owners=(x, gs, packed, scale)
                            + (() if bias is None else (bias,)),
                        ),
                    )
                )
            session.prepare(tuple(requests))
            session.freeze()
            if verify:
                expected = fused_gelu_tanh_quant_nvfp4_reference(
                    x, gs, bias=bias, scale_layout=case.scale_layout
                )
                for declaration in (plan, pdl_plan):
                    fused_gelu_tanh_quant_nvfp4(
                        x,
                        gs,
                        bias=bias,
                        packed_out=packed,
                        scale_out=scale,
                        plan=declaration,
                    )
                    torch.cuda.synchronize(device)
                    if not fast_math:
                        torch.testing.assert_close(scale, expected[1], rtol=0, atol=0)
                    actual_deq = dequantize_nvfp4(
                        packed, scale, scale_layout=case.scale_layout
                    )
                    expected_deq = dequantize_nvfp4(
                        *expected, scale_layout=case.scale_layout
                    )
                    similarity = F.cosine_similarity(
                        actual_deq.flatten(), expected_deq.flatten(), dim=0
                    )
                    assert similarity.item() > 0.999

            graphs = {
                "fused": capture_cuda_graph(
                    lambda: fused_gelu_tanh_quant_nvfp4(
                        x,
                        gs,
                        bias=bias,
                        packed_out=packed,
                        scale_out=scale,
                        plan=plan,
                    ),
                    warmup=warmup,
                ),
                "fused_pdl": capture_cuda_graph(
                    lambda: fused_gelu_tanh_quant_nvfp4(
                        x,
                        gs,
                        bias=bias,
                        packed_out=packed,
                        scale_out=scale,
                        plan=pdl_plan,
                    ),
                    warmup=warmup,
                ),
                "eager": capture_cuda_graph(eager_arm, warmup=warmup),
            }
            if shipping_arm is not None:
                graphs["shipping_b12x"] = capture_cuda_graph(
                    shipping_arm, warmup=warmup
                )
            try:
                timings = {
                    name: _median_us(
                        bench_cuda_graph(graph, replays=iters, l2_flush=l2_flush)
                    )
                    for name, graph in graphs.items()
                }
            finally:
                for graph in graphs.values():
                    graph.reset()

        row = {
            **asdict(case),
            "shipping_b12x_supported": case.shipping_supported,
            "fused_us": timings["fused"],
            "fused_pdl_us": timings["fused_pdl"],
            "eager_pytorch_us": timings["eager"],
            "shipping_b12x_us": timings.get("shipping_b12x"),
            "speedup_vs_eager": timings["eager"] / timings["fused"],
            "speedup_vs_shipping_b12x": (
                timings["shipping_b12x"] / timings["fused"]
                if "shipping_b12x" in timings
                else None
            ),
            "fused_bytes": case.fused_bytes(),
        }
        results.append(row)
        print(
            f"{case.name}: fused={timings['fused']:.2f} us, "
            f"eager={timings['eager']:.2f} us, "
            f"shipping={timings.get('shipping_b12x', float('nan')):.2f} us"
        )

    payload = {
        "mode": "gpu",
        "device_ordinal": device.index,
        "warmup": warmup,
        "iters": iters,
        "fast_math": fast_math,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2,
        "cases": results,
    }
    _write_json(json_out, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--fast-math", action="store_true", default=False)
    parser.add_argument("--cold-l2", action="store_true", default=False)
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--filter", default="")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--json-out")
    args = parser.parse_args()
    cases = tuple(case for case in DEFAULT_CASES if args.filter in case.name)
    if not cases:
        raise SystemExit(f"no cases match {args.filter!r}")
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
