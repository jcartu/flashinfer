"""Allocation-free cold-L2 SM120 CUDA-Graph A/B benchmark for FusedRmsNormMxfp8Kernel.

Compares single-launch ``fused_rmsnorm_mxfp8`` (residual-add + RMSNorm + block-32
MXFP8 E4M3/UE8M0 quantization into canonical ``swizzled_128x4`` layout) against
a realistic 3-kernel unfused b12x baseline:
  1. ``torch.add(x, residual, out=res_buf)``
  2. ``b12x.norm.torch_rmsnorm.run(res_buf, weight, out=norm_buf, eps=eps, plan=norm_plan)``
     (single-launch CuTe-DSL BF16 RMSNorm)
  3. ``b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute(norm_buf, q_buf, None, s_mma_buf)``

Supports ``--dry-run`` on CPU-only hosts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import torch

from b12x.norm import torch_rmsnorm
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization.mxfp8._fused_rmsnorm_mxfp8 import (
    FUSED_RMSNORM_MXFP8_MAX_K,
    FUSED_RMSNORM_MXFP8_MIN_K,
    allocate_fused_rmsnorm_mxfp8_outputs,
    compile_fused_rmsnorm_mxfp8,
    is_supported,
)

DEFAULT_MODELS = (
    ("qwen4-h2048", 2048),
    ("minimax-m3-h3072", 3072),
    ("llama4-h5120", 5120),
    ("deepseek-h7168", 7168),
)
DEFAULT_MS = (1, 4, 16, 128, 512)


@dataclass
class BenchRow:
    label: str
    m: int
    k: int
    unfused_us: float
    fused_us: float
    speedup: float
    fused_gbps: float
    cos_sim: float
    sf_match: float


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().double().flatten()
    bf = b.detach().cpu().double().flatten()
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item()) / denom


def _unswizzle_mxfp8_scales_cpu(
    scale_swizzled: torch.Tensor, *, m: int, k: int
) -> torch.Tensor:
    groups_k = k // 32
    row_tiles = (m + 127) // 128
    k_tiles = (groups_k + 3) // 4
    s_u8 = scale_swizzled.detach().cpu().view(torch.uint8)
    s_6d = s_u8.reshape(1, row_tiles, k_tiles, 32, 4, 4)[0]
    return s_6d.permute(0, 3, 2, 1, 4).reshape(row_tiles * 128, k_tiles * 4)


def _dequantize_mxfp8_swizzled_cpu(
    q: torch.Tensor, scale_swizzled: torch.Tensor
) -> torch.Tensor:
    q_cpu = q.detach().cpu().float()
    m, k = int(q_cpu.shape[0]), int(q_cpu.shape[1])
    groups_k = k // 32
    sr = _unswizzle_mxfp8_scales_cpu(scale_swizzled, m=m, k=k)[:m, :groups_k]
    exps = sr.to(torch.int32) - 127
    scales = torch.ldexp(torch.ones_like(exps, dtype=torch.float32), exps)
    return (q_cpu.view(m, groups_k, 32) * scales.unsqueeze(-1)).reshape(m, k)


def _time_cold_l2_graph(
    graph: torch.cuda.CUDAGraph,
    *,
    l2_flush: torch.Tensor,
    iters: int,
    stream: torch.cuda.Stream,
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms: list[float] = []
    with torch.cuda.stream(stream):
        for _ in range(iters):
            l2_flush.zero_()
            start.record(stream)
            graph.replay()
            end.record(stream)
            stream.synchronize()
            times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _parse_int_list(raw: str, name: str) -> list[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"--{name} must contain at least one integer")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cold-L2 SM120 CUDA-Graph A/B benchmark for FusedRmsNormMxfp8Kernel."
    )
    parser.add_argument(
        "--ms",
        type=str,
        default=",".join(str(m) for m in DEFAULT_MS),
        help="Comma-separated M row counts (default: 1,4,16,128,512).",
    )
    parser.add_argument(
        "--ks",
        type=str,
        default="",
        help="Optional comma-separated K hidden sizes (default: Qwen4/MiniMax-M3/Llama4/DeepSeek-V4.1).",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument(
        "--use-pdl",
        action="store_true",
        default=False,
        help="Enable SM120 PDL on fused kernel.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate benchmark matrix and contracts on CPU without CUDA.",
    )
    args = parser.parse_args()

    ms = _parse_int_list(args.ms, "ms")
    if args.ks:
        models = [(f"custom-h{k}", k) for k in _parse_int_list(args.ks, "ks")]
    else:
        models = list(DEFAULT_MODELS)

    for label, k in models:
        if not (
            FUSED_RMSNORM_MXFP8_MIN_K <= k <= FUSED_RMSNORM_MXFP8_MAX_K and k % 64 == 0
        ):
            raise ValueError(
                f"Invalid K={k} for {label}: must be in [{FUSED_RMSNORM_MXFP8_MIN_K}, "
                f"{FUSED_RMSNORM_MXFP8_MAX_K}] and divisible by 64"
            )

    if args.dry_run:
        print(
            f"FusedRmsNormMxfp8 Benchmark Dry-Run ({len(models) * len(ms)} cases, "
            f"baseline=torch.add+b12x.norm.torch_rmsnorm+quantize_mxfp8_rows_cute):"
        )
        for label, k in models:
            for m in ms:
                row_tiles = (m + 127) // 128
                k_tiles = (k // 32 + 3) // 4
                bytes_io = m * k * (2 + 2 + 2 + 1) + k * 2 + row_tiles * k_tiles * 512
                print(
                    f"  [OK] {label:18s} M={m:4d} K={k:5d} "
                    f"scale_bytes={row_tiles * k_tiles * 512:7d} est_io={bytes_io / 1e6:7.3f} MB"
                )
        return

    if not torch.cuda.is_available() or not is_supported():
        raise RuntimeError(
            "SM120/SM121 CUDA device required (use --dry-run on CPU hosts)"
        )

    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(
        device.index if device.index is not None else torch.cuda.current_device()
    )
    stream = torch.cuda.Stream(device=device)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)
    eps = 1e-6

    rows: list[BenchRow] = []
    for label, k in models:
        prepared_fused = compile_fused_rmsnorm_mxfp8(
            ordinal,
            k,
            act_dtype="bfloat16",
            weight_dtype="bfloat16",
            scale_layout="swizzled_128x4",
            fuse_residual=True,
            use_pdl=args.use_pdl,
        )
        for m in ms:
            norm_plan = torch_rmsnorm.plan(
                torch_rmsnorm.RMSNormQuery(hidden_size=k), device=device
            )
            gen = torch.Generator(device="cpu").manual_seed(1000 * m + k)
            x = torch.randn((m, k), generator=gen, dtype=torch.bfloat16).to(device)
            residual = torch.randn((m, k), generator=gen, dtype=torch.bfloat16).to(
                device
            )
            weight = (
                (torch.randn((k,), generator=gen) * 0.25 + 1.0)
                .to(torch.bfloat16)
                .to(device)
            )

            outs_fused = allocate_fused_rmsnorm_mxfp8_outputs(
                m,
                k,
                device=device,
                act_dtype=torch.bfloat16,
                scale_layout="swizzled_128x4",
                fuse_residual=True,
            )
            outs_base = allocate_fused_rmsnorm_mxfp8_outputs(
                m,
                k,
                device=device,
                act_dtype=torch.bfloat16,
                scale_layout="swizzled_128x4",
                fuse_residual=True,
                emit_normed=True,
            )
            assert (
                outs_base.residual_out is not None and outs_base.normed_out is not None
            )
            assert outs_fused.residual_out is not None
            res_base = outs_base.residual_out
            norm_base = outs_base.normed_out

            def _run_unfused() -> None:
                torch.add(x, residual, out=res_base)
                torch_rmsnorm.run(
                    res_base, weight, out=norm_base, eps=eps, plan=norm_plan
                )
                quantize_mxfp8_rows_cute(
                    norm_base, outs_base.q_out, None, outs_base.scale_out
                )

            def _run_fused() -> None:
                prepared_fused.run(
                    x, weight, residual=residual, eps=eps, outputs=outs_fused
                )

            with PreparationSession(device=device, autotune=False) as norm_session:
                with torch.cuda.stream(stream):
                    norm_session.prepare(
                        (
                            norm_plan.request(
                                name=f"norm-{label}-{m}",
                                prepare_call=lambda state: PreparedCall(
                                    run=lambda: state.run(
                                        res_base, weight, out=norm_base, eps=eps
                                    ),
                                    output=norm_base,
                                ),
                            ),
                        )
                    )
                    outs_fused.scale_out.fill_(0xFF)
                    outs_base.scale_out.fill_(0xFF)
                    for _ in range(args.warmup):
                        _run_unfused()
                        _run_fused()
                stream.synchronize()

                assert torch.equal(outs_fused.residual_out, res_base), (
                    f"residual_out mismatch for {label} M={m} K={k}"
                )
                assert not bool(
                    (outs_fused.scale_out.view(torch.uint8) == 0xFF).any().item()
                )
                deq_got = _dequantize_mxfp8_swizzled_cpu(
                    outs_fused.q_out, outs_fused.scale_out
                )
                deq_base = _dequantize_mxfp8_swizzled_cpu(
                    outs_base.q_out, outs_base.scale_out
                )
                cos = _cosine_sim(deq_got, deq_base)
                groups_k = k // 32
                unsw_fused = _unswizzle_mxfp8_scales_cpu(outs_fused.scale_out, m=m, k=k)
                unsw_base = _unswizzle_mxfp8_scales_cpu(outs_base.scale_out, m=m, k=k)
                if m < unsw_fused.shape[0]:
                    assert bool((unsw_fused[m:, :] == 0x7F).all().item())
                if groups_k < unsw_fused.shape[1]:
                    assert bool((unsw_fused[:, groups_k:] == 0x7F).all().item())
                sf_m = float(
                    (unsw_fused[:m, :groups_k] == unsw_base[:m, :groups_k])
                    .float()
                    .mean()
                    .item()
                )
                if not (math.isfinite(cos) and cos >= 0.9995 and sf_m >= 0.95):
                    raise AssertionError(
                        f"parity gate failed for {label} M={m} K={k}: "
                        f"cos={cos:.6f}, sf_match={sf_m:.4f}"
                    )

                g_base = torch.cuda.CUDAGraph()
                g_fused = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.stream(stream):
                        with (
                            norm_session.capture(),
                            torch.cuda.graph(g_base, stream=stream),
                        ):
                            _run_unfused()
                        norm_session.freeze()
                        with torch.cuda.graph(g_fused, stream=stream):
                            _run_fused()
                    stream.synchronize()

                    unfused_us = _time_cold_l2_graph(
                        g_base, l2_flush=l2_flush, iters=args.iters, stream=stream
                    )
                    fused_us = _time_cold_l2_graph(
                        g_fused, l2_flush=l2_flush, iters=args.iters, stream=stream
                    )
                finally:
                    g_base.reset()
                    g_fused.reset()

            bytes_io = float(
                m * k * (2 + 2 + 2 + 1)
                + k * 2
                + ((m + 127) // 128) * ((k + 127) // 128) * 512
            )
            gbps = (bytes_io / (fused_us * 1e-6)) / 1e9
            rows.append(
                BenchRow(
                    label=label,
                    m=m,
                    k=k,
                    unfused_us=unfused_us,
                    fused_us=fused_us,
                    speedup=unfused_us / fused_us,
                    fused_gbps=gbps,
                    cos_sim=cos,
                    sf_match=sf_m,
                )
            )

    print(
        f"FusedRmsNormMxfp8 Cold-L2 SM120 CUDA-Graph Benchmark "
        f"(baseline=torch.add+b12x.norm.torch_rmsnorm+quantize_mxfp8_rows_cute, use_pdl={args.use_pdl}):"
    )
    print(
        f"{'Model':18s} {'M':>4s} {'K':>5s} | {'Unfused (us)':>12s} | "
        f"{'Fused (us)':>10s} | {'Speedup':>8s} | {'Eff BW (GB/s)':>13s} | {'Cos':>8s} | {'SF%':>6s}"
    )
    print("-" * 102)
    for r in rows:
        print(
            f"{r.label:18s} {r.m:4d} {r.k:5d} | {r.unfused_us:12.2f} | "
            f"{r.fused_us:10.2f} | {r.speedup:7.2f}x | {r.fused_gbps:13.1f} | "
            f"{r.cos_sim:8.6f} | {r.sf_match * 100.0:5.2f}%"
        )


if __name__ == "__main__":
    main()
