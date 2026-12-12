# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reproducible SM120/SM121 CUDA-graph microbenchmark harness for ``b12x.moe.situ_moe``.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
    python benchmarks/experimental/b12x/benchmark_situ_moe.py

Times multi-replay CUDA graphs (40 replays/graph for M <= 16, 20 for M <= 64,
10 for M <= 1024, 5 for M > 1024) with a 64 MiB cold-L2 flush before each timed
graph launch, covering NVFP4 inline CSF, NVFP4 dense, and MXFP8 across
M in {1..1024} and routing regimes (uniform, skewed32, hot16, same8).
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys

import torch

from b12x._lib.quant.csf_encode import encode_csf_source
from b12x.moe import situ_moe
from b12x.moe.situ_moe._preparation import _COMPILE_VERSION, _situ_pdl_enabled
from b12x.moe.situ_moe._tuning import SituMoeConfig
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _make_routing(
    m: int, top_k: int, num_experts: int, mode: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(42 + m)
    if mode == "uniform":
        ids = torch.stack(
            [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(m)]
        )
    elif mode == "skewed32":
        ids = torch.stack(
            [
                torch.randperm(min(32, num_experts), generator=gen)[:top_k]
                for _ in range(m)
            ]
        )
    elif mode == "hot16":
        ids = torch.stack(
            [
                torch.randperm(min(16, num_experts), generator=gen)[:top_k]
                for _ in range(m)
            ]
        )
    elif mode == "same8":
        ids = (
            torch.arange(top_k, dtype=torch.int64).unsqueeze(0).expand(m, top_k).clone()
        )
    else:
        raise ValueError(f"unknown routing mode {mode!r}")
    weights = torch.softmax(torch.randn((m, top_k), generator=gen), dim=-1)
    return (
        ids.to(torch.int32).to(device).contiguous(),
        weights.to(torch.float32).to(device).contiguous(),
    )


def _time_cuda_graph(
    fn,
    *,
    graph_reps: int,
    warmup: int,
    iters: int,
    l2_flush_buf: torch.Tensor,
) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_reps):
            fn()

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        l2_flush_buf.zero_()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0 / graph_reps)
    return statistics.median(samples_us)


def _measure_csf_vram(e: int, h: int, inter: int, device: torch.device) -> None:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    base = torch.cuda.memory_allocated(device)

    s13_f = (0.25 + 0.15 * torch.rand((e, 2 * inter, h // 16), generator=gen)).to(
        torch.float8_e4m3fn
    )
    s2_f = (0.25 + 0.15 * torch.rand((e, h, inter // 16), generator=gen)).to(
        torch.float8_e4m3fn
    )
    s13_f[:, ::17, ::19] = torch.tensor(12.0, dtype=torch.float8_e4m3fn)
    s2_f[:, ::13, ::11] = torch.tensor(16.0, dtype=torch.float8_e4m3fn)
    s13 = s13_f.view(torch.uint8).to(device).contiguous()
    s2 = s2_f.view(torch.uint8).to(device).contiguous()
    dense_bytes = torch.cuda.memory_allocated(device) - base

    prep13 = situ_moe.prepare_csf_scales(encode_csf_source(s13, quantization="nvfp4"))
    prep2 = situ_moe.prepare_csf_scales(encode_csf_source(s2, quantization="nvfp4"))
    del s13, s2
    torch.cuda.synchronize()
    csf_bytes = torch.cuda.memory_allocated(device) - base
    saved_1 = dense_bytes - csf_bytes
    print(
        f"Resident scale VRAM (1 synthetic layer, E={e}, H={h}, I={inter}): "
        f"dense={dense_bytes:,} B ({dense_bytes / (1024**2):.2f} MiB) -> "
        f"inline CSF={csf_bytes:,} B ({csf_bytes / (1024**2):.2f} MiB), "
        f"delta=-{saved_1:,} B (-{saved_1 / (1024**2):.2f} MiB; "
        f"x20 layers = -{20 * saved_1 / (1024**2):.2f} MiB)"
    )
    del prep13, prep2
    torch.cuda.empty_cache()


def _bench_small_task_builder(
    e: int, device: torch.device, l2_flush_buf: torch.Tensor
) -> None:
    import cutlass
    from b12x._lib.compiler import (
        KernelCompileSpec,
        compile as b12x_compile,
        run_compiled,
    )
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe.situ_moe._prefill import SituSmallPrefillBuildTasksKernel
    from b12x.moe.situ_moe._preparation import _fake_operand, _kernel_operand

    print("\n--- Parallel SituSmallPrefillBuildTasksKernel (E=128, BM=16) ---")
    for r in (64, 512):
        bm = 16
        max_tasks = (r + bm - 1) // bm + e
        ids = torch.randint(0, e, (r,), dtype=torch.int32, device=device)
        counts = torch.empty((e,), dtype=torch.int32, device=device)
        rows = torch.empty((e, r), dtype=torch.int32, device=device)
        task_exp = torch.empty((max_tasks,), dtype=torch.int32, device=device)
        task_beg = torch.empty((max_tasks,), dtype=torch.int32, device=device)
        stream = current_cuda_stream()
        prog = b12x_compile(
            SituSmallPrefillBuildTasksKernel(e, r, bm, max_tasks),
            _fake_operand(cutlass.Int32, 1, 4),
            _fake_operand(cutlass.Int32, 1, 4),
            _fake_operand(cutlass.Int32, 2, 4),
            _fake_operand(cutlass.Int32, 1, 4),
            _fake_operand(cutlass.Int32, 1, 4),
            cutlass.Int32(r),
            stream,
            compile_spec=KernelCompileSpec.from_key(
                "moe.situ_moe.bench_small_build_tasks",
                _COMPILE_VERSION,
                (e, r, bm, max_tasks),
            ),
        )
        ops = (
            _kernel_operand(ids, cutlass.Int32, 4),
            _kernel_operand(counts, cutlass.Int32, 4),
            _kernel_operand(rows, cutlass.Int32, 4),
            _kernel_operand(task_exp, cutlass.Int32, 4),
            _kernel_operand(task_beg, cutlass.Int32, 4),
            cutlass.Int32(r),
        )
        us = _time_cuda_graph(
            lambda: run_compiled(prog, (*ops, current_cuda_stream())),
            graph_reps=100,
            warmup=5,
            iters=15,
            l2_flush_buf=l2_flush_buf,
        )
        print(f"  R={r:3d}: {us:6.2f} us/launch (100 replays/graph)")


def _default_cases(
    *, skip_prefill: bool, include_4096: bool
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    nvfp4_cases = [
        (1, "uniform"),
        (1, "skewed32"),
        (2, "skewed32"),
        (4, "uniform"),
        (8, "hot16"),
        (16, "hot16"),
        (16, "same8"),
    ]
    mxfp8_cases = [
        (1, "uniform"),
        (2, "uniform"),
        (4, "skewed32"),
        (8, "hot16"),
        (16, "same8"),
    ]
    if not skip_prefill:
        prefill = [
            (32, "uniform"),
            (64, "skewed32"),
            (128, "hot16"),
            (256, "uniform"),
            (512, "uniform"),
            (1024, "uniform"),
        ]
        if include_4096:
            prefill.append((4096, "uniform"))
        nvfp4_cases.extend(prefill)
        mxfp8_cases.extend(prefill)
    return nvfp4_cases, mxfp8_cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=2304)
    parser.add_argument("--intermediate", type=int, default=1152)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=11)
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--include-4096", action="store_true")
    parser.add_argument("--skip-vram", action="store_true")
    parser.add_argument("--skip-task-builder", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    pdl_decode = _situ_pdl_enabled(device, SituMoeConfig(use_decode_kernel=True))
    pdl_bm64 = _situ_pdl_enabled(
        device, SituMoeConfig(use_decode_kernel=False, prefill_tile_m=64)
    )
    print(
        f"GPU: {gpu_name} | HEAD: {_git_head()} | PDL: decode/BM<=32={pdl_decode}, BM>=64={pdl_bm64} "
        f"(B12X_SITU_MOE_PDL={os.environ.get('B12X_SITU_MOE_PDL', 'default')}) | "
        f"E={args.num_experts}, H={args.hidden}, I={args.intermediate}, top_k={args.top_k}"
    )
    l2_flush_buf = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=device)

    if not args.skip_vram:
        _measure_csf_vram(args.num_experts, args.hidden, args.intermediate, device)
    if not args.skip_task_builder:
        _bench_small_task_builder(args.num_experts, device, l2_flush_buf)

    e, h, inter, top_k = args.num_experts, args.hidden, args.intermediate, args.top_k
    nvfp4_cases, mxfp8_cases = _default_cases(
        skip_prefill=args.skip_prefill, include_4096=args.include_4096
    )

    # 1. NVFP4 inline CSF vs dense
    gen = torch.Generator(device="cpu").manual_seed(1234)
    w13_n = torch.randint(
        0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, generator=gen
    ).to(device)
    w2_n = torch.randint(
        0, 256, (e, h, inter // 2), dtype=torch.uint8, generator=gen
    ).to(device)
    s13_f = (0.25 + 0.15 * torch.rand((e, 2 * inter, h // 16), generator=gen)).to(
        torch.float8_e4m3fn
    )
    s2_f = (0.25 + 0.15 * torch.rand((e, h, inter // 16), generator=gen)).to(
        torch.float8_e4m3fn
    )
    s13_f[:, ::17, ::19] = torch.tensor(12.0, dtype=torch.float8_e4m3fn)
    s2_f[:, ::13, ::11] = torch.tensor(16.0, dtype=torch.float8_e4m3fn)
    s13_n = s13_f.view(torch.uint8).to(device).contiguous()
    s2_n = s2_f.view(torch.uint8).to(device).contiguous()
    prep13_csf = situ_moe.prepare_csf_scales(
        encode_csf_source(s13_n, quantization="nvfp4")
    )
    prep2_csf = situ_moe.prepare_csf_scales(
        encode_csf_source(s2_n, quantization="nvfp4")
    )
    g13_n = torch.cat([torch.full((e,), 0.08), torch.full((e,), 1.0)]).to(device)
    g2_n = torch.cat([torch.full((e,), 0.08), torch.full((e,), 1.0)]).to(device)

    print(
        "\n--- NVFP4 inline CSF vs dense (multi-replay CUDA graph, single pre-graph L2 flush, median us) ---"
    )
    print(
        f"{'M':>5s} {'Routing':>10s} {'Path':>14s} {'CSF (us)':>10s} {'Dense (us)':>12s} {'CSF/Dense':>10s}"
    )
    for m, routing in nvfp4_cases:
        x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.5
        ids, weights = _make_routing(m, top_k, e, routing, device)
        out = torch.empty_like(x)
        reps = 40 if m <= 16 else (20 if m <= 64 else (10 if m <= 1024 else 5))

        caps_c = situ_moe.Caps(
            device=device,
            weight_format="nvfp4",
            hidden=h,
            intermediate=inter,
            num_experts=e,
            top_k=top_k,
            max_tokens=m,
            has_csf=True,
        )
        plan_c = situ_moe.plan(caps_c)
        caps_d = situ_moe.Caps(
            device=device,
            weight_format="nvfp4",
            hidden=h,
            intermediate=inter,
            num_experts=e,
            top_k=top_k,
            max_tokens=m,
            has_csf=False,
        )
        plan_d = situ_moe.plan(caps_d)
        with PreparationSession(device=device, autotune=False) as session:
            session.prepare(
                (
                    plan_c.request(
                        name="bench_csf",
                        prepare_call=lambda state: PreparedCall(run=lambda: None),
                    ),
                    plan_d.request(
                        name="bench_dense",
                        prepare_call=lambda state: PreparedCall(run=lambda: None),
                    ),
                )
            )
            cfg = require_prepared(plan_c, "moe.situ_moe").config
            path_str = (
                "SIMT decode"
                if cfg.use_decode_kernel
                else f"TC BM={cfg.prefill_tile_m}"
            )
            sc_c = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in plan_c.scratch_specs()
            ]
            b_c = situ_moe.bind(
                plan_c,
                scratch=sc_c,
                x=x,
                ids=ids,
                weights=weights,
                w13=w13_n,
                s13=prep13_csf,
                w2=w2_n,
                s2=prep2_csf,
                output=out,
                g13=g13_n,
                g2=g2_n,
            )
            us_c = _time_cuda_graph(
                lambda: situ_moe.run(b_c),
                graph_reps=reps,
                warmup=args.warmup,
                iters=args.iters,
                l2_flush_buf=l2_flush_buf,
            )

            sc_d = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in plan_d.scratch_specs()
            ]
            b_d = situ_moe.bind(
                plan_d,
                scratch=sc_d,
                x=x,
                ids=ids,
                weights=weights,
                w13=w13_n,
                s13=s13_n,
                w2=w2_n,
                s2=s2_n,
                output=out,
                g13=g13_n,
                g2=g2_n,
            )
            us_d = _time_cuda_graph(
                lambda: situ_moe.run(b_d),
                graph_reps=reps,
                warmup=args.warmup,
                iters=args.iters,
                l2_flush_buf=l2_flush_buf,
            )
        print(
            f"{m:5d} {routing:>10s} {path_str:>14s} {us_c:10.2f} {us_d:12.2f} {us_c / us_d:10.3f}x"
        )

    del w13_n, w2_n, s13_n, s2_n, prep13_csf, prep2_csf, g13_n, g2_n
    torch.cuda.empty_cache()

    # 2. MXFP8
    gen = torch.Generator(device="cpu").manual_seed(5678)
    w13_m = (
        (torch.randn((e, 2 * inter, h), generator=gen) * 100.0)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .contiguous()
    )
    w2_m = (
        (torch.randn((e, h, inter), generator=gen) * 100.0)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(device)
        .contiguous()
    )
    s13_m = situ_moe.prepare_mxfp8_scale(
        torch.randint(
            116, 124, (e, 2 * inter, h // 32), dtype=torch.uint8, generator=gen
        ).to(device),
        num_experts=e,
        rows=2 * inter,
        k=h,
    )
    s2_m = situ_moe.prepare_mxfp8_scale(
        torch.randint(
            116, 124, (e, h, inter // 32), dtype=torch.uint8, generator=gen
        ).to(device),
        num_experts=e,
        rows=h,
        k=inter,
    )

    print(
        "\n--- MXFP8 (multi-replay CUDA graph, single pre-graph L2 flush, median us) ---"
    )
    print(f"{'M':>5s} {'Routing':>10s} {'Path':>14s} {'MXFP8 (us)':>12s}")
    for m, routing in mxfp8_cases:
        x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.5
        ids, weights = _make_routing(m, top_k, e, routing, device)
        out = torch.empty_like(x)
        reps = 40 if m <= 16 else (20 if m <= 64 else (10 if m <= 1024 else 5))

        caps_m = situ_moe.Caps(
            device=device,
            weight_format="mxfp8",
            hidden=h,
            intermediate=inter,
            num_experts=e,
            top_k=top_k,
            max_tokens=m,
        )
        plan_m = situ_moe.plan(caps_m)
        with PreparationSession(device=device, autotune=False) as session:
            session.prepare(
                (
                    plan_m.request(
                        name="bench_mxfp8",
                        prepare_call=lambda state: PreparedCall(run=lambda: None),
                    ),
                )
            )
            cfg = require_prepared(plan_m, "moe.situ_moe").config
            path_str = (
                "SIMT decode"
                if cfg.use_decode_kernel
                else f"TC BM={cfg.prefill_tile_m}"
            )
            sc_m = [
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in plan_m.scratch_specs()
            ]
            b_m = situ_moe.bind(
                plan_m,
                scratch=sc_m,
                x=x,
                ids=ids,
                weights=weights,
                w13=w13_m,
                s13=s13_m,
                w2=w2_m,
                s2=s2_m,
                output=out,
            )
            us_m = _time_cuda_graph(
                lambda: situ_moe.run(b_m),
                graph_reps=reps,
                warmup=args.warmup,
                iters=args.iters,
                l2_flush_buf=l2_flush_buf,
            )
        print(f"{m:5d} {routing:>10s} {path_str:>14s} {us_m:12.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
