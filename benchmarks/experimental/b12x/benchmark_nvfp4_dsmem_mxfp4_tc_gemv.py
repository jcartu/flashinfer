#!/usr/bin/env python3
"""Reproducible SM120 cold-L2 CUDA-graph benchmark for NVFP4 DSMEM split-K and MXFP4 A16 TC-GEMV."""

from __future__ import annotations

import argparse
import torch

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
    compile_nvfp4_tc_gemv,
    nvfp4_tc_gemv_workspace_bytes,
)
from b12x.preparation import PreparationSession, PreparedCall


def _make_nvfp4(n: int, k: int, device: torch.device):
    codes = torch.randint(0, 16, (n, k), device=device, dtype=torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    scales = (torch.rand(n, k // 16, device=device) * 2 + 0.0625).to(
        torch.float8_e4m3fn
    )
    storage = swizzle_block_scale(scales)
    gscale = torch.tensor([0.125], dtype=torch.float32, device=device)
    return packed, storage, gscale


def _make_mxfp4(n: int, k: int, device: torch.device):
    codes = torch.randint(0, 16, (n, k), device=device, dtype=torch.uint8)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    scales = torch.randint(122, 130, (n, k // 32), device=device, dtype=torch.uint8)
    storage = swizzle_block_scale(scales)
    return blockscaled.pack_weight(packed, storage, recipe="mxfp4"), packed, storage


def _bench_graph(
    fn, *, warmup: int = 20, iters: int = 200, flush_bytes: int = 128 << 20
) -> float:
    flush = torch.empty(flush_bytes // 4, dtype=torch.int32, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        flush.zero_()
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    times.sort()
    graph.reset()
    return times[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=120)
    args = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = device.index

    print(
        f"Device: {torch.cuda.get_device_name(ordinal)} (cc={torch.cuda.get_device_capability(ordinal)})"
    )

    print("\n=== Part 1: NVFP4 TC-GEMV Split-K L2 vs DSMEM (tile_n=16) ===")
    print(f"{'Shape':<22} {'sk':>3} {'L2 (us)':>10} {'DSMEM (us)':>11} {'Speedup':>9}")
    for m, n, k, sk in [
        (1, 512, 4096, 4),
        (4, 512, 4096, 4),
        (8, 512, 4096, 4),
        (1, 1024, 5120, 4),
        (8, 1024, 5120, 4),
        (1, 2048, 5120, 2),
        (8, 2048, 5120, 2),
        (1, 512, 8192, 4),
    ]:
        packed, storage, gscale = _make_nvfp4(n, k, device)
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
        ws = torch.empty(
            nvfp4_tc_gemv_workspace_bytes(m, n, sk, 16),
            dtype=torch.uint8,
            device=device,
        )
        fn_l2 = compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, 16, use_dsmem=False)
        fn_dsmem = compile_nvfp4_tc_gemv(ordinal, n, k, k, m, sk, 4, 16, use_dsmem=True)
        t_l2 = _bench_graph(
            lambda: fn_l2(
                x,
                packed,
                storage,
                gscale,
                out,
                ws,
                None,
                torch.cuda.current_stream().cuda_stream,
            ),
            iters=args.iters,
        )
        t_ds = _bench_graph(
            lambda: fn_dsmem(
                x,
                packed,
                storage,
                gscale,
                out,
                None,
                None,
                torch.cuda.current_stream().cuda_stream,
            ),
            iters=args.iters,
        )
        print(
            f"M={m:<2} N={n:<5} K={k:<5} {sk:>3} {t_l2:>10.2f} {t_ds:>11.2f} {t_l2 / t_ds:>8.2f}x"
        )

    print("\n=== Part 2: MXFP4 Quantized W4A4 vs Native A16 TC-GEMV ===")
    print(
        f"{'Shape':<22} {'A16 cfg (N/sk/dsmem)':<22} "
        f"{'W4A4 (us)':>10} {'A16 TC (us)':>12} {'Speedup':>9}"
    )
    for m, n, k in [
        (1, 512, 4096),
        (1, 4096, 4096),
        (1, 14336, 4096),
        (4, 4096, 4096),
        (8, 4096, 4096),
        (16, 4096, 4096),
        (32, 4096, 4096),
        (64, 4096, 4096),
    ]:
        weight, _, _ = _make_mxfp4(n, k, device)
        x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
        q_w4a4 = blockscaled.query_from_call(
            x, weight, out=out, activation_mode="quantized"
        )
        q_a16 = blockscaled.query_from_call(x, weight, out=out, activation_mode="a16")
        p_w4a4 = blockscaled.plan(q_w4a4)
        p_a16 = blockscaled.plan(q_a16)
        with PreparationSession(
            device=device, autotune=False, compile_workers=2
        ) as sess:
            sess.prepare(
                (
                    p_w4a4.request(
                        name="w4a4",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                    p_a16.request(
                        name="a16",
                        prepare_call=lambda _st: PreparedCall(run=lambda: None),
                    ),
                )
            )
            a16_state = p_a16.prepared.state
            a16_cfg = a16_state.config
            a16_dsmem = bool(
                getattr(a16_state.programs.get("gemm"), "use_dsmem", False)
            )
            mode_tag = (
                "direct" if a16_cfg.split_k == 1 else ("dsmem" if a16_dsmem else "l2")
            )
            cfg_desc = f"N{a16_cfg.tile_n}/sk{a16_cfg.split_k}/{mode_tag}"
            t_q = _bench_graph(
                lambda: blockscaled.mm(x, weight, out=out, plan=p_w4a4),
                iters=args.iters,
            )
            t_a = _bench_graph(
                lambda: blockscaled.mm(x, weight, out=out, plan=p_a16), iters=args.iters
            )
            print(
                f"M={m:<2} N={n:<5} K={k:<5} {cfg_desc:<22} "
                f"{t_q:>10.2f} {t_a:>12.2f} {t_q / t_a:>8.2f}x"
            )


if __name__ == "__main__":
    main()
