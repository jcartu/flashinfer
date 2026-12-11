"""Cold-L2 CUDA-Graph A/B benchmark: single-launch persistent NVFP4 MoE FFN vs 4-launch baseline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    compile_nvfp4_decode_tc,
    launch_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_nbytes,
)
from b12x.moe._shared.kernels.nvfp4_persistent_ffn import (
    compile_nvfp4_persistent_ffn,
    launch_nvfp4_persistent_ffn,
    nvfp4_persistent_ffn_alloc_scratch,
    nvfp4_persistent_ffn_scratch_nbytes,
    nvfp4_persistent_ffn_supported,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    num_experts: int
    k: int
    inter: int
    top_k: int


DEFAULT_SHAPES = (
    BenchShape("qwen4-decode", num_experts=128, k=2048, inter=512, top_k=8),
    BenchShape("minimax-m3-decode", num_experts=64, k=3072, inter=1536, top_k=6),
    BenchShape("deepseek-decode", num_experts=64, k=4096, inter=2048, top_k=6),
)


def _approx_unique_weight_bytes(shape: BenchShape, unique_experts: int) -> int:
    # Nominal unique logical weight+scale bytes: W13 + SFB13 + W2 + SFB2
    per_expert = (
        2 * shape.inter * (shape.k // 2)
        + 2 * shape.inter * (shape.k // 16)
        + shape.k * (shape.inter // 2)
        + shape.k * (shape.inter // 16)
    )
    return unique_experts * per_expert


def _verify_parity(actual: torch.Tensor, expected: torch.Tensor, label: str) -> float:
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise RuntimeError(f"{label}: non-finite values detected before timing")
    a_f = actual.float().reshape(-1)
    e_f = expected.float().reshape(-1)
    ref_rms = float(e_f.pow(2).mean().sqrt().item())
    ref_max = float(e_f.abs().max().item())
    max_diff = float((a_f - e_f).abs().max().item())
    if ref_rms > 1.0e-6:
        cos = float(F.cosine_similarity(a_f.unsqueeze(0), e_f.unsqueeze(0)).item())
        if cos < 0.999:
            raise RuntimeError(
                f"{label}: parity failure cos={cos:.6f} < 0.999 (max_diff={max_diff:.5f})"
            )
    tol = max(0.05 * ref_rms, 0.02 * ref_max, 0.0625)
    if max_diff > tol:
        raise RuntimeError(
            f"{label}: parity failure max_diff={max_diff:.5f} > tol={tol:.5f} (ref_rms={ref_rms:.5f}, ref_max={ref_max:.5f})"
        )
    return max_diff


def _time_interleaved_cold_l2(
    g_base: torch.cuda.CUDAGraph,
    g_cand: torch.cuda.CUDAGraph,
    l2_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
) -> tuple[float, float]:
    """Interleave A/B cold-L2 graph replays to eliminate thermal/clock drift bias."""
    base_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    base_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    cand_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    cand_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            l2_buf.add_(1)
            g_base.replay()
            l2_buf.add_(1)
            g_cand.replay()
        stream.synchronize()

        for i in range(iters):
            if i % 2 == 0:
                l2_buf.add_(1)
                base_starts[i].record(stream)
                g_base.replay()
                base_ends[i].record(stream)

                l2_buf.add_(1)
                cand_starts[i].record(stream)
                g_cand.replay()
                cand_ends[i].record(stream)
            else:
                l2_buf.add_(1)
                cand_starts[i].record(stream)
                g_cand.replay()
                cand_ends[i].record(stream)

                l2_buf.add_(1)
                base_starts[i].record(stream)
                g_base.replay()
                base_ends[i].record(stream)
        stream.synchronize()

    base_us = sorted(
        s.elapsed_time(e) * 1000.0 for s, e in zip(base_starts, base_ends, strict=True)
    )
    cand_us = sorted(
        s.elapsed_time(e) * 1000.0 for s, e in zip(cand_starts, cand_ends, strict=True)
    )
    return base_us[iters // 2], cand_us[iters // 2]


def run_benchmark(
    *,
    shapes: tuple[BenchShape, ...],
    ms: tuple[int, ...],
    warmup: int,
    iters: int,
    l2_flush_mib: int,
    fast_math: bool,
    dry_run: bool,
) -> None:
    if iters < 1:
        raise ValueError(f"--iters must be >= 1, got {iters}")
    if warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {warmup}")
    if l2_flush_mib < 1:
        raise ValueError(f"--l2-flush-mib must be >= 1, got {l2_flush_mib}")

    if dry_run:
        print("DRY-RUN contract check (CPU):")
        for shape in shapes:
            for m in ms:
                ok = nvfp4_persistent_ffn_supported(
                    m=m,
                    k=shape.k,
                    inter=shape.inter,
                    top_k=shape.top_k,
                    num_experts=shape.num_experts,
                )
                nbytes = nvfp4_persistent_ffn_scratch_nbytes(
                    m, shape.k, shape.inter, shape.top_k
                )
                if not ok:
                    raise RuntimeError(f"Unsupported shape {shape} at m={m}")
                print(
                    f"  {shape.name:18s} M={m:2d} E={shape.num_experts:3d} "
                    f"H={shape.k:4d} I={shape.inter:4d} K={shape.top_k} "
                    f"scratch={nbytes / 1024.0:7.1f} KiB [OK]"
                )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required when --dry-run is not set")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    l2_mib = max(1, int(props.L2_cache_size) // (1024 * 1024))
    eff_flush_mib = max(int(l2_flush_mib), 2 * l2_mib)
    stream = torch.cuda.Stream(device=device)

    n_i32 = eff_flush_mib * 1024 * 1024 // 4
    with torch.cuda.stream(stream):
        l2_buf = torch.arange(n_i32, dtype=torch.int32, device=device)

    print(
        f"Device: {props.name} (L2={l2_mib} MiB) | "
        f"L2 flush: {eff_flush_mib} MiB | warmup={warmup}, iters={iters}, fast_math={fast_math}"
    )
    print(
        f"{'shape':18s} {'M':>2s} {'uniqE':>5s} {'4launch_us':>10s} "
        f"{'persist_us':>10s} {'speedup':>8s} {'4L_uniqW':>9s} {'P_uniqW':>9s} {'max_diff':>9s}"
    )

    for shape in shapes:
        with torch.cuda.stream(stream):
            g = torch.Generator(device=device)
            g.manual_seed(42)
            w1_fp4 = torch.randint(
                0,
                256,
                (shape.num_experts, 2 * shape.inter, shape.k // 2),
                dtype=torch.uint8,
                device=device,
                generator=g,
            )
            w2_fp4 = torch.randint(
                0,
                256,
                (shape.num_experts, shape.k, shape.inter // 2),
                dtype=torch.uint8,
                device=device,
                generator=g,
            )
            w1_s = swizzle_block_scale(
                torch.empty(
                    (shape.num_experts, 2 * shape.inter, shape.k // 16),
                    dtype=torch.float32,
                    device=device,
                )
                .uniform_(0.25, 1.5, generator=g)
                .to(torch.float8_e4m3fn)
            ).contiguous()
            w2_s = swizzle_block_scale(
                torch.empty(
                    (shape.num_experts, shape.k, shape.inter // 16),
                    dtype=torch.float32,
                    device=device,
                )
                .uniform_(0.25, 1.5, generator=g)
                .to(torch.float8_e4m3fn)
            ).contiguous()
            w1_alpha = torch.full(
                (shape.num_experts,),
                1.0 / (shape.k**0.5),
                dtype=torch.float32,
                device=device,
            )
            w2_alpha = torch.full(
                (shape.num_experts,),
                1.0 / (shape.inter**0.5),
                dtype=torch.float32,
                device=device,
            )
            a1_gs = torch.ones((shape.num_experts,), dtype=torch.float32, device=device)
            a2_gs = torch.ones((shape.num_experts,), dtype=torch.float32, device=device)

        for m in ms:
            with torch.cuda.stream(stream):
                a = (
                    torch.randn(
                        (m, shape.k), dtype=torch.bfloat16, device=device, generator=g
                    )
                    * 0.4
                ).contiguous()
                topk_ids = (
                    torch.stack(
                        [
                            torch.randperm(
                                shape.num_experts, device=device, generator=g
                            )[: shape.top_k]
                            for _ in range(m)
                        ],
                        dim=0,
                    )
                    .to(torch.int32)
                    .contiguous()
                )
                topk_weights = F.softmax(
                    torch.randn(
                        (m, shape.top_k),
                        dtype=torch.float32,
                        device=device,
                        generator=g,
                    ),
                    dim=-1,
                ).contiguous()
                uniq_e = int(torch.unique(topk_ids).numel())

                out_4 = torch.empty((m, shape.k), dtype=torch.bfloat16, device=device)
                out_p = torch.empty((m, shape.k), dtype=torch.bfloat16, device=device)
                scratch_4 = torch.empty(
                    nvfp4_decode_tc_scratch_nbytes(
                        m, shape.k, shape.inter, shape.top_k
                    ),
                    dtype=torch.uint8,
                    device=device,
                )
                scratch_p = nvfp4_persistent_ffn_alloc_scratch(
                    m, shape.k, shape.inter, shape.top_k, device=device
                )

                b_4 = compile_nvfp4_decode_tc(
                    m=m,
                    k=shape.k,
                    inter=shape.inter,
                    top_k=shape.top_k,
                    num_experts=shape.num_experts,
                    fast_math=fast_math,
                    device_ordinal=device.index,
                )
                b_p = compile_nvfp4_persistent_ffn(
                    m=m,
                    k=shape.k,
                    inter=shape.inter,
                    top_k=shape.top_k,
                    num_experts=shape.num_experts,
                    fast_math=fast_math,
                    device_ordinal=device.index,
                )

                launch_nvfp4_decode_tc(
                    a=a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    w1_base=w1_fp4,
                    w1s_base=w1_s,
                    w2_base=w2_fp4,
                    w2s_base=w2_s,
                    w1_alphas=w1_alpha,
                    w2_alphas=w2_alpha,
                    a1_gscale=a1_gs,
                    a2_gscale=a2_gs,
                    scratch=scratch_4,
                    output=out_4,
                    num_experts=shape.num_experts,
                    inter=shape.inter,
                    fast_math=fast_math,
                    compiled=b_4,
                )
                launch_nvfp4_persistent_ffn(
                    a=a,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    w1_base=w1_fp4,
                    w1s_base=w1_s,
                    w2_base=w2_fp4,
                    w2s_base=w2_s,
                    w1_alphas=w1_alpha,
                    w2_alphas=w2_alpha,
                    a1_gscale=a1_gs,
                    a2_gscale=a2_gs,
                    scratch=scratch_p,
                    output=out_p,
                    num_experts=shape.num_experts,
                    inter=shape.inter,
                    fast_math=fast_math,
                    compiled=b_p,
                )
            stream.synchronize()
            _verify_parity(out_p, out_4, f"{shape.name}(M={m}) eager")

            g_4 = torch.cuda.CUDAGraph()
            g_p = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g_4, stream=stream):
                    launch_nvfp4_decode_tc(
                        a=a,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        w1_base=w1_fp4,
                        w1s_base=w1_s,
                        w2_base=w2_fp4,
                        w2s_base=w2_s,
                        w1_alphas=w1_alpha,
                        w2_alphas=w2_alpha,
                        a1_gscale=a1_gs,
                        a2_gscale=a2_gs,
                        scratch=scratch_4,
                        output=out_4,
                        num_experts=shape.num_experts,
                        inter=shape.inter,
                        fast_math=fast_math,
                        compiled=b_4,
                    )
                with torch.cuda.graph(g_p, stream=stream):
                    launch_nvfp4_persistent_ffn(
                        a=a,
                        topk_ids=topk_ids,
                        topk_weights=topk_weights,
                        w1_base=w1_fp4,
                        w1s_base=w1_s,
                        w2_base=w2_fp4,
                        w2s_base=w2_s,
                        w1_alphas=w1_alpha,
                        w2_alphas=w2_alpha,
                        a1_gscale=a1_gs,
                        a2_gscale=a2_gs,
                        scratch=scratch_p,
                        output=out_p,
                        num_experts=shape.num_experts,
                        inter=shape.inter,
                        fast_math=fast_math,
                        compiled=b_p,
                    )
                out_4.fill_(float("nan"))
                out_p.fill_(float("nan"))
                g_4.replay()
                g_p.replay()
            stream.synchronize()
            max_diff = _verify_parity(out_p, out_4, f"{shape.name}(M={m}) graph")

            t4_us, tp_us = _time_interleaved_cold_l2(
                g_4, g_p, l2_buf, warmup=warmup, iters=iters, stream=stream
            )
            bytes_touched = _approx_unique_weight_bytes(shape, uniq_e)
            bw4 = (bytes_touched / (t4_us * 1e-6)) / 1e9
            bwp = (bytes_touched / (tp_us * 1e-6)) / 1e9
            speedup = t4_us / tp_us if tp_us > 0 else 0.0
            print(
                f"{shape.name:18s} {m:2d} {uniq_e:5d} {t4_us:10.2f} "
                f"{tp_us:10.2f} {speedup:7.3f}x {bw4:8.1f}G {bwp:8.1f}G {max_diff:9.5f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU contract verification only"
    )
    parser.add_argument(
        "--ms", type=str, default="1,2,4,8,16", help="Comma-separated batch sizes"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--l2-flush-mib", type=int, default=256)
    parser.add_argument("--no-fast-math", action="store_true")
    args = parser.parse_args()
    ms = tuple(int(x.strip()) for x in args.ms.split(",") if x.strip())
    run_benchmark(
        shapes=DEFAULT_SHAPES,
        ms=ms,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush_mib=args.l2_flush_mib,
        fast_math=not args.no_fast_math,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
