"""Cold-L2 SM120 CUDA-Graph A/B benchmark for FusedRmsNormNvfp4Kernel.

Compares single-launch FusedRmsNormNvfp4Kernel (residual-add + RMSNorm +
inline NVFP4 E2M1/UE4M3 128x4 swizzled quantization + PDL) against a
realistic 3-kernel unfused BF16 baseline:
  1. torch.add(x, residual, out=residual_out)
  2. b12x.norm.torch_rmsnorm (single-launch CuTe-DSL BF16 RMSNorm)
  3. b12x Bf16ToFp4TmaKernel (TMA NVFP4 quantizer)

Because Bf16ToFp4TmaKernel requires M % 128 == 0, rows with M < 128 reflect
both kernel/HBM fusion and eliminating mandatory 128-row TMA padding, while
M >= 128 reflects pure fusion speedup. Both tma_M and attribution are printed
explicitly in every row. Defaults to fast_math=False (matching the library
default); pass --fast-math to benchmark fast_math=True.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch

from b12x.norm import torch_rmsnorm
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization.nvfp4._fused_rmsnorm import (
    compile_fused_rmsnorm_nvfp4,
    fused_rmsnorm_nvfp4_scale_shape,
    fused_rmsnorm_nvfp4_supported,
    launch_fused_rmsnorm_nvfp4,
)
from b12x.quantization.nvfp4._impl import (
    allocate_bf16_to_fp4_tma_outputs,
    compile_bf16_to_fp4_tma,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    k: int


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("qwen4-h2048", 2048),
    BenchShape("minimax-m3-h3072", 3072),
    BenchShape("qwen35-h5120", 5120),
    BenchShape("deepseek-v3-h7168", 7168),
)


def _dequant_swizzled_nvfp4(
    fp4_u8: torch.Tensor, scale_flat: torch.Tensor, *, m: int, k: int
) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=fp4_u8.device,
    )
    lo = fp4_u8 & 0x0F
    hi = (fp4_u8 >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(m, k // 16, 16).long()
    vals = lut[nibbles]
    rows_pad = ((m + 127) // 128) * 128
    num_k_groups = k // 64
    sf_bytes = scale_flat.view(torch.uint8).reshape(
        rows_pad // 128, num_k_groups, 32, 4, 4
    )
    sf_lin = sf_bytes.permute(0, 3, 2, 1, 4).reshape(rows_pad, k // 16)[:m]
    scales = sf_lin.contiguous().view(torch.float8_e4m3fn).float()
    return (vals * scales.unsqueeze(-1)).reshape(m, k)


def _time_interleaved_cold_l2(
    g_base: torch.cuda.CUDAGraph,
    g_cand: torch.cuda.CUDAGraph,
    l2_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
) -> tuple[float, float]:
    base_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    base_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    cand_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    cand_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            l2_buf.zero_()
            g_base.replay()
            l2_buf.zero_()
            g_cand.replay()
        for i in range(iters):
            if i % 2 == 0:
                l2_buf.zero_()
                base_starts[i].record(stream)
                g_base.replay()
                base_ends[i].record(stream)

                l2_buf.zero_()
                cand_starts[i].record(stream)
                g_cand.replay()
                cand_ends[i].record(stream)
            else:
                l2_buf.zero_()
                cand_starts[i].record(stream)
                g_cand.replay()
                cand_ends[i].record(stream)

                l2_buf.zero_()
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
    if dry_run:
        print(
            f"[dry-run] Validating FusedRmsNormNvfp4Kernel contracts (fast_math={fast_math})..."
        )
        for shape in shapes:
            for m in ms:
                assert fused_rmsnorm_nvfp4_supported(m=m, k=shape.k), (
                    f"Unsupported shape {shape.name} M={m}"
                )
                sf_shape = fused_rmsnorm_nvfp4_scale_shape(m, shape.k)
                print(
                    f"  [OK] {shape.name:18s} M={m:4d} K={shape.k:4d} scale_shape={sf_shape}"
                )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required unless --dry-run is specified")
    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    if major != 12 or minor not in (0, 1):
        raise RuntimeError(f"SM120/SM121 required, got sm_{major}{minor}")

    props = torch.cuda.get_device_properties(device)
    eff_flush_mib = max(int(l2_flush_mib), 2 * (props.L2_cache_size // (1024 * 1024)))
    l2_buf = torch.empty(
        (eff_flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device
    )
    stream = torch.cuda.Stream(device=device)

    print(
        f"Device: {props.name} (sm_{major}{minor}, L2={props.L2_cache_size // (1024 * 1024)} MiB) | "
        f"L2 flush: {eff_flush_mib} MiB | warmup={warmup}, iters={iters}, fast_math={fast_math}"
    )
    print(
        "Baseline: 3-kernel unfused BF16 (torch.add + b12x.norm.torch_rmsnorm + Bf16ToFp4TmaKernel)"
    )
    print(
        f"{'shape':18s} {'M':>4s} {'tma_M':>5s} {'unfused_us':>10s} {'fused_us':>10s} "
        f"{'speedup':>8s} {'attribution':>14s} {'res_exact':>9s} {'cos':>8s} {'sf_match':>8s}"
    )

    eps = 1e-6
    for shape in shapes:
        k = shape.k
        for m in ms:
            rows_pad = ((m + 127) // 128) * 128
            attribution = "pure-fusion" if m >= 128 else "fusion+pad128"
            with torch.cuda.stream(stream):
                g = torch.Generator(device=device).manual_seed(42 + m + k)
                x = (
                    torch.randn(
                        (m, k), dtype=torch.bfloat16, device=device, generator=g
                    )
                    * 0.7
                ).contiguous()
                res_in = (
                    torch.randn(
                        (m, k), dtype=torch.bfloat16, device=device, generator=g
                    )
                    * 0.5
                ).contiguous()
                w = (
                    torch.randn((k,), dtype=torch.bfloat16, device=device, generator=g)
                    * 0.3
                    + 1.0
                ).contiguous()
                gs = torch.tensor([1.5], dtype=torch.float32, device=device)

                # Unfused 3-kernel BF16 baseline buffers (zero allocator overhead in graph)
                res_out_base = torch.empty_like(res_in)
                normed_pad = torch.zeros(
                    (rows_pad, k), dtype=torch.bfloat16, device=device
                )
                normed_m_view = normed_pad[:m]
                norm_plan = torch_rmsnorm.plan(
                    torch_rmsnorm.query_from_call(
                        res_out_base, w, out=normed_m_view, eps=eps
                    ),
                    device=device,
                )
                tma_outs = allocate_bf16_to_fp4_tma_outputs(rows_pad, k, device=device)
                tma_launch = compile_bf16_to_fp4_tma(
                    rows_pad, k, liveness_strategy="packed"
                )

                # Fused candidate buffers
                res_out_fused = torch.empty_like(res_in)
                fp4_fused = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
                sf_fused = torch.empty(
                    fused_rmsnorm_nvfp4_scale_shape(m, k),
                    dtype=torch.uint8,
                    device=device,
                )
                bundle = compile_fused_rmsnorm_nvfp4(
                    max_m=m,
                    k=k,
                    fuse_residual=True,
                    fast_math=fast_math,
                    device_ordinal=device.index,
                )

            with PreparationSession(device=device, autotune=False) as norm_session:
                with torch.cuda.stream(stream):
                    norm_session.prepare(
                        (
                            norm_plan.request(
                                name="norm",
                                prepare_call=lambda state: PreparedCall(
                                    run=lambda: state.run(
                                        res_out_base,
                                        w,
                                        out=normed_m_view,
                                        eps=eps,
                                    ),
                                    output=normed_m_view,
                                ),
                            ),
                        )
                    )
                    # Warmup + parity check before capture
                    torch.add(x, res_in, out=res_out_base)
                    torch_rmsnorm.run(
                        res_out_base, w, out=normed_m_view, eps=eps, plan=norm_plan
                    )
                    tma_launch(
                        normed_pad, gs, tma_outs.packed_a_flat, tma_outs.scale_flat
                    )
                    launch_fused_rmsnorm_nvfp4(
                        x=x,
                        weight=w,
                        fp4_out=fp4_fused,
                        scale_out=sf_fused,
                        global_scale=gs,
                        residual=res_in,
                        residual_out=res_out_fused,
                        eps=eps,
                        fast_math=fast_math,
                        compiled=bundle,
                    )
                stream.synchronize()
                if not torch.equal(res_out_fused, res_out_base):
                    raise RuntimeError(f"{shape.name}(M={m}): residual_out mismatch")

                g_base = torch.cuda.CUDAGraph()
                g_fused = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    with (
                        norm_session.capture(),
                        torch.cuda.graph(g_base, stream=stream),
                    ):
                        torch.add(x, res_in, out=res_out_base)
                        torch_rmsnorm.run(
                            res_out_base,
                            w,
                            out=normed_m_view,
                            eps=eps,
                            plan=norm_plan,
                        )
                        tma_launch(
                            normed_pad, gs, tma_outs.packed_a_flat, tma_outs.scale_flat
                        )
                    norm_session.freeze()
                    with torch.cuda.graph(g_fused, stream=stream):
                        launch_fused_rmsnorm_nvfp4(
                            x=x,
                            weight=w,
                            fp4_out=fp4_fused,
                            scale_out=sf_fused,
                            global_scale=gs,
                            residual=res_in,
                            residual_out=res_out_fused,
                            eps=eps,
                            fast_math=fast_math,
                            compiled=bundle,
                        )
                    res_out_base.zero_()
                    res_out_fused.zero_()
                    g_base.replay()
                    g_fused.replay()
                stream.synchronize()
                res_exact = bool(torch.equal(res_out_fused, res_out_base))
                if not res_exact:
                    raise RuntimeError(
                        f"{shape.name}(M={m}): graph residual_out mismatch"
                    )

                # Verify fused NVFP4 (data + swizzled scales) matches unfused TMA baseline
                if not torch.isfinite(sf_fused.view(torch.float8_e4m3fn).float()).all():
                    raise RuntimeError(f"{shape.name}(M={m}): non-finite scale_out")
                tma_fp4_m = tma_outs.packed_a_storage[0, :m, :]
                dq_fused = _dequant_swizzled_nvfp4(fp4_fused, sf_fused, m=m, k=k)
                dq_base = _dequant_swizzled_nvfp4(
                    tma_fp4_m, tma_outs.scale_storage, m=m, k=k
                )
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        dq_fused.reshape(1, -1), dq_base.reshape(1, -1)
                    ).item()
                )
                if not math.isfinite(cos) or cos < 0.9995:
                    raise RuntimeError(
                        f"{shape.name}(M={m}): dequantized NVFP4 cosine vs TMA baseline {cos:.6f} < 0.9995"
                    )
                num_k_groups = k // 64
                sf_fused_lin = (
                    sf_fused.view(torch.uint8)
                    .reshape(rows_pad // 128, num_k_groups, 32, 4, 4)
                    .permute(0, 3, 2, 1, 4)
                    .reshape(rows_pad, k // 16)[:m]
                )
                sf_base_lin = (
                    tma_outs.scale_storage.view(torch.uint8)
                    .reshape(rows_pad // 128, num_k_groups, 32, 4, 4)
                    .permute(0, 3, 2, 1, 4)
                    .reshape(rows_pad, k // 16)[:m]
                )
                sf_match = float((sf_fused_lin == sf_base_lin).float().mean().item())
                if not math.isfinite(sf_match) or sf_match < 0.95:
                    raise RuntimeError(
                        f"{shape.name}(M={m}): active-row scale byte match vs TMA baseline {sf_match:.4f} < 0.95"
                    )
                t_base, t_fused = _time_interleaved_cold_l2(
                    g_base, g_fused, l2_buf, warmup=warmup, iters=iters, stream=stream
                )
                speedup = t_base / t_fused if t_fused > 0 else 0.0
                print(
                    f"{shape.name:18s} {m:4d} {rows_pad:5d} {t_base:10.2f} {t_fused:10.2f} "
                    f"{speedup:7.3f}x {attribution:>14s} {str(res_exact):>9s} {cos:8.6f} {sf_match:8.4f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU contract verification only"
    )
    parser.add_argument(
        "--ms", type=str, default="1,4,16,128,512", help="Comma-separated batch sizes"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--l2-flush-mib", type=int, default=256)
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Benchmark fast_math=True (default is False, matching library default)",
    )
    args = parser.parse_args()
    ms = tuple(int(x.strip()) for x in args.ms.split(",") if x.strip())
    run_benchmark(
        shapes=DEFAULT_SHAPES,
        ms=ms,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush_mib=args.l2_flush_mib,
        fast_math=args.fast_math,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
