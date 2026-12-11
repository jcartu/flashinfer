"""SM120 CUDA-Graph A/B benchmark for FusedActMxfp8Kernel.

Compares single-launch FusedActMxfp8Kernel (silu_and_mul / gelu_and_mul /
swigluoai / relu2 + inline block-32 MXFP8 E4M3/UE8M0 128x4 swizzled
quantization + SM120 PDL, defaulting to fast_math=False to match library
default) against:
  1. In-repo single-launch b12x.quantization.mxfp8.swiglu_quantize_rows on the
     overlapping silu_and_mul and swigluoai rows (sq_us / vs_sq).
  2. Multi-kernel eager PyTorch FFN activation writing BF16 into act_buf +
     b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute (eager_q_us / vs_eager).
"""

from __future__ import annotations

import argparse
import math
import statistics
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.math import align_up
from b12x.quantization.mxfp8._fused_act_mxfp8 import (
    _SWIGLUOAI_DEFAULT_ALPHA,
    _SWIGLUOAI_DEFAULT_BETA,
    _SWIGLUOAI_DEFAULT_LIMIT,
    compile_fused_act_mxfp8,
    fused_act_mxfp8_input_width,
    fused_act_mxfp8_scale_shape,
    fused_act_mxfp8_supported,
    is_supported,
    launch_fused_act_mxfp8,
)


@dataclass(frozen=True)
class BenchShape:
    name: str
    activation: str
    intermediate_size: int


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("qwen4-silu-i6144", "silu_and_mul", 6144),
    BenchShape("gemma4-gelu-i8192", "gelu_and_mul", 8192),
    BenchShape("minimax-oai-i3072", "swigluoai", 3072),
    BenchShape("nemotron-r2-i4096", "relu2", 4096),
    BenchShape("deepseek-silu-i14336", "silu_and_mul", 14336),
)


def _unswizzle_mxfp8_scales(
    scale_flat: torch.Tensor, *, rows_pad: int, k_tiles: int
) -> torch.Tensor:
    """Unswizzle flat 128x4 UE8M0 storage into [rows_pad, k_tiles * 4] uint8."""
    return (
        scale_flat.view(torch.uint8)
        .reshape(rows_pad // 128, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows_pad, k_tiles * 4)
    )


def _unfused_act_bf16(
    x: torch.Tensor,
    *,
    activation: str,
    inter: int,
    g_f32: torch.Tensor,
    u_f32: torch.Tensor,
    tmp_f32: torch.Tensor,
    act_out: torch.Tensor,
) -> None:
    """Allocation-free multi-kernel eager PyTorch FFN activation writing BF16 into act_out."""
    if activation == "silu_and_mul":
        g_f32.copy_(x[:, :inter])
        u_f32.copy_(x[:, inter:])
        torch.sigmoid(g_f32, out=tmp_f32)
        g_f32.mul_(tmp_f32).mul_(u_f32)
        act_out.copy_(g_f32)
    elif activation == "gelu_and_mul":
        g_f32.copy_(x[:, :inter])
        u_f32.copy_(x[:, inter:])
        torch.mul(g_f32, g_f32, out=tmp_f32)
        tmp_f32.mul_(g_f32).mul_(0.044715).add_(g_f32).mul_(0.7978845608028654)
        torch.tanh(tmp_f32, out=tmp_f32)
        tmp_f32.add_(1.0).mul_(0.5).mul_(g_f32).mul_(u_f32)
        act_out.copy_(tmp_f32)
    elif activation == "swigluoai":
        g_f32.copy_(x[:, :inter])
        u_f32.copy_(x[:, inter:])
        g_f32.clamp_(max=_SWIGLUOAI_DEFAULT_LIMIT)
        u_f32.clamp_(min=-_SWIGLUOAI_DEFAULT_LIMIT, max=_SWIGLUOAI_DEFAULT_LIMIT)
        u_f32.add_(_SWIGLUOAI_DEFAULT_BETA)
        torch.mul(g_f32, _SWIGLUOAI_DEFAULT_ALPHA, out=tmp_f32)
        torch.sigmoid(tmp_f32, out=tmp_f32)
        g_f32.mul_(tmp_f32).mul_(u_f32)
        act_out.copy_(g_f32)
    else:
        g_f32.copy_(x)
        g_f32.clamp_(min=0.0)
        g_f32.mul_(g_f32)
        act_out.copy_(g_f32)


def _time_interleaved_after_sweep(
    graphs: tuple[torch.cuda.CUDAGraph, ...],
    sweep_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
    stream: torch.cuda.Stream,
) -> tuple[float, ...]:
    """Return median latency in microseconds per graph after buffer zero-fill sweep."""
    samples: list[list[float]] = [[] for _ in graphs]
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            for g in graphs:
                sweep_buf.zero_()
                g.replay()
        stream.synchronize()

        for _ in range(iters):
            events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            for g in graphs:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                sweep_buf.zero_()
                e0.record(stream)
                g.replay()
                e1.record(stream)
                events.append((e0, e1))
            stream.synchronize()
            for idx, (e0, e1) in enumerate(events):
                samples[idx].append(e0.elapsed_time(e1) * 1000.0)
    return tuple(statistics.median(s) for s in samples)


def _classify_regime(m: int, rows_pad: int, inter: int) -> str:
    """Distinguish pure-fusion from rows/K-column 0x7F padding work."""
    groups_k = inter // 32
    k_padded = (groups_k % 4) != 0
    if m == rows_pad and not k_padded:
        return "pure-fusion"
    if m < rows_pad and not k_padded:
        return "fusion+pad128"
    if m == rows_pad and k_padded:
        return "fusion+padK"
    return "fusion+pad128K"


def run_benchmark(
    *,
    shapes: tuple[BenchShape, ...],
    ms: tuple[int, ...],
    warmup: int,
    iters: int,
    l2_flush_mib: int,
    fast_math: bool,
    use_pdl: bool,
    dry_run: bool,
) -> None:
    if dry_run:
        print(
            f"# DRY RUN: verifying FusedActMxfp8Kernel contracts "
            f"(fast_math={fast_math}, use_pdl={use_pdl})"
        )
        for shape in shapes:
            for m in ms:
                ok = fused_act_mxfp8_supported(
                    m=m,
                    intermediate_size=shape.intermediate_size,
                    activation=shape.activation,
                    scale_layout="swizzled_128x4",
                )
                if not ok:
                    raise RuntimeError(
                        f"Unsupported benchmark shape {shape.name} M={m}"
                    )
                in_w = fused_act_mxfp8_input_width(
                    shape.activation, shape.intermediate_size
                )
                sf_shape = fused_act_mxfp8_scale_shape(
                    m, shape.intermediate_size, scale_layout="swizzled_128x4"
                )
                regime = _classify_regime(m, align_up(m, 128), shape.intermediate_size)
                has_sq = shape.activation in ("silu_and_mul", "swigluoai")
                print(
                    f"  {shape.name:22s} M={m:4d} x=({m},{in_w}) "
                    f"q=({m},{shape.intermediate_size}) sf={sf_shape} "
                    f"regime={regime:14s} sq_arm={'yes' if has_sq else 'no ':3s} [OK]"
                )
        return

    if not torch.cuda.is_available() or not is_supported():
        raise RuntimeError(
            "Blackwell SM12x CUDA device with Cutlass DSL >= 4.6 required unless --dry-run is set"
        )

    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
    from b12x.quantization.mxfp8 import (
        dequantize_mxfp8_rows_torch,
        swiglu_quantize_rows,
    )

    dev_ord = int(torch.cuda.current_device())
    device = torch.device("cuda", dev_ord)
    stream = torch.cuda.Stream(device=device)
    sweep_buf = torch.empty(
        (l2_flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device=device
    )

    min_cos = 0.999 if fast_math else 0.9995
    min_sf_match = 0.95 if fast_math else 0.97
    max_rel_l2 = 0.05 if fast_math else 0.02

    print(
        "# Baselines: eager_q_us = multi-kernel eager PyTorch + quantize_mxfp8_rows_cute; "
        "sq_us = in-repo single-launch swiglu_quantize_rows (silu_and_mul/swigluoai); "
        f"fast_math={fast_math}, use_pdl={use_pdl}, "
        f"median after {l2_flush_mib} MiB buffer zero-fill sweep"
    )
    print(
        f"{'shape':22s} {'M':>4s} {'sf_M':>5s} {'regime':>14s} "
        f"{'eager_q_us':>10s} {'sq_us':>8s} {'fused_us':>9s} "
        f"{'vs_eager':>8s} {'vs_sq':>7s} "
        f"{'cos':>9s} {'rel_l2':>8s} {'sf_match':>8s} {'fp8_m':>7s}"
    )

    max_bench_m = max(ms)
    for shape in shapes:
        inter = shape.intermediate_size
        in_w = fused_act_mxfp8_input_width(shape.activation, inter)
        has_sq = shape.activation in ("silu_and_mul", "swigluoai")
        # Compile ONE dynamic-grid bundle per shape (reused across all M with zero over-launch).
        bundle = compile_fused_act_mxfp8(
            max_m=max_bench_m,
            intermediate_size=inter,
            activation=shape.activation,
            scale_layout="swizzled_128x4",
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )
        for m in ms:
            rows_pad = align_up(m, 128)
            groups_k = inter // 32
            k_tiles = (groups_k + 3) // 4
            sf_shape = fused_act_mxfp8_scale_shape(m, inter)
            gen = torch.Generator(device=device)
            gen.manual_seed(12345 + m * 17 + inter)

            x = torch.randn(
                (m, in_w), dtype=torch.bfloat16, device=device, generator=gen
            )
            g_f32 = torch.empty((m, inter), dtype=torch.float32, device=device)
            u_f32 = torch.empty((m, inter), dtype=torch.float32, device=device)
            tmp_f32 = torch.empty((m, inter), dtype=torch.float32, device=device)
            act_buf = torch.empty((m, inter), dtype=torch.bfloat16, device=device)

            q_base = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
            sf_base = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
            q_fused = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
            sf_fused = torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
            q_sq = (
                torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=device)
                if has_sq
                else None
            )
            sf_sq = (
                torch.full(sf_shape, 0x33, dtype=torch.uint8, device=device)
                if has_sq
                else None
            )

            sq_kwargs = (
                dict(
                    limit=float("inf"),
                    swiglu_alpha=1.0,
                    swiglu_beta=0.0,
                    expected_m=m,
                    release_dependents=use_pdl,
                    write_scale_rows=False,
                )
                if shape.activation == "silu_and_mul"
                else dict(
                    limit=_SWIGLUOAI_DEFAULT_LIMIT,
                    swiglu_alpha=_SWIGLUOAI_DEFAULT_ALPHA,
                    swiglu_beta=_SWIGLUOAI_DEFAULT_BETA,
                    expected_m=m,
                    release_dependents=use_pdl,
                    write_scale_rows=False,
                )
            )

            stream.wait_stream(torch.cuda.current_stream(device))

            with torch.cuda.stream(stream):
                _unfused_act_bf16(
                    x,
                    activation=shape.activation,
                    inter=inter,
                    g_f32=g_f32,
                    u_f32=u_f32,
                    tmp_f32=tmp_f32,
                    act_out=act_buf,
                )
                quantize_mxfp8_rows_cute(act_buf, q_base, None, sf_base.reshape(-1))
                launch_fused_act_mxfp8(
                    x,
                    q_fused,
                    sf_fused,
                    activation=shape.activation,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    compiled=bundle,
                )
                if has_sq:
                    assert q_sq is not None and sf_sq is not None
                    swiglu_quantize_rows(x, q_sq, None, sf_sq.reshape(-1), **sq_kwargs)
            stream.synchronize()

            g_base = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_base, stream=stream):
                _unfused_act_bf16(
                    x,
                    activation=shape.activation,
                    inter=inter,
                    g_f32=g_f32,
                    u_f32=u_f32,
                    tmp_f32=tmp_f32,
                    act_out=act_buf,
                )
                quantize_mxfp8_rows_cute(act_buf, q_base, None, sf_base.reshape(-1))

            g_fused = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fused, stream=stream):
                launch_fused_act_mxfp8(
                    x,
                    q_fused,
                    sf_fused,
                    activation=shape.activation,
                    fast_math=fast_math,
                    use_pdl=use_pdl,
                    compiled=bundle,
                )

            g_sq: torch.cuda.CUDAGraph | None = None
            if has_sq:
                assert q_sq is not None and sf_sq is not None
                g_sq = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_sq, stream=stream):
                    swiglu_quantize_rows(x, q_sq, None, sf_sq.reshape(-1), **sq_kwargs)

            # Mutate x after capture and poison payloads with E4M3 NaN (0x7F) and scales with 0x33
            # so any unwritten payload region or stale warmup output fails closed immediately.
            with torch.cuda.stream(stream):
                x.copy_(
                    torch.randn(
                        (m, in_w), dtype=torch.bfloat16, device=device, generator=gen
                    )
                )
                q_base.view(torch.uint8).fill_(0x7F)
                sf_base.fill_(0x33)
                q_fused.view(torch.uint8).fill_(0x7F)
                sf_fused.fill_(0x33)
                if g_sq is not None:
                    assert q_sq is not None and sf_sq is not None
                    q_sq.view(torch.uint8).fill_(0x7F)
                    sf_sq.fill_(0x33)
                g_base.replay()
                g_fused.replay()
                if g_sq is not None:
                    g_sq.replay()
            stream.synchronize()

            sf_fused_lin = _unswizzle_mxfp8_scales(
                sf_fused, rows_pad=rows_pad, k_tiles=k_tiles
            )
            sf_base_lin = _unswizzle_mxfp8_scales(
                sf_base, rows_pad=rows_pad, k_tiles=k_tiles
            )

            # Fail-closed end-to-end parity verification via b12x dequantize_mxfp8_rows_torch.
            dq_fused = dequantize_mxfp8_rows_torch(
                q_fused, sf_fused_lin[:m, :groups_k].unsqueeze(0)
            )
            dq_base = dequantize_mxfp8_rows_torch(
                q_base, sf_base_lin[:m, :groups_k].unsqueeze(0)
            )
            if not bool(torch.isfinite(dq_fused).all().item()):
                raise RuntimeError(
                    f"{shape.name}(M={m}): non-finite element in replayed fused MXFP8 payload"
                )
            if not bool(torch.isfinite(dq_base).all().item()):
                raise RuntimeError(
                    f"{shape.name}(M={m}): non-finite element in replayed baseline MXFP8 payload"
                )
            cos = float(
                F.cosine_similarity(
                    dq_fused.reshape(1, -1), dq_base.reshape(1, -1)
                ).item()
            )
            denom = float(torch.linalg.vector_norm(dq_base).clamp(min=1e-6).item())
            rel_l2 = float(torch.linalg.vector_norm(dq_fused - dq_base).item()) / denom
            if not math.isfinite(cos) or cos < min_cos:
                raise RuntimeError(
                    f"{shape.name}(M={m}): dequantized MXFP8 cosine {cos:.6f} < {min_cos}"
                )
            if not math.isfinite(rel_l2) or rel_l2 > max_rel_l2:
                raise RuntimeError(
                    f"{shape.name}(M={m}): dequantized MXFP8 rel_l2 {rel_l2:.6f} > {max_rel_l2}"
                )
            sf_match = float(
                (sf_fused_lin[:m, :groups_k] == sf_base_lin[:m, :groups_k])
                .float()
                .mean()
                .item()
            )
            fp8_match = float(
                (q_fused.view(torch.uint8) == q_base.view(torch.uint8))
                .float()
                .mean()
                .item()
            )
            if not math.isfinite(sf_match) or sf_match < min_sf_match:
                raise RuntimeError(
                    f"{shape.name}(M={m}): UE8M0 scale byte match {sf_match:.4f} < {min_sf_match}"
                )
            if m < rows_pad and not bool(torch.all(sf_fused_lin[m:] == 0x7F).item()):
                raise RuntimeError(
                    f"{shape.name}(M={m}): padded scale rows [{m}, {rows_pad}) != 0x7F"
                )
            if groups_k < k_tiles * 4 and not bool(
                torch.all(sf_fused_lin[:m, groups_k:] == 0x7F).item()
            ):
                raise RuntimeError(
                    f"{shape.name}(M={m}): padded K scale columns [{groups_k}, {k_tiles * 4}) != 0x7F"
                )

            if g_sq is not None:
                assert q_sq is not None and sf_sq is not None
                sf_sq_lin = _unswizzle_mxfp8_scales(
                    sf_sq, rows_pad=rows_pad, k_tiles=k_tiles
                )
                dq_sq = dequantize_mxfp8_rows_torch(
                    q_sq, sf_sq_lin[:m, :groups_k].unsqueeze(0)
                )
                cos_sq = float(
                    F.cosine_similarity(
                        dq_fused.reshape(1, -1), dq_sq.reshape(1, -1)
                    ).item()
                )
                if not math.isfinite(cos_sq) or cos_sq < min_cos:
                    raise RuntimeError(
                        f"{shape.name}(M={m}): fused vs swiglu_quantize_rows cosine {cos_sq:.6f} < {min_cos}"
                    )
                t_base, t_sq, t_fused = _time_interleaved_after_sweep(
                    (g_base, g_sq, g_fused),
                    sweep_buf,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                )
                sq_s = f"{t_sq:8.2f}"
                vs_sq_s = f"{(t_sq / t_fused if t_fused > 0 else 0.0):6.3f}x"
            else:
                t_base, t_fused = _time_interleaved_after_sweep(
                    (g_base, g_fused),
                    sweep_buf,
                    warmup=warmup,
                    iters=iters,
                    stream=stream,
                )
                sq_s = f"{'n/a':>8s}"
                vs_sq_s = f"{'n/a':>7s}"

            speedup = t_base / t_fused if t_fused > 0 else 0.0
            regime = _classify_regime(m, rows_pad, inter)
            print(
                f"{shape.name:22s} {m:4d} {rows_pad:5d} {regime:>14s} "
                f"{t_base:10.2f} {sq_s} {t_fused:9.2f} "
                f"{speedup:7.3f}x {vs_sq_s} "
                f"{cos:9.6f} {rel_l2:8.5f} {sf_match:8.4f} {fp8_match:7.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU contract verification only"
    )
    parser.add_argument("--ms", type=str, default="1,4,16,128,512")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument(
        "--l2-flush-mib",
        type=int,
        default=256,
        help="Buffer zero-fill sweep size in MiB before each replay (default 256)",
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Opt into fast_math exp/tanh in activation (default False matches library default)",
    )
    parser.add_argument("--no-pdl", action="store_true")
    args = parser.parse_args()
    ms = tuple(int(x.strip()) for x in args.ms.split(",") if x.strip())
    run_benchmark(
        shapes=DEFAULT_SHAPES,
        ms=ms,
        warmup=args.warmup,
        iters=args.iters,
        l2_flush_mib=args.l2_flush_mib,
        fast_math=args.fast_math,
        use_pdl=not args.no_pdl,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
