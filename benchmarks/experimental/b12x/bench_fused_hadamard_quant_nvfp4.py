# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-Graph Warm/Cold-L2 benchmark & outlier-SNR proof for fused Hadamard -> NVFP4."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any

import torch

from b12x.quantization._fused_hadamard_quant_nvfp4 import (
    SUPPORTED_BLOCK_SIZES,
    compile_fused_hadamard_quant_nvfp4,
    fused_hadamard_quant_nvfp4,
    is_supported,
    nvfp4_packed_cols,
    nvfp4_scale_shape,
)
from b12x.quantization._fused_hadamard_quant_nvfp4_reference import (
    dequantize_nvfp4_reference,
    fused_hadamard_quant_nvfp4_reference,
    walsh_hadamard_transform_reference,
)

DEFAULT_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 1536),
    (64, 4096),
    (256, 4096),
    (1024, 4096),
    (4096, 4096),
    (1024, 8192),
)
_FALLBACK_L2_FLUSH_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class BenchRow:
    m: int
    n: int
    block_size: int
    dtype: str
    scale_layout: str
    apply_rms_norm: bool
    l2_mode: str
    l2_flush_bytes: int
    fused_us: float | None
    eager_us: float | None
    shipping_us: float | None
    shipping_status: str
    speedup_vs_eager: float | None
    speedup_vs_shipping: float | None


def _parse_shapes(raw: str | None) -> list[tuple[int, int]]:
    if not raw:
        return list(DEFAULT_SHAPES)
    out: list[tuple[int, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.lower().split("x")
        if len(parts) != 2:
            raise ValueError(f"Expected MxN shape token, got {item!r}")
        out.append((int(parts[0]), int(parts[1])))
    if not out:
        raise ValueError("No valid shapes provided")
    return out


def resolve_l2_flush_bytes(override_bytes: int) -> int:
    if override_bytes > 0:
        return int(override_bytes)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        l2 = int(getattr(props, "L2_cache_size", 0) or 0)
        if l2 > 0:
            return max(l2 * 2, 128 * 1024 * 1024)
    return _FALLBACK_L2_FLUSH_BYTES


def _reference(
    x: torch.Tensor,
    *,
    block_size: int,
    residual: torch.Tensor | None,
    apply_rms_norm: bool,
    weight: torch.Tensor | None,
    signs: torch.Tensor | None,
    global_scale: torch.Tensor | float | None,
    eps: float,
    scale_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return fused_hadamard_quant_nvfp4_reference(
        x,
        block_size=block_size,
        residual=residual,
        apply_rms_norm=apply_rms_norm,
        weight=weight,
        signs=signs,
        global_scale=global_scale,
        eps=eps,
        scale_layout=scale_layout,
    )


def _unfused(
    x: torch.Tensor,
    *,
    block_size: int,
    residual: torch.Tensor | None,
    apply_rms_norm: bool,
    weight: torch.Tensor | None,
    signs: torch.Tensor | None,
    global_scale: torch.Tensor | float | None,
    eps: float,
    scale_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype eager PyTorch WHT (+ optional RMSNorm) + NVFP4 baseline."""
    h = x if residual is None else (x + residual)
    if apply_rms_norm:
        h_f32 = h.to(torch.float32)
        rstd = torch.rsqrt((h_f32 * h_f32).mean(dim=-1, keepdim=True) + eps)
        y = (h_f32 * rstd).to(x.dtype)
        if weight is not None:
            y = (y.to(torch.float32) * weight.to(torch.float32)).to(x.dtype)
    else:
        y = h
    if signs is not None:
        s_vec = (
            signs.repeat(y.shape[1] // block_size)
            if signs.shape[0] == block_size
            else signs
        )
        y = (y.to(torch.float32) * s_vec.to(torch.float32)).to(x.dtype)
    return fused_hadamard_quant_nvfp4_reference(
        y,
        block_size=block_size,
        global_scale=global_scale,
        scale_layout=scale_layout,
    )


def run_outlier_snr_proof(
    *,
    m: int = 64,
    n: int = 1024,
    outlier_stride: int = 64,
    outlier_scale: float = 15.0,
    device: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare Naive NVFP4 vs Hadamard-Rotated NVFP4 on channel-outlier activations.

    Uses the canonical two-level NVFP4 tensor ``global_scale = (448 * 6) / amax``
    and measures peak dynamic-range compression (``global_amax`` reduction),
    peak block-16 crest factor, shared non-outlier channel SQNR (the normal
    channels sharing 16-element blocks with outlier channels), and total SQNR.
    """
    from b12x._lib.intrinsics.constants import FLOAT4_E2M1_MAX, FLOAT8_E4M3_MAX
    from b12x._lib.intrinsics.reference import fp4_quantize_values_torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, n), generator=gen, dtype=torch.float32)
    outlier_cols = torch.arange(0, n, outlier_stride)
    x[:, outlier_cols] *= outlier_scale
    x_bf16 = x.to(dtype=torch.bfloat16, device=device)
    x_ref = x_bf16.to(torch.float32)

    shared_cols: list[int] = []
    for c in outlier_cols.tolist():
        shared_cols.extend(range(c + 1, min(c + 16, n)))
    shared_idx = torch.tensor(shared_cols, device=x_ref.device, dtype=torch.long)

    def _sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
        sp = float((ref * ref).sum().item())
        ep = float(((est - ref) ** 2).sum().item())
        return 10.0 * math.log10(max(sp, 1e-12) / max(ep, 1e-12))

    def _max_crest(t: torch.Tensor) -> float:
        blk = t.reshape(m, n // 16, 16)
        rms = blk.pow(2).mean(dim=-1).sqrt().clamp_min(1e-6)
        return float((blk.abs().amax(dim=-1) / rms).max().item())

    naive_amax = float(x_ref.abs().amax().item())
    naive_gs = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / max(naive_amax, 1e-6)
    blocked = x_ref.reshape(m, n // 16, 16)
    amax = blocked.abs().amax(dim=-1, keepdim=True)
    sf_fp8 = torch.clamp(naive_gs * (amax / FLOAT4_E2M1_MAX), max=FLOAT8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    qscale = sf_fp8.to(torch.float32) / naive_gs
    safe_q = torch.where(
        qscale != 0.0,
        blocked / torch.where(qscale != 0.0, qscale, torch.ones_like(qscale)),
        torch.zeros_like(blocked),
    )
    naive_deq = (
        fp4_quantize_values_torch(
            torch.clamp(safe_q, -FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX)
        )
        * qscale
    ).reshape(m, n)

    naive_total_sqnr = _sqnr_db(x_ref, naive_deq)
    naive_shared_sqnr = _sqnr_db(x_ref[:, shared_idx], naive_deq[:, shared_idx])
    naive_crest = _max_crest(x_ref)

    sign_bits = torch.randint(0, 2, (n,), generator=gen, dtype=torch.int64)
    signs = torch.where(sign_bits == 0, -1.0, 1.0).to(
        dtype=torch.bfloat16, device=device
    )

    results: list[dict[str, Any]] = []
    for block_size in SUPPORTED_BLOCK_SIZES:
        rot_ref = walsh_hadamard_transform_reference(
            x_ref * signs.to(torch.float32), block_size=block_size
        )
        rot_amax = float(rot_ref.abs().amax().item())
        rot_gs = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / max(rot_amax, 1e-6)
        q, sf = fused_hadamard_quant_nvfp4_reference(
            x_bf16,
            block_size=block_size,
            signs=signs,
            global_scale=rot_gs,
            scale_layout="linear",
        )
        deq = dequantize_nvfp4_reference(
            q,
            sf,
            global_scale=rot_gs,
            scale_layout="linear",
            invert_hadamard_block_size=block_size,
            signs=signs,
        )
        total_sqnr = _sqnr_db(x_ref, deq)
        shared_sqnr = _sqnr_db(x_ref[:, shared_idx], deq[:, shared_idx])
        rot_crest = _max_crest(rot_ref)
        results.append(
            {
                "block_size": block_size,
                "global_amax": round(rot_amax, 3),
                "amax_reduction": round(naive_amax / max(rot_amax, 1e-6), 3),
                "max_block_crest": round(rot_crest, 3),
                "shared_normal_sqnr_db": round(shared_sqnr, 3),
                "shared_normal_gain_db": round(shared_sqnr - naive_shared_sqnr, 3),
                "total_sqnr_db": round(total_sqnr, 3),
            }
        )

    return {
        "m": m,
        "n": n,
        "outlier_stride": outlier_stride,
        "outlier_scale": outlier_scale,
        "naive_nvfp4": {
            "global_amax": round(naive_amax, 3),
            "max_block_crest": round(naive_crest, 3),
            "shared_normal_sqnr_db": round(naive_shared_sqnr, 3),
            "total_sqnr_db": round(naive_total_sqnr, 3),
        },
        "hadamard_nvfp4": results,
    }


def _time_cuda_graph(
    fn,
    *,
    warmup: int,
    iters: int,
    l2_flush_buf: torch.Tensor | None,
) -> float:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(max(warmup, 2)):
            fn()
    torch.cuda.synchronize()

    kernel_graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(kernel_graph, stream=stream):
            fn()
    torch.cuda.synchronize()

    flush_graph: torch.cuda.CUDAGraph | None = None
    if l2_flush_buf is not None:
        flush_graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(flush_graph, stream=stream):
                l2_flush_buf.zero_()
        torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    try:
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                if flush_graph is not None:
                    flush_graph.replay()
                kernel_graph.replay()
            for start, end in zip(starts, ends, strict=True):
                if flush_graph is not None:
                    flush_graph.replay()
                start.record(stream)
                kernel_graph.replay()
                end.record(stream)
        stream.synchronize()
        samples_us = [
            float(start.elapsed_time(end)) * 1000.0
            for start, end in zip(starts, ends, strict=True)
        ]
        return float(statistics.median(samples_us))
    finally:
        kernel_graph.reset()
        if flush_graph is not None:
            flush_graph.reset()


def _run_shape_gpu(
    *,
    m: int,
    n: int,
    block_size: int,
    dtype: torch.dtype,
    scale_layout: str,
    apply_rms_norm: bool,
    with_signs: bool,
    warmup: int,
    iters: int,
    l2_flush_bytes: int,
    l2_mode: str,
    use_pdl: bool,
) -> BenchRow:
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(1000 + m * 13 + n)
    x = torch.randn((m, n), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    res = torch.randn((m, n), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    res_out = torch.empty_like(x)
    weight = (
        torch.randn((n,), generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        if apply_rms_norm
        else None
    )
    signs = (
        torch.where(torch.randint(0, 2, (n,), generator=gen) == 0, -1.0, 1.0).to(
            device=device, dtype=dtype
        )
        if with_signs
        else None
    )
    gs = torch.tensor([1.0], dtype=torch.float32, device=device)
    out_q = torch.empty((m, nvfp4_packed_cols(n)), dtype=torch.uint8, device=device)
    out_sf = torch.empty(
        nvfp4_scale_shape(m, n, scale_layout=scale_layout),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    l2_buf = (
        torch.empty((l2_flush_bytes,), dtype=torch.uint8, device=device)
        if l2_flush_bytes > 0
        else None
    )

    compile_fused_hadamard_quant_nvfp4(
        hidden_size=n,
        block_size=block_size,
        dtype=dtype,
        apply_rms_norm=apply_rms_norm,
        has_residual=True,
        write_residual_out=True,
        has_weight=weight is not None,
        has_signs=signs is not None,
        has_global_scale_ptr=True,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=False,
        device=device,
    )

    def _run_fused() -> None:
        fused_hadamard_quant_nvfp4(
            x,
            block_size=block_size,
            residual=res,
            residual_out=res_out,
            apply_rms_norm=apply_rms_norm,
            weight=weight,
            signs=signs,
            global_scale=gs,
            out_q=out_q,
            out_sf=out_sf,
            scale_layout=scale_layout,
            use_pdl=use_pdl,
            fast_math=False,
        )

    def _run_eager() -> None:
        _unfused(
            x,
            block_size=block_size,
            residual=res,
            apply_rms_norm=apply_rms_norm,
            weight=weight,
            signs=signs,
            global_scale=gs,
            eps=1.0e-6,
            scale_layout=scale_layout,
        )

    fused_us = _time_cuda_graph(
        _run_fused, warmup=warmup, iters=iters, l2_flush_buf=l2_buf
    )
    eager_us = _time_cuda_graph(
        _run_eager, warmup=warmup, iters=iters, l2_flush_buf=l2_buf
    )

    shipping_us: float | None = None
    shipping_status = "unavailable"
    if (
        dtype is torch.bfloat16
        and scale_layout == "swizzled"
        and m % 128 == 0
        and n % 128 == 0
    ):
        try:
            from b12x.quantization.nvfp4._impl import (
                allocate_bf16_to_fp4_tma_outputs,
                compile_bf16_to_fp4_tma,
            )
            from b12x.quantization.nvfp4._tuning import (
                TUNING as NVFP4_TUNING,
                Nvfp4QuantizationQuery,
            )

            liveness = NVFP4_TUNING.default_config(
                Nvfp4QuantizationQuery(dtype="bfloat16", rows=m, columns=n),
                None,
            ).liveness_strategy
            ship_launch = compile_bf16_to_fp4_tma(m, n, liveness_strategy=liveness)
            ship_out = allocate_bf16_to_fp4_tma_outputs(m, n, device=device)

            def _run_shipping() -> None:
                h = x + res
                res_out.copy_(h)
                if apply_rms_norm:
                    hf = h.to(torch.float32)
                    rstd = torch.rsqrt((hf * hf).mean(dim=-1, keepdim=True) + 1.0e-6)
                    y = hf * rstd
                    if weight is not None:
                        y = y * weight.to(torch.float32)
                else:
                    y = h.to(torch.float32)
                if signs is not None:
                    y = y * signs.to(torch.float32)
                y_rot = walsh_hadamard_transform_reference(y, block_size=block_size).to(
                    torch.bfloat16
                )
                ship_launch(y_rot, gs, ship_out.packed_a_flat, ship_out.scale_flat)

            shipping_us = _time_cuda_graph(
                _run_shipping, warmup=warmup, iters=iters, l2_flush_buf=l2_buf
            )
            shipping_status = "ok"
        except Exception as exc:
            shipping_status = f"error:{type(exc).__name__}"

    return BenchRow(
        m=m,
        n=n,
        block_size=block_size,
        dtype="bf16" if dtype is torch.bfloat16 else "fp16",
        scale_layout=scale_layout,
        apply_rms_norm=apply_rms_norm,
        l2_mode=l2_mode,
        l2_flush_bytes=l2_flush_bytes,
        fused_us=round(fused_us, 3),
        eager_us=round(eager_us, 3),
        shipping_us=None if shipping_us is None else round(shipping_us, 3),
        shipping_status=shipping_status,
        speedup_vs_eager=round(eager_us / max(fused_us, 1e-6), 3),
        speedup_vs_shipping=(
            None if shipping_us is None else round(shipping_us / max(fused_us, 1e-6), 3)
        ),
    )


def _format_summary_table(payload: dict[str, Any]) -> str:
    """Render a compact human-readable benchmark summary table for stdout."""
    header = (
        f"{'mode':<5} {'shape':<11} {'blk':>3} {'dtype':<5} {'layout':<8} "
        f"{'fused_us':>9} {'eager_us':>9} {'ship_us':>9} "
        f"{'vs_eager':>9} {'vs_ship':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in payload["rows"]:
        shape_s = f"{row['m']}x{row['n']}"
        fused_s = "-" if row["fused_us"] is None else f"{row['fused_us']:.2f}"
        eager_s = "-" if row["eager_us"] is None else f"{row['eager_us']:.2f}"
        ship_s = "-" if row["shipping_us"] is None else f"{row['shipping_us']:.2f}"
        vs_e = (
            "-"
            if row["speedup_vs_eager"] is None
            else f"{row['speedup_vs_eager']:.2f}x"
        )
        vs_s = (
            "-"
            if row["speedup_vs_shipping"] is None
            else f"{row['speedup_vs_shipping']:.2f}x"
        )
        lines.append(
            f"{row['l2_mode']:<5} {shape_s:<11} {row['block_size']:>3} "
            f"{row['dtype']:<5} {row['scale_layout']:<8} "
            f"{fused_s:>9} {eager_s:>9} {ship_s:>9} {vs_e:>9} {vs_s:>8}"
        )
    if "outlier_snr_proof" in payload:
        proof = payload["outlier_snr_proof"]
        naive = proof["naive_nvfp4"]
        lines.append("")
        lines.append(
            f"Outlier-SNR proof ({proof['m']}x{proof['n']}, "
            f"1/{proof['outlier_stride']} channels at {proof['outlier_scale']:.0f}x): "
            f"Naive NVFP4 global_amax={naive['global_amax']:.2f}, "
            f"crest={naive['max_block_crest']:.2f}, "
            f"shared_normal_SQNR={naive['shared_normal_sqnr_db']:.2f} dB, "
            f"total_SQNR={naive['total_sqnr_db']:.2f} dB"
        )
        for item in proof["hadamard_nvfp4"]:
            lines.append(
                f"  WHT block={item['block_size']:>3}: "
                f"amax={item['global_amax']:.2f} ({item['amax_reduction']:.2f}x lower), "
                f"crest={item['max_block_crest']:.2f}, "
                f"shared_normal_SQNR={item['shared_normal_sqnr_db']:.2f} dB "
                f"({item['shared_normal_gain_db']:+.2f} dB), "
                f"total_SQNR={item['total_sqnr_db']:.2f} dB"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Benchmark SM120 fused Walsh-Hadamard (+ optional RMSNorm) -> NVFP4."
    )
    parser.add_argument("--shapes", type=str, default=None)
    parser.add_argument(
        "--block-size", type=int, default=64, choices=SUPPORTED_BLOCK_SIZES
    )
    parser.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16"))
    parser.add_argument(
        "--scale-layout", type=str, default="swizzled", choices=("swizzled", "linear")
    )
    parser.add_argument("--apply-rms-norm", action="store_true")
    parser.add_argument("--with-signs", action="store_true")
    parser.add_argument("--use-pdl", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--outlier-proof", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    if args.warmup < 0 or args.iters <= 0 or args.l2_flush_bytes < 0:
        parser.error(
            "warmup and flush bytes must be nonnegative and iters must be positive"
        )
    shapes = _parse_shapes(args.shapes)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    warm_bytes = 0
    cold_bytes = 0
    if args.cold_l2:
        cold_bytes = (
            (args.l2_flush_bytes or _FALLBACK_L2_FLUSH_BYTES)
            if args.dry_run
            else resolve_l2_flush_bytes(args.l2_flush_bytes)
        )

    modes = [("warm", warm_bytes)]
    if args.cold_l2:
        modes.append(("cold", cold_bytes))

    if args.dry_run:
        rows = [
            asdict(
                BenchRow(
                    m=m,
                    n=n,
                    block_size=args.block_size,
                    dtype=args.dtype,
                    scale_layout=args.scale_layout,
                    apply_rms_norm=args.apply_rms_norm,
                    l2_mode=l2_mode,
                    l2_flush_bytes=flush_b,
                    fused_us=None,
                    eager_us=None,
                    shipping_us=None,
                    shipping_status=(
                        "ok"
                        if (
                            args.dtype == "bf16"
                            and args.scale_layout == "swizzled"
                            and m % 128 == 0
                            and n % 128 == 0
                        )
                        else "unavailable"
                    ),
                    speedup_vs_eager=None,
                    speedup_vs_shipping=None,
                )
            )
            for l2_mode, flush_b in modes
            for m, n in shapes
        ]
        payload: dict[str, Any] = {
            "dry_run": True,
            "fast_math": False,
            "warm_l2_flush_bytes": warm_bytes,
            "cold_l2_flush_bytes": cold_bytes,
            "rows": rows,
        }
    else:
        if not is_supported():
            raise RuntimeError("SM120/SM121 CUDA device required for live benchmark")
        rows = [
            asdict(
                _run_shape_gpu(
                    m=m,
                    n=n,
                    block_size=args.block_size,
                    dtype=dtype,
                    scale_layout=args.scale_layout,
                    apply_rms_norm=args.apply_rms_norm,
                    with_signs=args.with_signs,
                    warmup=args.warmup,
                    iters=args.iters,
                    l2_flush_bytes=flush_b,
                    l2_mode=l2_mode,
                    use_pdl=args.use_pdl,
                )
            )
            for l2_mode, flush_b in modes
            for m, n in shapes
        ]
        payload = {
            "dry_run": False,
            "fast_math": False,
            "warm_l2_flush_bytes": warm_bytes,
            "cold_l2_flush_bytes": cold_bytes,
            "rows": rows,
        }

    if args.outlier_proof:
        payload["outlier_snr_proof"] = run_outlier_snr_proof(
            device="cpu" if args.dry_run or not torch.cuda.is_available() else "cuda"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(_format_summary_table(payload))
    return payload


if __name__ == "__main__":
    main()
