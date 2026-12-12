# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-Graph benchmark for ``FusedLayerNormQuantMxfp6Kernel`` (Warm-L2 & Cold-L2).

Compares:
1. Single-launch ``fused_layer_norm_quant_mxfp6`` (SM120 CuTe-DSL).
2. Copy-free native-dtype eager PyTorch LayerNorm + MXFP6 quantize.
3. Pre-warmed shipping ``b12x.quantization.mxfp6`` TMA quantizer unfused baseline
   (for supported BF16 swizzled ``M % 128 == 0, N % 128 == 0`` shapes).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from typing import Any

import torch
import torch.nn.functional as F

from b12x.quantization._fused_layer_norm_quant_mxfp6 import (
    MXFP6_BLOCK_SIZE,
    compile_fused_layer_norm_quant_mxfp6,
    fused_layer_norm_quant_mxfp6,
    is_supported,
    mxfp6_packed_cols,
    mxfp6_scale_shape,
)
from b12x.quantization._fused_layer_norm_quant_mxfp6_reference import (
    _e3m2_midpoints,
    _quantize_e3m2_rne_codes,
    _swizzle_scales_ref,
    _ue8m0_from_amax_ref,
    fused_layer_norm_quant_mxfp6_reference,
)
from b12x._lib.fp6 import pack_fp6_codes_tensor
from benchmarks.experimental.b12x.common import (
    _FALLBACK_L2_FLUSH_BYTES,
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)

DEFAULT_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 1536),
    (64, 3072),
    (256, 3072),
    (1024, 3072),
    (1024, 4096),
    (4096, 4096),
)


def _reference(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference FP32 anchor-shifted LayerNorm -> MXFP6."""
    out = fused_layer_norm_quant_mxfp6_reference(
        x,
        residual=residual,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
        scale_layout=scale_layout,
    )
    return out[0], out[1]


def _unfused_norm_native(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Copy-free native-dtype LayerNorm (+ residual/affine/AdaLN) without repeat_interleave."""
    m, n = x.shape
    h = x + residual if residual is not None else x
    y = F.layer_norm(h, (n,), weight=weight, bias=bias, eps=eps)
    if scale is not None or shift is not None:
        cond_rows = scale.shape[0] if scale is not None else shift.shape[0]
        seq_len = m // cond_rows
        y_3d = y.view(cond_rows, seq_len, n)
        if scale is not None:
            y_3d = y_3d * (1.0 + scale[:, None, :])
        if shift is not None:
            y_3d = y_3d + shift[:, None, :]
        y = y_3d.reshape(m, n)
    return y


def _unfused(
    x: torch.Tensor,
    *,
    midpoints: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype eager PyTorch LayerNorm + MXFP6 quantize."""
    y = _unfused_norm_native(
        x,
        residual=residual,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
    )
    m, n = y.shape
    groups = n // MXFP6_BLOCK_SIZE
    blocked = y.to(torch.float32).reshape(m, groups, MXFP6_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1)
    sf_u8, inv_scale = _ue8m0_from_amax_ref(amax)
    scaled = (blocked * inv_scale.unsqueeze(-1)).reshape(m, n)
    codes = _quantize_e3m2_rne_codes(scaled, midpoints)
    q = pack_fp6_codes_tensor(codes).contiguous()
    sf = (
        _swizzle_scales_ref(sf_u8) if scale_layout == "swizzled" else sf_u8.contiguous()
    )
    return q, sf


@dataclass
class BenchRow:
    m: int
    n: int
    dtype: str
    scale_layout: str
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
        m_s, n_s = item.lower().split("x")
        out.append((int(m_s), int(n_s)))
    return out


def _run_shape_gpu(
    *,
    m: int,
    n: int,
    dtype: torch.dtype,
    scale_layout: str,
    warmup: int,
    iters: int,
    l2_flush_bytes: int,
    l2_mode: str,
    use_pdl: bool,
) -> BenchRow:
    from b12x.preparation.session import PreparationSession
    from b12x.quantization.mxfp6 import (
        allocate_bf16_to_fp6_tma_outputs,
        compile_bf16_to_fp6_tma,
    )

    device = torch.device("cuda")
    x = torch.randn((m, n), dtype=torch.float32, device=device).to(dtype)
    res = torch.randn((m, n), dtype=torch.float32, device=device).to(dtype)
    w = torch.randn((n,), dtype=torch.float32, device=device).to(dtype)
    b = torch.randn((n,), dtype=torch.float32, device=device).to(dtype)
    batch = 4 if m % 4 == 0 else 1
    sh = torch.randn((batch, n), dtype=torch.float32, device=device).to(dtype)
    sc = torch.randn((batch, n), dtype=torch.float32, device=device).to(dtype) * 0.25

    out_q = torch.empty((m, mxfp6_packed_cols(n)), dtype=torch.uint8, device=device)
    out_sf = torch.empty(
        mxfp6_scale_shape(m, n, scale_layout=scale_layout),
        dtype=torch.uint8,
        device=device,
    )
    res_out = torch.empty_like(x)
    midpoints = _e3m2_midpoints(device)
    flush = make_l2_flush_fn(l2_mode == "cold", l2_flush_bytes)

    # Pre-warm fused kernel and eager baseline before PreparationSession freeze.
    compile_fused_layer_norm_quant_mxfp6(
        hidden_size=n,
        dtype=dtype,
        has_residual=True,
        write_residual_out=True,
        has_weight=True,
        has_bias=True,
        has_shift=True,
        has_scale=True,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=False,
        device=device,
    )
    fused_layer_norm_quant_mxfp6(
        x,
        out_q=out_q,
        out_sf=out_sf,
        residual=res,
        residual_out=res_out,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
        use_pdl=use_pdl,
        fast_math=False,
    )
    _unfused(
        x,
        midpoints=midpoints,
        residual=res,
        weight=w,
        bias=b,
        shift=sh,
        scale=sc,
        scale_layout=scale_layout,
    )

    shipping_launch = None
    shipping_out = None
    shipping_gs = None
    shipping_status = "ok"
    if (
        dtype is torch.bfloat16
        and scale_layout == "swizzled"
        and m % 128 == 0
        and n % 128 == 0
    ):
        shipping_out = allocate_bf16_to_fp6_tma_outputs(
            m, n, device=device, emit="packed", zero_init=True
        )
        shipping_gs = torch.ones((1,), dtype=torch.float32, device=device)
        shipping_launch = compile_bf16_to_fp6_tma(
            m, n, fmt="e3m2", emit="packed", per_row=False
        )
        y_warm = _unfused_norm_native(
            x, residual=res, weight=w, bias=b, shift=sh, scale=sc
        )
        shipping_launch(
            y_warm,
            shipping_gs,
            shipping_out.packed_a_flat,
            shipping_out.scale_flat,
        )
    else:
        shipping_status = "unavailable (requires bf16, swizzled, M%128==0, N%128==0)"

    torch.cuda.synchronize(device)

    with PreparationSession(reclaim_programs=False) as session:
        session.freeze()

        def _fused_fn() -> None:
            fused_layer_norm_quant_mxfp6(
                x,
                out_q=out_q,
                out_sf=out_sf,
                residual=res,
                residual_out=res_out,
                weight=w,
                bias=b,
                shift=sh,
                scale=sc,
                scale_layout=scale_layout,
                use_pdl=use_pdl,
                fast_math=False,
            )

        def _eager_fn() -> None:
            _unfused(
                x,
                midpoints=midpoints,
                residual=res,
                weight=w,
                bias=b,
                shift=sh,
                scale=sc,
                scale_layout=scale_layout,
            )

        def measure(fn):
            graph = capture_cuda_graph(fn, warmup=warmup)
            try:
                samples = bench_cuda_graph(graph, replays=iters, l2_flush=flush)
                return float(statistics.median(samples["replay_us"]))
            finally:
                graph.reset()

        fused_us = measure(_fused_fn)
        eager_us = measure(_eager_fn)
        shipping_us: float | None = None
        if shipping_launch is not None and shipping_out is not None:

            def _shipping_fn() -> None:
                y = _unfused_norm_native(
                    x, residual=res, weight=w, bias=b, shift=sh, scale=sc
                )
                shipping_launch(
                    y,
                    shipping_gs,
                    shipping_out.packed_a_flat,
                    shipping_out.scale_flat,
                )

            shipping_us = measure(_shipping_fn)

    return BenchRow(
        m=m,
        n=n,
        dtype="bf16" if dtype is torch.bfloat16 else "fp16",
        scale_layout=scale_layout,
        l2_mode=l2_mode,
        l2_flush_bytes=l2_flush_bytes,
        fused_us=fused_us,
        eager_us=eager_us,
        shipping_us=shipping_us,
        shipping_status=shipping_status,
        speedup_vs_eager=(eager_us / fused_us) if fused_us > 0 else None,
        speedup_vs_shipping=(
            (shipping_us / fused_us)
            if shipping_us is not None and fused_us > 0
            else None
        ),
    )


def _format_summary_table(payload: dict[str, Any]) -> str:
    """Render a compact human-readable benchmark summary table for stdout."""
    header = (
        f"{'mode':<5} {'shape':<11} {'dtype':<5} {'layout':<8} "
        f"{'fused_us':>9} {'eager_us':>9} {'ship_us':>9} "
        f"{'vs_eager':>9} {'vs_ship':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in payload["rows"]:
        m_val = row["m"]
        n_val = row["n"]
        shape_s = f"{m_val}x{n_val}"
        fused_val = row["fused_us"]
        eager_val = row["eager_us"]
        ship_val = row["shipping_us"]
        vs_e_val = row["speedup_vs_eager"]
        vs_s_val = row["speedup_vs_shipping"]
        fused_s = "-" if fused_val is None else f"{fused_val:.2f}"
        eager_s = "-" if eager_val is None else f"{eager_val:.2f}"
        ship_s = "-" if ship_val is None else f"{ship_val:.2f}"
        vs_e = "-" if vs_e_val is None else f"{vs_e_val:.2f}x"
        vs_s = "-" if vs_s_val is None else f"{vs_s_val:.2f}x"
        mode_s = row["l2_mode"]
        dtype_s = row["dtype"]
        layout_s = row["scale_layout"]
        lines.append(
            f"{mode_s:<5} {shape_s:<11} {dtype_s:<5} {layout_s:<8} "
            f"{fused_s:>9} {eager_s:>9} {ship_s:>9} {vs_e:>9} {vs_s:>8}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Benchmark FusedLayerNormQuantMxfp6Kernel (Warm-L2 and Cold-L2)."
    )
    parser.add_argument("--shapes", type=str, default=None, help="Comma-separated MxN.")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--scale-layout", choices=("linear", "swizzled"), default="swizzled"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--use-pdl", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    shapes = _parse_shapes(args.shapes)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    warm_bytes = 0
    if args.warmup < 0 or args.iters <= 0 or args.l2_flush_bytes < 0:
        parser.error(
            "warmup and flush bytes must be nonnegative and iters must be positive"
        )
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
                    dtype=args.dtype,
                    scale_layout=args.scale_layout,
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
        rows = []
        for l2_mode, flush_b in modes:
            for m, n in shapes:
                rows.append(
                    asdict(
                        _run_shape_gpu(
                            m=m,
                            n=n,
                            dtype=dtype,
                            scale_layout=args.scale_layout,
                            warmup=args.warmup,
                            iters=args.iters,
                            l2_flush_bytes=flush_b,
                            l2_mode=l2_mode,
                            use_pdl=args.use_pdl,
                        )
                    )
                )
        payload = {
            "dry_run": False,
            "fast_math": False,
            "warm_l2_flush_bytes": warm_bytes,
            "cold_l2_flush_bytes": cold_bytes,
            "rows": rows,
        }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(_format_summary_table(payload))
    return payload


if __name__ == "__main__":
    main()
