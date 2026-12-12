# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""Warm-L2 and cold-L2 CUDA graph benchmark for the fused DiT MXFP8 bridge."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from typing import Any

import torch
import torch.nn.functional as F

from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8
from b12x.quantization._fused_adaln_gate_residual_quant_mxfp8 import (
    FusedAdaLnGateResidualQuantMxfp8Kernel,
    MXFP8_BLOCK_SIZE,
    compile_fused_adaln_gate_residual_quant_mxfp8,
    fused_adaln_gate_residual_quant_mxfp8,
    mxfp8_scale_nbytes,
    mxfp8_scale_shape,
)
from b12x.quantization._fused_adaln_gate_residual_quant_mxfp8_reference import (
    _pow2_ceil_ue8m0_ref,
    dequantize_mxfp8_reference,
    fused_adaln_gate_residual_quant_mxfp8_reference,
)
from b12x._lib.intrinsics.reference import swizzle_block_scale
from benchmarks.experimental.b12x.common import (
    _FALLBACK_L2_FLUSH_BYTES,
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    rows: int
    width: int
    dtype: str = "bf16"
    norm_mode: str = "rms"
    has_bias_1d: bool = True
    has_weight: bool = True
    has_bias: bool = False
    modulate: bool = True
    batch: int = 1
    scale_layout: str = "swizzled"

    def torch_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.dtype == "bf16" else torch.float16

    def fused_hbm_bytes(self) -> int:
        cond_rows = self.batch if self.modulate else 0
        reads = self.rows * self.width * 4 + self.batch * self.width * 2
        reads += (
            self.width
            * 2
            * (int(self.has_bias_1d) + int(self.has_weight) + int(self.has_bias))
        )
        reads += cond_rows * self.width * 4
        writes = self.rows * self.width * 3
        writes += mxfp8_scale_nbytes(
            self.rows, self.width, scale_layout=self.scale_layout
        )
        return reads + writes


DEFAULT_CASES = (
    BenchCase("tail_m7_d32_linear", 7, 32, norm_mode="layer", scale_layout="linear"),
    BenchCase("tail_m64_d96", 64, 96, batch=4),
    BenchCase("tail_m256_d160", 256, 160, norm_mode="layer", batch=4),
    BenchCase("dit_m256_d1536", 256, 1536, batch=4),
    BenchCase("dit_m1024_d2560", 1024, 2560, norm_mode="layer", batch=4),
    BenchCase("dit_m1024_d3072", 1024, 3072, batch=4),
    BenchCase("dit_m4096_d3840", 4096, 3840, norm_mode="layer", batch=4),
    BenchCase("dit_m4096_d4096", 4096, 4096, batch=4),
    BenchCase("dit_m8192_d5120_fp16", 8192, 5120, dtype="fp16", batch=8),
)


def _reference(residual, sublayer, gate, **kwargs):
    return fused_adaln_gate_residual_quant_mxfp8_reference(
        residual, sublayer, gate, **kwargs
    )


def _norm_stage(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    bias_1d: torch.Tensor | None,
    residual_out: torch.Tensor,
    norm_mode: str,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    next_scale: torch.Tensor | None,
    next_shift: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    rows, width = int(residual.shape[0]), int(residual.shape[1])
    if rows == 0:
        return residual_out
    gate_rows = int(gate.shape[0])
    if gate_rows == rows:
        gate_view = gate
        sublayer_view = sublayer
    else:
        sequence = rows // gate_rows
        gate_view = gate[:, None, :]
        sublayer_view = sublayer.view(gate_rows, sequence, width)
    joined = sublayer_view + bias_1d if bias_1d is not None else sublayer_view
    torch.addcmul(
        residual.view_as(joined), gate_view, joined, out=residual_out.view_as(joined)
    )
    if norm_mode == "rms":
        y = F.rms_norm(residual_out, (width,), weight=weight, eps=eps)
        if bias is not None:
            y = y + bias
    else:
        y = F.layer_norm(residual_out, (width,), weight, bias, eps)
    if next_scale is not None:
        batch = int(next_scale.shape[0])
        if batch != rows:
            sequence = rows // batch
            y = y.view(batch, sequence, width)
            y = y * (1.0 + next_scale[:, None, :]) + next_shift[:, None, :]
            y = y.reshape(rows, width)
        else:
            y = y * (1.0 + next_scale) + next_shift
    return y


def _quantize_eager(y: torch.Tensor, scale_layout: str):
    rows, width = int(y.shape[0]), int(y.shape[1])
    groups = width // MXFP8_BLOCK_SIZE
    blocked = y.float().reshape(rows, groups, MXFP8_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1)
    scale_u8, inv_scale = _pow2_ceil_ue8m0_ref(amax)
    values = (
        (blocked * inv_scale.unsqueeze(-1))
        .clamp(-FLOAT8_E4M3_MAX, FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(rows, width)
    )
    scales = swizzle_block_scale(scale_u8) if scale_layout == "swizzled" else scale_u8
    return values, scales


def _unfused(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    bias_1d: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    norm_mode: str = "rms",
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    eps: float = 1.0e-6,
    scale_layout: str = "linear",
):
    """Native-dtype eager baseline with no input clones or dtype-promoting copies."""
    if residual_out is None:
        residual_out = torch.empty_like(residual)
    if residual.shape[0] == 0:
        return _reference(
            residual,
            sublayer,
            gate,
            bias_1d=bias_1d,
            norm_mode=norm_mode,
            weight=weight,
            bias=bias,
            next_scale=next_scale,
            next_shift=next_shift,
            eps=eps,
            scale_layout=scale_layout,
        )
    y = _norm_stage(
        residual,
        sublayer,
        gate,
        bias_1d=bias_1d,
        residual_out=residual_out,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        eps=eps,
    )
    values, scales = _quantize_eager(y, scale_layout)
    return residual_out, values, scales


def _unfused_b12x(
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    *,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    quantize_fn,
    bias_1d: torch.Tensor | None = None,
    residual_out: torch.Tensor,
    norm_mode: str = "rms",
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    eps: float = 1.0e-6,
):
    y = _norm_stage(
        residual,
        sublayer,
        gate,
        bias_1d=bias_1d,
        residual_out=residual_out,
        norm_mode=norm_mode,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        eps=eps,
    )
    quantize_fn(y, values, scale_rows, scale_mma)
    return residual_out, values, scale_rows, scale_mma


def _write_json(path: str | None, payload: dict[str, Any]) -> None:
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _dry_l2_bytes(cold_l2: bool, requested: int) -> int:
    if not cold_l2:
        return 0
    if requested < 0:
        raise ValueError("l2_flush_bytes must be nonnegative")
    return requested or _FALLBACK_L2_FLUSH_BYTES


def run_dry_run(cases, *, cold_l2, l2_flush_bytes, fast_math, json_out):
    records = []
    for case in cases:
        kernel = FusedAdaLnGateResidualQuantMxfp8Kernel(
            hidden_size=case.width,
            dtype=case.torch_dtype(),
            norm_mode=case.norm_mode,
            has_bias_1d=case.has_bias_1d,
            has_weight=case.has_weight,
            has_bias=case.has_bias,
            modulate=case.modulate,
            scale_layout=case.scale_layout,
            use_pdl=True,
            fast_math=fast_math,
        )
        records.append(
            {
                **asdict(case),
                "threads": kernel.threads,
                "steps": kernel.num_steps,
                "single_pass": kernel.single_pass,
                "scale_shape": list(
                    mxfp8_scale_shape(
                        case.rows, case.width, scale_layout=case.scale_layout
                    )
                ),
                "fused_hbm_bytes": case.fused_hbm_bytes(),
            }
        )
    generator = torch.Generator(device="cpu").manual_seed(42)
    residual = torch.randn(8, 96, generator=generator).bfloat16()
    sublayer = torch.randn(8, 96, generator=generator).bfloat16()
    gate = torch.randn(2, 96, generator=generator).bfloat16()
    expected = _reference(residual, sublayer, gate, scale_layout="swizzled")
    actual = _unfused(residual, sublayer, gate, scale_layout="swizzled")
    got = dequantize_mxfp8_reference(actual[1], actual[2], scale_layout="swizzled")
    want = dequantize_mxfp8_reference(expected[1], expected[2], scale_layout="swizzled")
    assert float((got - want).norm() / want.norm().clamp_min(1e-6)) < 0.06
    payload = {
        "dry_run": True,
        "cold_l2": cold_l2,
        "l2_flush_bytes_requested": l2_flush_bytes if cold_l2 else 0,
        "resolved_l2_flush_bytes": _dry_l2_bytes(cold_l2, l2_flush_bytes),
        "fast_math": fast_math,
        "cases": records,
    }
    _write_json(json_out, payload)
    return payload


def _case_tensors(case: BenchCase, device):
    torch.manual_seed(2026 + case.rows + case.width)
    dtype = case.torch_dtype()
    shape = (case.rows, case.width)

    def native(shape, scale=1.0):
        return (scale * torch.randn(shape, dtype=torch.float32, device=device)).to(
            dtype
        )

    residual, sublayer = native(shape), native(shape)
    gate = native((case.batch, case.width), 0.5)
    bias_1d = native((case.width,), 0.1) if case.has_bias_1d else None
    weight = (1.0 + 0.1 * native((case.width,))) if case.has_weight else None
    bias = native((case.width,), 0.1) if case.has_bias else None
    next_scale = native((case.batch, case.width), 0.1) if case.modulate else None
    next_shift = native((case.batch, case.width), 0.1) if case.modulate else None
    return residual, sublayer, gate, bias_1d, weight, bias, next_scale, next_shift


def run_gpu_benchmark(
    cases, *, warmup, iters, cold_l2, l2_flush_bytes, fast_math, verify, json_out
):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required unless --dry-run is used")
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2)
    records = []
    for case in cases:
        m, n = case.rows, case.width
        dtype = case.torch_dtype()
        (
            residual,
            sublayer,
            gate,
            bias_1d,
            weight,
            bias,
            next_scale,
            next_shift,
        ) = _case_tensors(case, device)
        common = dict(
            bias_1d=bias_1d,
            norm_mode=case.norm_mode,
            weight=weight,
            bias=bias,
            next_scale=next_scale,
            next_shift=next_shift,
            eps=1.0e-6,
        )
        fused_residual = torch.empty_like(residual)
        eager_residual = torch.empty_like(residual)
        b12x_residual = torch.empty_like(residual)
        fused_q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=device)
        fused_sf = torch.empty(
            mxfp8_scale_shape(m, n, scale_layout=case.scale_layout),
            dtype=torch.uint8,
            device=device,
        )
        groups = n // 32
        m_tiles, k_tiles = (m + 127) // 128, (groups + 3) // 4
        b12x_q = torch.empty_like(fused_q)
        b12x_rows = torch.empty((1, m, groups), dtype=torch.uint8, device=device)
        b12x_mma_base = torch.empty(
            (1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=device
        )
        b12x_mma = b12x_mma_base.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)

        for pdl in (False, True):
            compile_fused_adaln_gate_residual_quant_mxfp8(
                hidden_size=n,
                dtype=dtype,
                norm_mode=case.norm_mode,
                has_bias_1d=case.has_bias_1d,
                has_weight=case.has_weight,
                has_bias=case.has_bias,
                modulate=case.modulate,
                scale_layout=case.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
                device=device,
            )
            fused_adaln_gate_residual_quant_mxfp8(
                residual,
                sublayer,
                gate,
                residual_out=fused_residual,
                out_q=fused_q,
                out_sf=fused_sf,
                scale_layout=case.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
                **common,
            )
        _unfused(
            residual,
            sublayer,
            gate,
            residual_out=eager_residual,
            scale_layout=case.scale_layout,
            **common,
        )
        _unfused_b12x(
            residual,
            sublayer,
            gate,
            values=b12x_q,
            scale_rows=b12x_rows,
            scale_mma=b12x_mma,
            quantize_fn=mxfp8.quantize_mxfp8_rows_cute,
            residual_out=b12x_residual,
            **common,
        )
        torch.cuda.synchronize(device)
        query = mxfp8.query_from_call(residual, b12x_q, b12x_rows, b12x_mma)
        declaration = mxfp8.plan(query)
        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=1,
            reclaim_programs=False,
        ) as session:
            session.prepare(
                (
                    declaration.request(
                        name=f"adaln_mxfp8_{case.name}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(
                                residual, b12x_q, b12x_rows, b12x_mma
                            ),
                            owners=(residual, b12x_q, b12x_rows, b12x_mma),
                        ),
                    ),
                )
            )
            session.freeze()

            def run_fused(pdl=False):
                return fused_adaln_gate_residual_quant_mxfp8(
                    residual,
                    sublayer,
                    gate,
                    residual_out=fused_residual,
                    out_q=fused_q,
                    out_sf=fused_sf,
                    scale_layout=case.scale_layout,
                    use_pdl=pdl,
                    fast_math=fast_math,
                    **common,
                )

            def run_eager():
                return _unfused(
                    residual,
                    sublayer,
                    gate,
                    residual_out=eager_residual,
                    scale_layout=case.scale_layout,
                    **common,
                )

            def run_b12x():
                return _unfused_b12x(
                    residual,
                    sublayer,
                    gate,
                    values=b12x_q,
                    scale_rows=b12x_rows,
                    scale_mma=b12x_mma,
                    quantize_fn=lambda src, vals, rows, mma: mxfp8.quantize_rows(
                        src, vals, rows, mma, plan=declaration
                    ),
                    residual_out=b12x_residual,
                    **common,
                )

            run_fused(False)
            run_fused(True)
            eager_result = run_eager()
            run_b12x()
            torch.cuda.synchronize(device)
            if verify:
                expected = _reference(
                    residual,
                    sublayer,
                    gate,
                    scale_layout=case.scale_layout,
                    **common,
                )
                actual_bits = fused_residual.view(torch.int16).to(torch.int32)
                expected_bits = expected[0].view(torch.int16).to(torch.int32)
                actual_ord = torch.where(
                    actual_bits < 0, -(actual_bits & 0x7FFF), actual_bits
                )
                expected_ord = torch.where(
                    expected_bits < 0, -(expected_bits & 0x7FFF), expected_bits
                )
                ulp_diff = (actual_ord - expected_ord).abs()
                abs_diff = (fused_residual.float() - expected[0].float()).abs()
                assert torch.isfinite(fused_residual).all()
                assert bool(((ulp_diff <= 1) | (abs_diff <= 1e-5)).all())
                got = dequantize_mxfp8_reference(
                    fused_q, fused_sf, scale_layout=case.scale_layout
                )
                want = dequantize_mxfp8_reference(
                    expected[1], expected[2], scale_layout=case.scale_layout
                )
                assert float((got - want).norm() / want.norm().clamp_min(1e-6)) < 0.02
                eager = dequantize_mxfp8_reference(
                    eager_result[1], eager_result[2], scale_layout=case.scale_layout
                )
                shipping = dequantize_mxfp8_reference(b12x_q, b12x_rows[0])
                assert float((got - eager).norm() / want.norm().clamp_min(1e-6)) < 0.08
                assert (
                    float((got - shipping).norm() / want.norm().clamp_min(1e-6)) < 0.08
                )

            graphs = {
                "fused": capture_cuda_graph(lambda: run_fused(False), warmup=warmup),
                "fused_pdl": capture_cuda_graph(lambda: run_fused(True), warmup=warmup),
                "eager": capture_cuda_graph(run_eager, warmup=warmup),
                "b12x": capture_cuda_graph(run_b12x, warmup=warmup),
            }
            try:
                timings = {
                    name: statistics.median(
                        bench_cuda_graph(graph, replays=iters, l2_flush=l2_flush)[
                            "replay_us"
                        ]
                    )
                    for name, graph in graphs.items()
                }
            finally:
                for graph in graphs.values():
                    graph.reset()
        record = {
            **asdict(case),
            "fused_us": timings["fused"],
            "fused_pdl_us": timings["fused_pdl"],
            "eager_unfused_us": timings["eager"],
            "b12x_unfused_us": timings["b12x"],
            "speedup_vs_eager": timings["eager"] / timings["fused"],
            "speedup_vs_b12x": timings["b12x"] / timings["fused"],
            "effective_gb_s": case.fused_hbm_bytes() / timings["fused"] / 1000.0,
        }
        records.append(record)
        print(
            f"{case.name}: fused={timings['fused']:.2f}us "
            f"eager={timings['eager']:.2f}us b12x={timings['b12x']:.2f}us"
        )
    payload = {
        "dry_run": False,
        "device": str(device),
        "cold_l2": cold_l2,
        "l2_flush_bytes_requested": l2_flush_bytes if cold_l2 else 0,
        "resolved_l2_flush_bytes": resolved_l2,
        "fast_math": fast_math,
        "warmup": warmup,
        "iters": iters,
        "cases": records,
    }
    _write_json(json_out, payload)
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--fast-math", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--filter", default="")
    parser.add_argument("--json-out")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.warmup < 0 or args.iters <= 0:
        raise ValueError("warmup must be nonnegative and iters must be positive")
    cases = tuple(case for case in DEFAULT_CASES if args.filter in case.name)
    kwargs = dict(
        cold_l2=args.cold_l2,
        l2_flush_bytes=args.l2_flush_bytes,
        fast_math=args.fast_math,
        json_out=args.json_out,
    )
    if args.dry_run:
        return run_dry_run(cases, **kwargs)
    return run_gpu_benchmark(
        cases,
        warmup=args.warmup,
        iters=args.iters,
        verify=not args.no_verify,
        **kwargs,
    )


if __name__ == "__main__":
    main()
