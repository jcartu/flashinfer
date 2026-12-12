# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-Graph benchmark for fused LayerNorm (+ residual/affine/AdaLN) -> MXFP8.

Compares single-launch ``FusedLayerNormQuantMxfp8Kernel`` (with ``use_pdl=False``
and ``use_pdl=True``) against:
  1. Eager PyTorch unfused ``F.layer_norm`` + optional residual/AdaLN + Torch MXFP8.
  2. Shipping ``b12x`` unfused ``F.layer_norm`` + optional residual/AdaLN +
     ``b12x.quantization.mxfp8.quantize_rows`` (prepared under ``PreparationSession``
     with ``reclaim_programs=False``).

Usage:
  python benchmarks/experimental/b12x/bench_fused_layer_norm_quant_mxfp8.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_layer_norm_quant_mxfp8.py --cold-l2 --json-out out/bench.json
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

from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import mxfp8
from b12x.quantization._fused_layer_norm_quant_mxfp8 import (
    FusedLayerNormQuantMxfp8Kernel,
    MXFP8_BLOCK_SIZE,
    MXFP8_K_TILE,
    MXFP8_ROW_TILE,
    compile_fused_layer_norm_quant_mxfp8,
    fused_layer_norm_quant_mxfp8,
    mxfp8_scale_nbytes,
    mxfp8_scale_shape,
)
from b12x.quantization._fused_layer_norm_quant_mxfp8_reference import (
    _pow2_ceil_ue8m0_ref,
    _swizzle_scales_ref,
    dequantize_mxfp8_reference,
    fused_layer_norm_quant_mxfp8_reference,
)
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
    num_rows: int
    hidden_size: int
    dtype: str = "bf16"
    has_residual: bool = False
    write_residual_out: bool = False
    has_weight: bool = True
    has_bias: bool = True
    has_shift: bool = False
    has_scale: bool = False
    adaln_batch: int = 0
    scale_layout: str = "swizzled"

    def torch_dtype(self) -> torch.dtype:
        if self.dtype == "bf16":
            return torch.bfloat16
        if self.dtype == "fp16":
            return torch.float16
        raise ValueError(f"unsupported bench dtype {self.dtype!r}")

    def fused_hbm_bytes(self) -> int:
        m, n = self.num_rows, self.hidden_size
        elem_b = 2
        read_b = m * n * elem_b
        if self.has_residual:
            read_b += m * n * elem_b
        if self.has_weight:
            read_b += n * elem_b
        if self.has_bias:
            read_b += n * elem_b
        cond_rows = self.adaln_batch if self.adaln_batch > 0 else m
        if self.has_shift:
            read_b += cond_rows * n * elem_b
        if self.has_scale:
            read_b += cond_rows * n * elem_b
        write_b = m * n + mxfp8_scale_nbytes(m, n, scale_layout=self.scale_layout)
        if self.write_residual_out:
            write_b += m * n * elem_b
        return read_b + write_b


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Non-power-of-two / small tail edges
    BenchCase(
        "edge_m1_n32_lin",
        1,
        32,
        "bf16",
        False,
        False,
        True,
        True,
        False,
        False,
        0,
        "linear",
    ),
    BenchCase(
        "edge_m16_n96_swz",
        16,
        96,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    # DiT AdaLN sequence-broadcast shapes
    BenchCase(
        "dit_m64_n768_b2",
        64,
        768,
        "bf16",
        True,
        True,
        False,
        False,
        True,
        True,
        2,
        "swizzled",
    ),
    BenchCase(
        "dit_m256_n1536_b4",
        256,
        1536,
        "bf16",
        True,
        True,
        False,
        False,
        True,
        True,
        4,
        "swizzled",
    ),
    BenchCase(
        "dit_m1024_n3072_b4",
        1024,
        3072,
        "bf16",
        True,
        True,
        False,
        False,
        True,
        True,
        4,
        "swizzled",
    ),
    BenchCase(
        "dit_m4096_n3840_b4",
        4096,
        3840,
        "bf16",
        True,
        True,
        False,
        False,
        True,
        True,
        4,
        "swizzled",
    ),
    # LLM / Transformer LayerNorm + residual + affine shapes
    BenchCase(
        "llm_m1_n4096",
        1,
        4096,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    BenchCase(
        "llm_m4_n4096",
        4,
        4096,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    BenchCase(
        "llm_m16_n2560",
        16,
        2560,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    BenchCase(
        "llm_m64_n5120",
        64,
        5120,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    BenchCase(
        "llm_m256_n7168",
        256,
        7168,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    BenchCase(
        "llm_m1024_n8192",
        1024,
        8192,
        "bf16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
    BenchCase(
        "llm_m4096_n4096_fp16",
        4096,
        4096,
        "fp16",
        True,
        True,
        True,
        True,
        False,
        False,
        0,
        "swizzled",
    ),
)


def _layer_norm_adaln_stage(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Capture-safe native-dtype PyTorch LayerNorm (+ optional residual / affine / AdaLN)."""
    m, n = int(x.shape[0]), int(x.shape[1])
    if residual is not None:
        if residual_out is not None:
            torch.add(x, residual, out=residual_out)
            h = residual_out
        else:
            h = x + residual
    else:
        h = x
    y = F.layer_norm(h, (n,), weight=weight, bias=bias, eps=eps)
    if scale is not None:
        cond_rows = int(scale.shape[0])
        if cond_rows == m:
            y = y * (1.0 + scale)
        else:
            seq_len = m // cond_rows
            y = (y.view(cond_rows, seq_len, n) * (1.0 + scale.unsqueeze(1))).reshape(
                m, n
            )
    if shift is not None:
        cond_rows = int(shift.shape[0])
        if cond_rows == m:
            y = y + shift
        else:
            seq_len = m // cond_rows
            y = (y.view(cond_rows, seq_len, n) + shift.unsqueeze(1)).reshape(m, n)
    return y


def _unfused_eager(
    x: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
    out_q: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture-safe eager PyTorch unfused baseline: LayerNorm + Torch block-32 MXFP8."""
    m, n = int(x.shape[0]), int(x.shape[1])
    if m == 0:
        q_empty = (
            out_q
            if out_q is not None
            else torch.empty((0, n), dtype=torch.float8_e4m3fn, device=x.device)
        )
        sf_empty = (
            out_sf
            if out_sf is not None
            else torch.empty(
                mxfp8_scale_shape(0, n, scale_layout=scale_layout),
                dtype=torch.uint8,
                device=x.device,
            )
        )
        return q_empty, sf_empty
    groups = n // MXFP8_BLOCK_SIZE
    y = _layer_norm_adaln_stage(
        x,
        residual=residual,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
    )
    blocked = y.to(torch.float32).reshape(m, groups, MXFP8_BLOCK_SIZE)
    amax = blocked.abs().amax(dim=-1)
    sf_u8, inv_scale = _pow2_ceil_ue8m0_ref(amax)
    q = (
        (blocked * inv_scale.unsqueeze(-1))
        .clamp(-FLOAT8_E4M3_MAX, FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(m, n)
    )
    sf_out = (
        _swizzle_scales_ref(sf_u8) if scale_layout == "swizzled" else sf_u8.contiguous()
    )

    if out_q is not None:
        out_q.copy_(q)
        q_ret = out_q
    else:
        q_ret = q.contiguous()
    if out_sf is not None:
        out_sf.view(torch.uint8).copy_(sf_out)
        sf_ret = out_sf
    else:
        sf_ret = sf_out
    return q_ret, sf_ret


def _unfused_b12x(
    x: torch.Tensor,
    *,
    values: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    quantize_fn,
    residual: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture-safe shipping b12x unfused baseline: native F.layer_norm (+ AdaLN) -> b12x MXFP8."""
    y = _layer_norm_adaln_stage(
        x,
        residual=residual,
        residual_out=residual_out,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
    )
    quantize_fn(y, values, scale_rows, scale_mma)
    return values, scale_rows, scale_mma


def _write_json_out(path_str: str | None, payload: dict[str, Any]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _dry_run_resolved_l2_bytes(cold_l2: bool, l2_flush_bytes: int) -> int:
    """Resolve L2 flush bytes on dry-run without touching CUDA or HardwareInfo."""
    if not cold_l2:
        return 0
    if l2_flush_bytes < 0:
        raise ValueError(f"l2_flush_bytes must be non-negative, got {l2_flush_bytes}")
    if l2_flush_bytes > 0:
        return int(l2_flush_bytes)
    return int(_FALLBACK_L2_FLUSH_BYTES)


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    cold_l2: bool,
    l2_flush_bytes: int,
    fast_math: bool,
    json_out: str | None,
) -> dict[str, Any]:
    resolved_l2 = _dry_run_resolved_l2_bytes(cold_l2, l2_flush_bytes)
    header = (
        f"{'case':<22} {'M':>5} {'N':>5} {'dt':<4} {'layout':<8} "
        f"{'threads':>7} {'steps':>5} {'1pass':>5} {'fused_KB':>9}"
    )
    print(header)
    print("-" * len(header))
    records: list[dict[str, Any]] = []
    for c in cases:
        k = FusedLayerNormQuantMxfp8Kernel(
            hidden_size=c.hidden_size,
            dtype=c.torch_dtype(),
            has_residual=c.has_residual,
            write_residual_out=c.write_residual_out,
            has_weight=c.has_weight,
            has_bias=c.has_bias,
            has_shift=c.has_shift,
            has_scale=c.has_scale,
            scale_layout=c.scale_layout,
            use_pdl=True,
            fast_math=fast_math,
        )
        sf_shape = mxfp8_scale_shape(
            c.num_rows, c.hidden_size, scale_layout=c.scale_layout
        )
        fused_kb = c.fused_hbm_bytes() / 1024.0
        print(
            f"{c.name:<22} {c.num_rows:>5} {c.hidden_size:>5} {c.dtype:<4} "
            f"{c.scale_layout:<8} {k.threads:>7} {k.num_steps:>5} "
            f"{int(k.single_pass):>5} {fused_kb:>9.2f} [OK]"
        )
        records.append(
            {
                **asdict(c),
                "threads": k.threads,
                "num_steps": k.num_steps,
                "single_pass": k.single_pass,
                "scale_shape": list(sf_shape),
                "fused_hbm_bytes": c.fused_hbm_bytes(),
                "status": "dry_run_ok",
            }
        )

    # Pure-CPU smoke validation of _unfused_eager vs reference (zero CUDA calls).
    gen = torch.Generator(device="cpu").manual_seed(17)
    x_cpu = torch.randn((8, 96), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    res_cpu = torch.randn((8, 96), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    sh_cpu = (torch.randn((2, 96), generator=gen, dtype=torch.float32) * 0.1).to(
        torch.bfloat16
    )
    sc_cpu = (torch.randn((2, 96), generator=gen, dtype=torch.float32) * 0.1).to(
        torch.bfloat16
    )
    eq_q, eq_sf = _unfused_eager(
        x_cpu,
        residual=res_cpu,
        shift=sh_cpu,
        scale=sc_cpu,
        eps=1e-5,
        scale_layout="swizzled",
    )
    ref_q, ref_sf = fused_layer_norm_quant_mxfp8_reference(
        x_cpu,
        residual=res_cpu,
        shift=sh_cpu,
        scale=sc_cpu,
        eps=1e-5,
        scale_layout="swizzled",
    )
    eq_dq = dequantize_mxfp8_reference(eq_q, eq_sf, scale_layout="swizzled")
    ref_dq = dequantize_mxfp8_reference(ref_q, ref_sf, scale_layout="swizzled")
    rel_l2 = float((eq_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6))
    assert rel_l2 < 0.05, f"dry-run eager vs reference rel_l2={rel_l2}"

    payload = {
        "dry_run": True,
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes_requested": int(l2_flush_bytes) if cold_l2 else 0,
        "resolved_l2_flush_bytes": resolved_l2,
        "fast_math": bool(fast_math),
        "cases": records,
    }
    _write_json_out(json_out, payload)
    return payload


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    cold_l2: bool,
    l2_flush_bytes: int,
    fast_math: bool,
    verify: bool,
    json_out: str | None,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required to run GPU benchmark (use --dry-run on CPU)")
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2)

    header = (
        f"{'case':<22} {'fused_us':>9} {'pdl_us':>8} {'b12x_us':>9} "
        f"{'vs_b12x':>8} {'eager_us':>9} {'vs_eager':>9} {'GB/s':>8}"
    )
    print(header)
    print("-" * len(header))

    records: list[dict[str, Any]] = []
    for c in cases:
        torch.manual_seed(2026 + c.num_rows + c.hidden_size)
        dt = c.torch_dtype()
        m, n = c.num_rows, c.hidden_size
        groups = n // MXFP8_BLOCK_SIZE
        m_tiles = (m + MXFP8_ROW_TILE - 1) // MXFP8_ROW_TILE
        k_tiles = (groups + MXFP8_K_TILE - 1) // MXFP8_K_TILE

        x = torch.randn((m, n), dtype=torch.float32, device=device).to(dt)
        residual = (
            torch.randn((m, n), dtype=torch.float32, device=device).to(dt)
            if c.has_residual
            else None
        )
        weight = (
            (1.0 + 0.1 * torch.randn((n,), dtype=torch.float32, device=device)).to(dt)
            if c.has_weight
            else None
        )
        bias = (
            (0.1 * torch.randn((n,), dtype=torch.float32, device=device)).to(dt)
            if c.has_bias
            else None
        )
        cond_rows = c.adaln_batch if c.adaln_batch > 0 else m
        shift = (
            (0.1 * torch.randn((cond_rows, n), dtype=torch.float32, device=device)).to(
                dt
            )
            if c.has_shift
            else None
        )
        scale = (
            (0.1 * torch.randn((cond_rows, n), dtype=torch.float32, device=device)).to(
                dt
            )
            if c.has_scale
            else None
        )

        # Pre-allocate all buffers strictly before PreparationSession / freeze.
        sf_shape = mxfp8_scale_shape(m, n, scale_layout=c.scale_layout)
        fused_q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=device)
        fused_sf = torch.empty(sf_shape, dtype=torch.uint8, device=device)
        fused_res_out = (
            torch.empty((m, n), dtype=dt, device=device)
            if c.write_residual_out
            else None
        )
        eager_res_out = (
            torch.empty((m, n), dtype=dt, device=device)
            if c.write_residual_out
            else None
        )
        b12x_q = torch.empty((m, n), dtype=torch.float8_e4m3fn, device=device)
        b12x_sf_rows = torch.empty((m, groups), dtype=torch.uint8, device=device)
        b12x_sf_mma_base = torch.empty(
            (1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=device
        )
        b12x_sf_mma = b12x_sf_mma_base.permute(3, 4, 1, 5, 2, 0)
        b12x_res_out = (
            torch.empty((m, n), dtype=dt, device=device)
            if c.write_residual_out
            else None
        )

        # Pre-compile and warm standalone arms strictly BEFORE PreparationSession / freeze.
        for pdl in (False, True):
            compile_fused_layer_norm_quant_mxfp8(
                hidden_size=n,
                dtype=dt,
                has_residual=c.has_residual,
                write_residual_out=c.write_residual_out,
                has_weight=c.has_weight,
                has_bias=c.has_bias,
                has_shift=c.has_shift,
                has_scale=c.has_scale,
                scale_layout=c.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
                device=device,
            )
            fused_layer_norm_quant_mxfp8(
                x,
                out_q=fused_q,
                out_sf=fused_sf,
                residual=residual,
                residual_out=fused_res_out,
                weight=weight,
                bias=bias,
                shift=shift,
                scale=scale,
                eps=1e-5,
                scale_layout=c.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
            )
        _unfused_eager(
            x,
            residual=residual,
            residual_out=eager_res_out,
            weight=weight,
            bias=bias,
            shift=shift,
            scale=scale,
            eps=1e-5,
            scale_layout=c.scale_layout,
            out_q=None,
            out_sf=None,
        )
        # Warm the shipping quantizer and its actual input stage before freezing.
        _unfused_b12x(
            x,
            values=b12x_q,
            scale_rows=b12x_sf_rows,
            scale_mma=b12x_sf_mma,
            quantize_fn=mxfp8.quantize_mxfp8_rows_cute,
            residual=residual,
            residual_out=b12x_res_out,
            weight=weight,
            bias=bias,
            shift=shift,
            scale=scale,
        )
        torch.cuda.synchronize(device)

        mxfp8_query = mxfp8.query_from_call(x, b12x_q, b12x_sf_rows, b12x_sf_mma)
        mxfp8_decl = mxfp8.plan(mxfp8_query)

        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=1,
            reclaim_programs=False,
        ) as session:
            session.prepare(
                (
                    mxfp8_decl.request(
                        name=f"mxfp8_{c.name}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(x, b12x_q, b12x_sf_rows, b12x_sf_mma),
                            owners=(x, b12x_q, b12x_sf_rows, b12x_sf_mma),
                        ),
                    ),
                )
            )
            session.freeze()

            def _run_fused_no_pdl() -> None:
                fused_layer_norm_quant_mxfp8(
                    x,
                    out_q=fused_q,
                    out_sf=fused_sf,
                    residual=residual,
                    residual_out=fused_res_out,
                    weight=weight,
                    bias=bias,
                    shift=shift,
                    scale=scale,
                    eps=1e-5,
                    scale_layout=c.scale_layout,
                    use_pdl=False,
                    fast_math=fast_math,
                )

            def _run_fused_pdl() -> None:
                fused_layer_norm_quant_mxfp8(
                    x,
                    out_q=fused_q,
                    out_sf=fused_sf,
                    residual=residual,
                    residual_out=fused_res_out,
                    weight=weight,
                    bias=bias,
                    shift=shift,
                    scale=scale,
                    eps=1e-5,
                    scale_layout=c.scale_layout,
                    use_pdl=True,
                    fast_math=fast_math,
                )

            def _run_eager() -> tuple[torch.Tensor, torch.Tensor]:
                return _unfused_eager(
                    x,
                    residual=residual,
                    residual_out=eager_res_out,
                    weight=weight,
                    bias=bias,
                    shift=shift,
                    scale=scale,
                    eps=1e-5,
                    scale_layout=c.scale_layout,
                    out_q=None,
                    out_sf=None,
                )

            def _run_b12x() -> None:
                _unfused_b12x(
                    x,
                    values=b12x_q,
                    scale_rows=b12x_sf_rows,
                    scale_mma=b12x_sf_mma,
                    quantize_fn=lambda src, vals, sr, sm: mxfp8.quantize_rows(
                        src, vals, sr, sm, plan=mxfp8_decl
                    ),
                    residual=residual,
                    residual_out=b12x_res_out,
                    weight=weight,
                    bias=bias,
                    shift=shift,
                    scale=scale,
                    eps=1e-5,
                )

            # Always execute at least one verification launch per arm even with --warmup 0.
            _run_fused_no_pdl()
            fused_q_snap = fused_q.clone()
            fused_sf_snap = fused_sf.clone()
            _run_fused_pdl()
            eager_q, eager_sf = _run_eager()
            _run_b12x()
            torch.cuda.synchronize(device)

            if verify:
                assert torch.equal(
                    fused_q.view(torch.uint8), fused_q_snap.view(torch.uint8)
                ), f"{c.name}: use_pdl=True diverged from use_pdl=False"
                assert torch.equal(fused_sf, fused_sf_snap), (
                    f"{c.name}: use_pdl=True scales diverged from use_pdl=False"
                )
                fused_dq = dequantize_mxfp8_reference(
                    fused_q, fused_sf, scale_layout=c.scale_layout
                )
                eager_dq = dequantize_mxfp8_reference(
                    eager_q, eager_sf, scale_layout=c.scale_layout
                )
                b12x_dq = dequantize_mxfp8_reference(
                    b12x_q, b12x_sf_rows, scale_layout="linear"
                )
                rel_eager = (
                    (fused_dq - eager_dq).norm() / eager_dq.norm().clamp_min(1e-6)
                ).item()
                rel_b12x = (
                    (fused_dq - b12x_dq).norm() / b12x_dq.norm().clamp_min(1e-6)
                ).item()
                assert rel_eager < 0.05, f"{c.name}: fused vs eager rel_l2={rel_eager}"
                assert rel_b12x < 0.05, f"{c.name}: fused vs b12x rel_l2={rel_b12x}"
                if fused_res_out is not None and eager_res_out is not None:
                    torch.testing.assert_close(
                        fused_res_out, eager_res_out, atol=0, rtol=0
                    )

            g_fused = capture_cuda_graph(_run_fused_no_pdl, warmup=warmup)
            g_pdl = capture_cuda_graph(_run_fused_pdl, warmup=warmup)
            g_b12x = capture_cuda_graph(_run_b12x, warmup=warmup)
            g_eager = capture_cuda_graph(_run_eager, warmup=warmup)
            try:
                fused_us = statistics.median(
                    bench_cuda_graph(g_fused, replays=iters, l2_flush=l2_flush)[
                        "replay_us"
                    ]
                )
                pdl_us = statistics.median(
                    bench_cuda_graph(g_pdl, replays=iters, l2_flush=l2_flush)[
                        "replay_us"
                    ]
                )
                b12x_us = statistics.median(
                    bench_cuda_graph(g_b12x, replays=iters, l2_flush=l2_flush)[
                        "replay_us"
                    ]
                )
                eager_us = statistics.median(
                    bench_cuda_graph(g_eager, replays=iters, l2_flush=l2_flush)[
                        "replay_us"
                    ]
                )
            finally:
                g_fused.reset()
                g_pdl.reset()
                g_b12x.reset()
                g_eager.reset()

        gb_s = (c.fused_hbm_bytes() / (fused_us * 1e-6)) / 1e9
        vs_b12x = b12x_us / fused_us
        vs_eager = eager_us / fused_us
        print(
            f"{c.name:<22} {fused_us:>9.2f} {pdl_us:>8.2f} {b12x_us:>9.2f} "
            f"{vs_b12x:>7.2f}x {eager_us:>9.2f} {vs_eager:>8.2f}x {gb_s:>8.1f}"
        )
        records.append(
            {
                **asdict(c),
                "fused_us": fused_us,
                "pdl_us": pdl_us,
                "b12x_unfused_us": b12x_us,
                "eager_unfused_us": eager_us,
                "speedup_vs_b12x": vs_b12x,
                "speedup_vs_eager": vs_eager,
                "effective_gb_s": gb_s,
            }
        )

    payload = {
        "dry_run": False,
        "device": str(device),
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes_requested": int(l2_flush_bytes) if cold_l2 else 0,
        "resolved_l2_flush_bytes": resolved_l2,
        "fast_math": bool(fast_math),
        "warmup": int(warmup),
        "iters": int(iters),
        "cases": records,
    }
    _write_json_out(json_out, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry and CPU baselines without CUDA",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--cold-l2",
        action="store_true",
        help="Flush L2 cache before each timed CUDA graph replay",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Explicit L2 eviction sweep size in bytes (only used with --cold-l2)",
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        help="Enable approximate reciprocal/rsqrt path (default: False)",
    )
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if args.dry_run:
        run_dry_run(
            cases,
            cold_l2=args.cold_l2,
            l2_flush_bytes=args.l2_flush_bytes,
            fast_math=args.fast_math,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            warmup=args.warmup,
            iters=args.iters,
            cold_l2=args.cold_l2,
            l2_flush_bytes=args.l2_flush_bytes,
            fast_math=args.fast_math,
            verify=not args.no_verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
