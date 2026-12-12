# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-Graph benchmark for fused AdaLN gate + residual + norm -> NVFP4.

Compares single-launch ``FusedAdaLnGateResidualQuantNvfp4Kernel`` (with
``use_pdl=False`` and ``use_pdl=True``) against:
  1. Copy-free native-dtype eager PyTorch unfused baseline (gated residual +
     LayerNorm/RMSNorm + AdaLN + block-16 NVFP4 quantization).
  2. Pre-warmed shipping ``b12x.quantization.nvfp4`` unfused baseline (gated
     residual + native LayerNorm/RMSNorm + AdaLN -> TMA NVFP4 quantizer where
     supported: BF16, M % 128 == 0, D % 128 == 0, swizzled MMA scales).

Usage:
  python benchmarks/experimental/b12x/bench_fused_adaln_gate_residual_quant_nvfp4.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_adaln_gate_residual_quant_nvfp4.py --dry-run --cold-l2 --json-out results/dry.json
  python benchmarks/experimental/b12x/bench_fused_adaln_gate_residual_quant_nvfp4.py --iters 20 --cold-l2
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

from b12x._lib.intrinsics.constants import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    SF_VEC_SIZE,
)
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.preparation import PreparationSession, PreparedCall
from b12x.quantization import nvfp4
from b12x.quantization.nvfp4._impl import compile_bf16_to_fp4_tma
from b12x.quantization._fused_adaln_gate_residual_quant_nvfp4 import (
    FusedAdaLnGateResidualQuantNvfp4Kernel,
    MMA_TILE_M,
    allocate_outputs,
    compile_fused_adaln_gate_residual_quant_nvfp4,
    fused_adaln_gate_residual_quant_nvfp4,
    scale_storage_shape,
)
from b12x.quantization._fused_adaln_gate_residual_quant_nvfp4_reference import (
    dequantize_nvfp4_reference,
    fused_adaln_gate_residual_quant_nvfp4_reference,
)
from benchmarks.experimental.b12x.common import (
    _FALLBACK_L2_FLUSH_BYTES,
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)

_STR_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    m: int
    d: int
    dtype: str = "bf16"
    norm_mode: str = "layer"
    batch_size: int = 1
    has_bias_1d: bool = True
    has_affine: bool = False
    has_adaln: bool = True
    scale_layout: str = "swizzled"
    eps: float = 1e-5

    def hbm_bytes(self) -> int:
        elem = 2
        # Read: residual + sublayer + gate + optional bias_1d/affine/AdaLN + global_scale.
        read_b = 2 * self.m * self.d * elem
        read_b += self.batch_size * self.d * elem  # gate
        if self.has_bias_1d:
            read_b += self.d * elem
        if self.has_affine:
            read_b += 2 * self.d * elem
        if self.has_adaln:
            read_b += 2 * self.batch_size * self.d * elem
        read_b += 4  # global_scale
        # Write: residual_out + packed FP4 + block-16 scales.
        s_rows, s_cols = scale_storage_shape(
            self.m, self.d, scale_layout=self.scale_layout
        )
        write_b = self.m * self.d * elem + self.m * (self.d // 2) + s_rows * s_cols
        return read_b + write_b


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Tail & unaligned DiT decode shapes (shipping b12x TMA unavailable)
    BenchCase("tail_m7_d48_layer", 7, 48, "bf16", "layer", 1, True, True, True),
    BenchCase("tail_m64_d80_rms", 64, 80, "bf16", "rms", 4, False, True, True),
    BenchCase("tail_m64_d160_layer", 64, 160, "bf16", "layer", 4, True, False, True),
    BenchCase("dit_m1_d1536_layer", 1, 1536, "bf16", "layer", 1, True, False, True),
    BenchCase("dit_m64_d2560_rms", 64, 2560, "bf16", "rms", 4, True, True, True),
    BenchCase("dit_m64_d3072_layer", 64, 3072, "bf16", "layer", 4, True, False, True),
    # Aligned 128-multiple BF16 swizzled DiT shapes (shipping b12x TMA supported)
    BenchCase("dit_m256_d1536_layer", 256, 1536, "bf16", "layer", 4, True, False, True),
    BenchCase("dit_m256_d2560_rms", 256, 2560, "bf16", "rms", 4, True, True, True),
    BenchCase(
        "dit_m1024_d3072_layer", 1024, 3072, "bf16", "layer", 8, True, False, True
    ),
    BenchCase("dit_m1024_d3840_rms", 1024, 3840, "bf16", "rms", 8, True, True, True),
    BenchCase(
        "dit_m1024_d4096_layer", 1024, 4096, "bf16", "layer", 8, True, True, True
    ),
    BenchCase("dit_m4096_d3072_rms", 4096, 3072, "bf16", "rms", 8, True, True, True),
    BenchCase(
        "dit_m4096_d4096_layer", 4096, 4096, "bf16", "layer", 8, True, False, True
    ),
    BenchCase(
        "dit_m4096_d5120_layer", 4096, 5120, "bf16", "layer", 8, True, False, True
    ),
    BenchCase("dit_m8192_d3072_rms", 8192, 3072, "bf16", "rms", 8, True, True, True),
    # FP16 & linear scale layout cases (shipping b12x TMA explicitly unavailable)
    BenchCase("dit_m256_d3072_fp16", 256, 3072, "fp16", "layer", 4, True, False, True),
    BenchCase(
        "dit_m256_d3072_linear",
        256,
        3072,
        "bf16",
        "rms",
        4,
        True,
        True,
        True,
        scale_layout="linear",
    ),
)


def _b12x_unfused_support(case: BenchCase) -> tuple[bool, str | None]:
    """Return ``(supported, reason)`` for the shipping b12x NVFP4 TMA baseline."""
    reasons: list[str] = []
    if case.dtype != "bf16":
        reasons.append(f"dtype={case.dtype} (requires bf16)")
    if case.m <= 0 or case.m % MMA_TILE_M != 0:
        reasons.append(f"M={case.m} (requires multiple of {MMA_TILE_M})")
    if case.d <= 0 or case.d % 128 != 0:
        reasons.append(f"D={case.d} (requires multiple of 128)")
    if case.scale_layout != "swizzled":
        reasons.append(
            f"scale_layout={case.scale_layout!r} (requires 'swizzled' MMA scales)"
        )
    if reasons:
        return False, "shipping b12x.quantization.nvfp4 unavailable: " + "; ".join(
            reasons
        )
    return True, None


def _reference(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    global_scale: torch.Tensor,
    bias_1d: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    norm_mode: str = "layer",
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 gated-residual + norm + AdaLN + block-16 NVFP4 oracle."""
    return fused_adaln_gate_residual_quant_nvfp4_reference(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        global_scale=global_scale,
        bias_1d=bias_1d,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        norm_mode=norm_mode,
        eps=eps,
        scale_layout=scale_layout,
    )


def _apply_native_boundary_stage(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    bias_1d: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    next_scale: torch.Tensor | None,
    next_shift: torch.Tensor | None,
    norm_mode: str,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype gated residual + LayerNorm/RMSNorm + AdaLN stage.

    Uses ``view(B, S, D)`` + ``param[:, None, :]`` broadcasting without
    ``repeat_interleave`` or redundant full-tensor FP32 materialization.
    """
    m, d = int(residual.shape[0]), int(residual.shape[1])
    sub = sublayer + bias_1d if bias_1d is not None else sublayer
    gate_b = int(gate.shape[0])
    if gate_b == m:
        res_out = residual + gate * sub
    else:
        seq_len = m // gate_b
        res_out = (
            residual.view(gate_b, seq_len, d)
            + gate[:, None, :] * sub.view(gate_b, seq_len, d)
        ).reshape(m, d)

    if norm_mode == "layer":
        y = F.layer_norm(res_out, (d,), weight, bias, eps)
    else:
        y = F.rms_norm(res_out, (d,), weight, eps)
        if bias is not None:
            y = y + bias

    if next_scale is not None or next_shift is not None:
        mod_b = (
            int(next_scale.shape[0])
            if next_scale is not None
            else int(next_shift.shape[0])  # type: ignore[union-attr]
        )
        if mod_b == m:
            if next_scale is not None:
                y = y * (1.0 + next_scale)
            if next_shift is not None:
                y = y + next_shift
        else:
            seq_len = m // mod_b
            y_3d = y.view(mod_b, seq_len, d)
            if next_scale is not None:
                y_3d = y_3d * (1.0 + next_scale[:, None, :])
            if next_shift is not None:
                y_3d = y_3d + next_shift[:, None, :]
            y = y_3d.reshape(m, d)
    return res_out, y


def _unfused(
    *,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    global_scale: torch.Tensor,
    bias_1d: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    norm_mode: str = "layer",
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype eager PyTorch unfused baseline (no ``.copy_()``)."""
    res_out, y = _apply_native_boundary_stage(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        bias_1d=bias_1d,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        norm_mode=norm_mode,
        eps=eps,
    )
    m, d = int(y.shape[0]), int(y.shape[1])
    num_blocks = d // SF_VEC_SIZE
    blocks = y.view(m, num_blocks, SF_VEC_SIZE)
    block_max = blocks.abs().amax(dim=-1)
    gs = global_scale.reshape(())
    nonzero = (block_max != 0.0) & (gs != 0.0)
    sf_fp8 = torch.where(
        nonzero,
        (block_max * gs / FLOAT4_E2M1_MAX).clamp(max=FLOAT8_E4M3_MAX),
        torch.zeros_like(block_max),
    ).to(torch.float8_e4m3fn)
    q_scale = sf_fp8.to(torch.float32)
    active = nonzero & (q_scale != 0.0)
    safe_vs = torch.where(active, q_scale / gs, torch.ones_like(q_scale)).unsqueeze(-1)
    scaled = torch.where(active.unsqueeze(-1), blocks.to(torch.float32) / safe_vs, 0.0)
    mag = scaled.abs()
    nib = torch.zeros(mag.shape, dtype=torch.uint8, device=y.device)
    nib = torch.where((mag > 0.25) & (mag < 0.75), 1, nib)
    nib = torch.where((mag >= 0.75) & (mag <= 1.25), 2, nib)
    nib = torch.where((mag > 1.25) & (mag < 1.75), 3, nib)
    nib = torch.where((mag >= 1.75) & (mag <= 2.5), 4, nib)
    nib = torch.where((mag > 2.5) & (mag < 3.5), 5, nib)
    nib = torch.where((mag >= 3.5) & (mag <= 5.0), 6, nib)
    nib = torch.where(mag > 5.0, 7, nib)
    nib = torch.where(active.unsqueeze(-1), nib, torch.zeros_like(nib))
    sign_bit = ((scaled < 0.0) & (nib != 0)).to(torch.uint8) << 3
    encoded = (nib | sign_bit).reshape(m, d // 2, 2)
    packed = encoded[..., 0] | (encoded[..., 1] << 4)
    scales_out = swizzle_block_scale(sf_fp8) if scale_layout == "swizzled" else sf_fp8
    return res_out, packed, scales_out


def _unfused_b12x(
    *,
    plan: Any,
    outputs: Any,
    residual: torch.Tensor,
    sublayer: torch.Tensor,
    gate: torch.Tensor,
    global_scale: torch.Tensor,
    bias_1d: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    next_scale: torch.Tensor | None = None,
    next_shift: torch.Tensor | None = None,
    norm_mode: str = "layer",
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype boundary + shipping ``b12x.quantization.nvfp4`` TMA arm."""
    res_out, y = _apply_native_boundary_stage(
        residual=residual,
        sublayer=sublayer,
        gate=gate,
        bias_1d=bias_1d,
        weight=weight,
        bias=bias,
        next_scale=next_scale,
        next_shift=next_shift,
        norm_mode=norm_mode,
        eps=eps,
    )
    nvfp4.run(plan=plan, x=y, global_scale=global_scale, outputs=outputs)
    return (
        res_out,
        outputs.packed_a_storage.view(y.shape[0], y.shape[1] // 2),
        outputs.scale_flat,
    )


def _make_inputs(case: BenchCase, *, device: torch.device, seed: int) -> dict[str, Any]:
    dtype = _STR_TO_TORCH_DTYPE[case.dtype]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    residual = torch.randn((case.m, case.d), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    sublayer = (
        torch.randn((case.m, case.d), generator=gen, dtype=torch.float32) * 0.5
    ).to(device=device, dtype=dtype)
    gate = (
        0.5
        + 0.25
        * torch.randn((case.batch_size, case.d), generator=gen, dtype=torch.float32)
    ).to(device=device, dtype=dtype)
    bias_1d = (
        (0.05 * torch.randn((case.d,), generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
        if case.has_bias_1d
        else None
    )
    weight = (
        (1.0 + 0.1 * torch.randn((case.d,), generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
        if case.has_affine
        else None
    )
    bias = (
        (0.05 * torch.randn((case.d,), generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
        if case.has_affine
        else None
    )
    next_scale = (
        (
            0.1
            * torch.randn((case.batch_size, case.d), generator=gen, dtype=torch.float32)
        ).to(device=device, dtype=dtype)
        if case.has_adaln
        else None
    )
    next_shift = (
        (
            0.1
            * torch.randn((case.batch_size, case.d), generator=gen, dtype=torch.float32)
        ).to(device=device, dtype=dtype)
        if case.has_adaln
        else None
    )
    global_scale = torch.tensor([6.0], dtype=torch.float32, device=device)
    return {
        "residual": residual.contiguous(),
        "sublayer": sublayer.contiguous(),
        "gate": gate.contiguous(),
        "bias_1d": None if bias_1d is None else bias_1d.contiguous(),
        "weight": None if weight is None else weight.contiguous(),
        "bias": None if bias is None else bias.contiguous(),
        "next_scale": None if next_scale is None else next_scale.contiguous(),
        "next_shift": None if next_shift is None else next_shift.contiguous(),
        "global_scale": global_scale,
    }


def _write_json(path_str: str | None, payload: dict[str, Any]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    cold_l2: bool,
    l2_flush_bytes: int,
    fast_math: bool,
    json_out: str | None,
) -> dict[str, Any]:
    """Validate geometry, kernel construction, and CPU baselines without CUDA."""
    resolved_l2 = (
        (int(l2_flush_bytes) if l2_flush_bytes > 0 else _FALLBACK_L2_FLUSH_BYTES)
        if cold_l2
        else 0
    )
    header = (
        f"{'case':<24} {'M':>4} {'D':>5} {'dt':<4} {'norm':<5} {'thr':>4} "
        f"{'b12x_tma':<12} {'hbm_KB':>9}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, Any]] = []
    for c in cases:
        k = FusedAdaLnGateResidualQuantNvfp4Kernel(
            hidden_size=c.d,
            in_dtype=c.dtype,
            norm_mode=c.norm_mode,
            gate_dtype=c.dtype,
            bias_1d_dtype=c.dtype if c.has_bias_1d else None,
            weight_dtype=c.dtype if c.has_affine else None,
            bias_dtype=c.dtype if c.has_affine else None,
            next_scale_dtype=c.dtype if c.has_adaln else None,
            next_shift_dtype=c.dtype if c.has_adaln else None,
            scale_layout=c.scale_layout,
            use_pdl=False,
            fast_math=fast_math,
        )
        tma_ok, tma_reason = _b12x_unfused_support(c)
        tma_label = "supported" if tma_ok else "unsupported"
        print(
            f"{c.name:<24} {c.m:>4} {c.d:>5} {c.dtype:<4} {c.norm_mode:<5} "
            f"{k.threads_per_cta:>4} {tma_label:<12} {c.hbm_bytes() / 1024.0:>9.2f}"
        )
        rows.append(
            {
                **asdict(c),
                "threads_per_cta": k.threads_per_cta,
                "blocks_per_thread": k.blocks_per_thread,
                "cache_in_regs": k.cache_in_regs,
                "hbm_bytes": c.hbm_bytes(),
                "b12x_unfused_supported": tma_ok,
                "b12x_unfused_reason": tma_reason,
                "status": "dry_run_ok",
            }
        )

    # Pure-CPU smoke-check invoking both _reference and _unfused.
    for nmode in ("layer", "rms"):
        smoke_case = BenchCase(
            f"dry_smoke_{nmode}", 8, 48, "bf16", nmode, 2, True, True, True
        )
        inp = _make_inputs(smoke_case, device=torch.device("cpu"), seed=2026)
        ref_res, ref_fp4, ref_sf = _reference(
            residual=inp["residual"],
            sublayer=inp["sublayer"],
            gate=inp["gate"],
            global_scale=inp["global_scale"],
            bias_1d=inp["bias_1d"],
            weight=inp["weight"],
            bias=inp["bias"],
            next_scale=inp["next_scale"],
            next_shift=inp["next_shift"],
            norm_mode=nmode,
            eps=smoke_case.eps,
            scale_layout=smoke_case.scale_layout,
        )
        eager_res, eager_fp4, eager_sf = _unfused(
            residual=inp["residual"],
            sublayer=inp["sublayer"],
            gate=inp["gate"],
            global_scale=inp["global_scale"],
            bias_1d=inp["bias_1d"],
            weight=inp["weight"],
            bias=inp["bias"],
            next_scale=inp["next_scale"],
            next_shift=inp["next_shift"],
            norm_mode=nmode,
            eps=smoke_case.eps,
            scale_layout=smoke_case.scale_layout,
        )
        assert ref_res.shape == (8, 48) and eager_res.shape == (8, 48)
        assert ref_fp4.shape == (8, 24) and eager_fp4.shape == (8, 24)
        assert ref_sf.shape == (128, 4) and eager_sf.shape == (128, 4)
        ref_dq = dequantize_nvfp4_reference(
            ref_fp4, ref_sf, inp["global_scale"], scale_layout="swizzled"
        )
        eager_dq = dequantize_nvfp4_reference(
            eager_fp4, eager_sf, inp["global_scale"], scale_layout="swizzled"
        )
        assert (
            torch.isfinite(ref_dq).all().item()
            and torch.isfinite(eager_dq).all().item()
        )

    payload = {
        "mode": "dry_run",
        "warmup": warmup,
        "iters": iters,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2,
        "fast_math": fast_math,
        "cases": rows,
    }
    _write_json(json_out, payload)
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
    """Run SM120 CUDA Graph benchmarks across Warm-L2 or Cold-L2."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is required to run GPU benchmarks; pass --dry-run on CPU"
        )

    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2)

    header = (
        f"{'case':<24} {'fused_us':>9} {'pdl_us':>8} {'eager_us':>9} "
        f"{'b12x_us':>9} {'vs_eager':>9} {'vs_b12x':>8} {'GB/s':>8}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        inputs = _make_inputs(c, device=device, seed=10_000 + idx)
        dtype = _STR_TO_TORCH_DTYPE[c.dtype]
        res_out, out_fp4, out_scales = allocate_outputs(
            c.m, c.d, dtype=dtype, scale_layout=c.scale_layout, device=device
        )

        # Pre-compile both fused arms strictly before PreparationSession / freeze.
        for pdl in (False, True):
            compile_fused_adaln_gate_residual_quant_nvfp4(
                hidden_size=c.d,
                in_dtype=c.dtype,
                norm_mode=c.norm_mode,
                gate_dtype=c.dtype,
                bias_1d_dtype=c.dtype if c.has_bias_1d else None,
                weight_dtype=c.dtype if c.has_affine else None,
                bias_dtype=c.dtype if c.has_affine else None,
                next_scale_dtype=c.dtype if c.has_adaln else None,
                next_shift_dtype=c.dtype if c.has_adaln else None,
                scale_layout=c.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
                device=device,
            )

        def _run_fused(pdl: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return fused_adaln_gate_residual_quant_nvfp4(
                residual=inputs["residual"],
                sublayer=inputs["sublayer"],
                gate=inputs["gate"],
                global_scale=inputs["global_scale"],
                bias_1d=inputs["bias_1d"],
                residual_out=res_out,
                weight=inputs["weight"],
                bias=inputs["bias"],
                next_scale=inputs["next_scale"],
                next_shift=inputs["next_shift"],
                out_fp4=out_fp4,
                out_scales=out_scales,
                norm_mode=c.norm_mode,
                eps=c.eps,
                scale_layout=c.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
            )

        def _run_eager() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return _unfused(
                residual=inputs["residual"],
                sublayer=inputs["sublayer"],
                gate=inputs["gate"],
                global_scale=inputs["global_scale"],
                bias_1d=inputs["bias_1d"],
                weight=inputs["weight"],
                bias=inputs["bias"],
                next_scale=inputs["next_scale"],
                next_shift=inputs["next_shift"],
                norm_mode=c.norm_mode,
                eps=c.eps,
                scale_layout=c.scale_layout,
            )

        # Uncaptured correctness verification runs even when --warmup 0.
        if verify:
            res_out.fill_(-7.0)
            out_fp4.fill_(0xA5)
            out_scales.view(torch.uint8).fill_(0x5A)
            _run_fused(False)
            ref_res, ref_fp4, ref_sf = _reference(
                residual=inputs["residual"],
                sublayer=inputs["sublayer"],
                gate=inputs["gate"],
                global_scale=inputs["global_scale"],
                bias_1d=inputs["bias_1d"],
                weight=inputs["weight"],
                bias=inputs["bias"],
                next_scale=inputs["next_scale"],
                next_shift=inputs["next_shift"],
                norm_mode=c.norm_mode,
                eps=c.eps,
                scale_layout=c.scale_layout,
            )
            torch.cuda.synchronize(device)
            actual_dq = dequantize_nvfp4_reference(
                out_fp4, out_scales, inputs["global_scale"], scale_layout=c.scale_layout
            )
            ref_dq = dequantize_nvfp4_reference(
                ref_fp4, ref_sf, inputs["global_scale"], scale_layout=c.scale_layout
            )
            assert torch.isfinite(actual_dq).all().item(), (
                f"{c.name}: non-finite output"
            )
            rel_l2 = float((actual_dq - ref_dq).norm() / ref_dq.norm().clamp_min(1e-6))
            rel_tol = 0.03 if fast_math else 0.015
            assert rel_l2 < rel_tol, (
                f"{c.name}: dequantized NVFP4 rel_l2={rel_l2:.6f} >= {rel_tol}"
            )
            assert torch.isfinite(res_out).all().item(), (
                f"{c.name}: non-finite residual_out"
            )
            one_ulp = (torch.nextafter(ref_res, res_out) - ref_res).abs()
            assert ((res_out - ref_res).abs() <= one_ulp).all().item(), (
                f"{c.name}: residual_out differs from reference by >1 ULP"
            )

        # Pre-warm fused and eager arms strictly before PreparationSession / freeze.
        _run_fused(False)
        _run_fused(True)
        _run_eager()
        torch.cuda.synchronize(device)

        tma_ok, tma_reason = _b12x_unfused_support(c)
        b12x_us: float | None = None

        if tma_ok:
            nvfp4_plan = nvfp4.plan(c.m, c.d)
            nvfp4_outputs = nvfp4.allocate_outputs(nvfp4_plan, device=device)
            _, y_warm = _apply_native_boundary_stage(
                residual=inputs["residual"],
                sublayer=inputs["sublayer"],
                gate=inputs["gate"],
                bias_1d=inputs["bias_1d"],
                weight=inputs["weight"],
                bias=inputs["bias"],
                next_scale=inputs["next_scale"],
                next_shift=inputs["next_shift"],
                norm_mode=c.norm_mode,
                eps=c.eps,
            )
            config = nvfp4_plan.contract.default_config(nvfp4_plan.query, None)
            launch = compile_bf16_to_fp4_tma(
                c.m, c.d, liveness_strategy=config.liveness_strategy
            )
            launch(
                y_warm,
                inputs["global_scale"],
                nvfp4_outputs.packed_a_flat,
                nvfp4_outputs.scale_flat,
            )
            torch.cuda.synchronize(device)

            request = nvfp4_plan.request(
                name=f"nvfp4_{c.name}",
                prepare_call=lambda state,
                y_w=y_warm,
                gs=inputs["global_scale"],
                outs=nvfp4_outputs: (
                    PreparedCall(
                        run=lambda: state.run(y_w, gs, outs),
                        owners=(y_w, gs, outs.packed_a_storage, outs.scale_storage),
                    )
                ),
            )
            with PreparationSession(
                device=device, autotune=False, reclaim_programs=False
            ) as session:
                session.prepare((request,))
                session.freeze()

                def _run_b12x() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    return _unfused_b12x(
                        plan=nvfp4_plan,
                        outputs=nvfp4_outputs,
                        residual=inputs["residual"],
                        sublayer=inputs["sublayer"],
                        gate=inputs["gate"],
                        global_scale=inputs["global_scale"],
                        bias_1d=inputs["bias_1d"],
                        weight=inputs["weight"],
                        bias=inputs["bias"],
                        next_scale=inputs["next_scale"],
                        next_shift=inputs["next_shift"],
                        norm_mode=c.norm_mode,
                        eps=c.eps,
                    )

                _run_b12x()
                torch.cuda.synchronize(device)
                g_fused = capture_cuda_graph(lambda: _run_fused(False), warmup=warmup)
                g_pdl = capture_cuda_graph(lambda: _run_fused(True), warmup=warmup)
                g_eager = capture_cuda_graph(_run_eager, warmup=warmup)
                g_b12x = capture_cuda_graph(_run_b12x, warmup=warmup)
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
                    eager_us = statistics.median(
                        bench_cuda_graph(g_eager, replays=iters, l2_flush=l2_flush)[
                            "replay_us"
                        ]
                    )
                    b12x_us = statistics.median(
                        bench_cuda_graph(g_b12x, replays=iters, l2_flush=l2_flush)[
                            "replay_us"
                        ]
                    )
                finally:
                    g_fused.reset()
                    g_pdl.reset()
                    g_eager.reset()
                    g_b12x.reset()
        else:
            g_fused = capture_cuda_graph(lambda: _run_fused(False), warmup=warmup)
            g_pdl = capture_cuda_graph(lambda: _run_fused(True), warmup=warmup)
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
                eager_us = statistics.median(
                    bench_cuda_graph(g_eager, replays=iters, l2_flush=l2_flush)[
                        "replay_us"
                    ]
                )
            finally:
                g_fused.reset()
                g_pdl.reset()
                g_eager.reset()

        vs_eager = eager_us / fused_us
        vs_b12x = None if b12x_us is None else (b12x_us / fused_us)
        bw_gb_s = (c.hbm_bytes() / (fused_us * 1e-6)) / 1e9
        b12x_str = f"{b12x_us:>9.2f}" if b12x_us is not None else f"{'n/a':>9}"
        vs_b12x_str = f"{vs_b12x:>7.2f}x" if vs_b12x is not None else f"{'n/a':>8}"
        print(
            f"{c.name:<24} {fused_us:>9.2f} {pdl_us:>8.2f} {eager_us:>9.2f} "
            f"{b12x_str} {vs_eager:>8.2f}x {vs_b12x_str} {bw_gb_s:>8.1f}"
        )
        results.append(
            {
                **asdict(c),
                "hbm_bytes": c.hbm_bytes(),
                "fused_us": fused_us,
                "fused_pdl_us": pdl_us,
                "eager_pytorch_us": eager_us,
                "b12x_unfused_supported": tma_ok,
                "b12x_unfused_reason": tma_reason,
                "b12x_unfused_us": b12x_us,
                "speedup_vs_eager": vs_eager,
                "speedup_vs_b12x": vs_b12x,
                "fused_gb_per_s": bw_gb_s,
            }
        )

    payload = {
        "mode": "gpu",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "warmup": warmup,
        "iters": iters,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2,
        "fast_math": fast_math,
        "cases": results,
    }
    _write_json(json_out, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate geometry on CPU without CUDA"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--fast-math", action="store_true", default=False)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.iters <= 0:
        parser.error("--iters must be > 0")
    if args.l2_flush_bytes < 0:
        parser.error("--l2-flush-bytes must be >= 0")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if not cases:
        raise SystemExit(f"No benchmark cases matched --filter {args.filter!r}")
    if args.dry_run:
        run_dry_run(
            cases,
            warmup=args.warmup,
            iters=args.iters,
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
            verify=args.verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
