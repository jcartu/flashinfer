# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark: single-launch FusedLayerNormQuantNvfp4Kernel vs
copy-free native-dtype eager PyTorch and shipping b12x.quantization.nvfp4
(unfused F.layer_norm + TMA NVFP4 quantizer where supported).

Usage:
  python benchmarks/experimental/b12x/bench_fused_layer_norm_quant_nvfp4.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_layer_norm_quant_nvfp4.py --dry-run --json-out /tmp/out/dry.json
  python benchmarks/experimental/b12x/bench_fused_layer_norm_quant_nvfp4.py --iters 20 --cold-l2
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
from b12x.quantization._fused_layer_norm_quant_nvfp4 import (
    FusedLayerNormQuantNvfp4Kernel,
    MMA_TILE_M,
    allocate_outputs,
    compile_fused_layer_norm_quant_nvfp4,
    fused_layer_norm_quant_nvfp4,
    scale_storage_shape,
)
from b12x.quantization._fused_layer_norm_quant_nvfp4_reference import (
    dequantize_nvfp4,
    fused_layer_norm_quant_nvfp4_reference,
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
    "fp32": torch.float32,
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    m: int
    n: int
    dtype: str = "bf16"
    has_residual: bool = False
    has_residual_out: bool = False
    has_affine: bool = True
    has_adaln: bool = False
    batch_size: int = 1
    scale_layout: str = "swizzled"
    eps: float = 1e-5

    def hbm_bytes(self) -> int:
        elem = 2 if self.dtype in ("bf16", "fp16") else 4
        read_b = self.m * self.n * elem
        if self.has_residual:
            read_b += self.m * self.n * elem
        if self.has_affine:
            read_b += 2 * self.n * elem
        if self.has_adaln:
            read_b += 2 * self.batch_size * self.n * elem
        read_b += 4  # global_scale
        s_rows, s_cols = scale_storage_shape(
            self.m, self.n, scale_layout=self.scale_layout
        )
        write_b = self.m * (self.n // 2) + s_rows * s_cols
        if self.has_residual_out:
            write_b += self.m * self.n * elem
        return read_b + write_b


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Small/tail and DiT decode shapes (shipping b12x TMA unavailable: M%128!=0 or N%128!=0)
    BenchCase("tail_m16_n48_bf16", 16, 48, "bf16", True, True, True, False, 1),
    BenchCase("tail_m64_n80_bf16", 64, 80, "bf16", False, False, False, True, 4),
    BenchCase("dit_m1_n768_adaln", 1, 768, "bf16", False, False, False, True, 1),
    BenchCase("dit_m4_n1536_adaln", 4, 1536, "bf16", False, False, False, True, 2),
    BenchCase("dit_m16_n2560_adaln", 16, 2560, "bf16", True, True, False, True, 4),
    BenchCase("dit_m64_n3072_adaln", 64, 3072, "bf16", False, False, False, True, 4),
    BenchCase("llm_m1_n4096_res", 1, 4096, "bf16", True, True, True, False, 1),
    BenchCase("llm_m16_n5120_res", 16, 5120, "bf16", True, True, True, False, 1),
    BenchCase("llm_m64_n7168_res", 64, 7168, "bf16", True, True, True, False, 1),
    # Aligned 128-multiple BF16 swizzled shapes (shipping b12x TMA baseline supported!)
    BenchCase("dit_m256_n768_bf16", 256, 768, "bf16", False, False, True, False, 1),
    BenchCase("dit_m256_n1536_adaln", 256, 1536, "bf16", False, False, False, True, 4),
    BenchCase("dit_m1024_n2560_adaln", 1024, 2560, "bf16", True, False, False, True, 8),
    BenchCase(
        "dit_m1024_n3072_adaln", 1024, 3072, "bf16", False, False, False, True, 8
    ),
    BenchCase(
        "dit_m1024_n3840_adaln", 1024, 3840, "bf16", False, False, False, True, 8
    ),
    BenchCase("llm_m256_n4096_bf16", 256, 4096, "bf16", True, True, True, False, 1),
    BenchCase("llm_m1024_n5120_bf16", 1024, 5120, "bf16", True, True, True, False, 1),
    BenchCase("llm_m1024_n7168_bf16", 1024, 7168, "bf16", True, True, True, False, 1),
    BenchCase("llm_m4096_n4096_bf16", 4096, 4096, "bf16", True, False, True, False, 1),
    BenchCase("llm_m4096_n8192_bf16", 4096, 8192, "bf16", True, False, True, False, 1),
    # Non-BF16 / linear-layout shapes (shipping b12x TMA explicitly unavailable)
    BenchCase("llm_m256_n4096_fp16", 256, 4096, "fp16", True, False, True, False, 1),
    BenchCase(
        "llm_m256_n4096_linear",
        256,
        4096,
        "bf16",
        False,
        False,
        True,
        False,
        1,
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
    if case.n <= 0 or case.n % 128 != 0:
        reasons.append(f"N={case.n} (requires multiple of 128)")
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
    x: torch.Tensor,
    global_scale: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact FP64-LayerNorm + native block-16 NVFP4 reference oracle."""
    return fused_layer_norm_quant_nvfp4_reference(
        x=x,
        global_scale=global_scale,
        residual=residual,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
        scale_layout=scale_layout,
    )


def _apply_native_norm_and_mod(
    *,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    shift: torch.Tensor | None,
    scale: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Copy-free native-dtype LayerNorm (+ optional residual + optional AdaLN)."""
    h = x + residual if residual is not None else x
    res_out = h if residual is not None else None
    n = int(x.shape[1])
    y = F.layer_norm(h, (n,), weight, bias, eps)
    if scale is not None or shift is not None:
        m = int(x.shape[0])
        b = int(scale.shape[0]) if scale is not None else int(shift.shape[0])  # type: ignore[union-attr]
        seq_len = m // b
        y_3d = y.view(b, seq_len, n)
        if scale is not None:
            y_3d = y_3d * (1.0 + scale.unsqueeze(1))
        if shift is not None:
            y_3d = y_3d + shift.unsqueeze(1)
        y = y_3d.reshape(m, n)
    return y, res_out


def _unfused_pytorch(
    *,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
    scale_layout: str = "swizzled",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Copy-free native-dtype eager PyTorch baseline (``out=None``, no ``.copy_()``).

    Keeps residual add, ``F.layer_norm``, and AdaLN in ``x.dtype`` without
    redundant full-tensor FP32 materialization, then applies block-16 NVFP4
    quantization directly on the resulting tensor.
    """
    y, res_out = _apply_native_norm_and_mod(
        x=x,
        residual=residual,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
    )
    m, n = int(y.shape[0]), int(y.shape[1])
    num_blocks = n // SF_VEC_SIZE
    blocks = y.view(m, num_blocks, SF_VEC_SIZE)
    block_max = blocks.abs().amax(dim=-1).to(torch.float32)
    gs = global_scale.reshape(())
    sf_fp8 = (
        (block_max * gs / FLOAT4_E2M1_MAX)
        .clamp(max=FLOAT8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    q_scale = sf_fp8.to(torch.float32)
    active = (q_scale != 0.0) & (gs != 0.0)
    value_scale = torch.where(
        active, q_scale / gs, torch.zeros_like(q_scale)
    ).unsqueeze(-1)
    mag = blocks.abs()
    nib = torch.zeros(mag.shape, dtype=torch.uint8, device=y.device)
    nib = torch.where((mag > value_scale * 0.25) & (mag < value_scale * 0.75), 1, nib)
    nib = torch.where((mag >= value_scale * 0.75) & (mag <= value_scale * 1.25), 2, nib)
    nib = torch.where((mag > value_scale * 1.25) & (mag < value_scale * 1.75), 3, nib)
    nib = torch.where((mag >= value_scale * 1.75) & (mag <= value_scale * 2.5), 4, nib)
    nib = torch.where((mag > value_scale * 2.5) & (mag < value_scale * 3.5), 5, nib)
    nib = torch.where((mag >= value_scale * 3.5) & (mag <= value_scale * 5.0), 6, nib)
    nib = torch.where(mag > value_scale * 5.0, 7, nib)
    nib = torch.where(active.unsqueeze(-1), nib, torch.zeros_like(nib))
    sign_bit = ((blocks < 0) & (nib != 0)).to(torch.uint8) << 3
    encoded = (nib | sign_bit).reshape(m, n // 2, 2)
    packed = encoded[..., 0] | (encoded[..., 1] << 4)
    if scale_layout == "swizzled":
        scales_out = swizzle_block_scale(sf_fp8)
    else:
        scales_out = sf_fp8
    return packed, scales_out, res_out


def _unfused_b12x(
    *,
    plan: Any,
    outputs: Any,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    residual: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Copy-free native-dtype F.layer_norm + shipping b12x.quantization.nvfp4 TMA arm."""
    y, res_out = _apply_native_norm_and_mod(
        x=x,
        residual=residual,
        weight=weight,
        bias=bias,
        shift=shift,
        scale=scale,
        eps=eps,
    )
    nvfp4.run(plan=plan, x=y, global_scale=global_scale, outputs=outputs)
    return (
        outputs.packed_a_storage.view(y.shape[0], y.shape[1] // 2),
        outputs.scale_flat,
        res_out,
    )


def _make_inputs(case: BenchCase, *, device: torch.device, seed: int) -> dict[str, Any]:
    dtype = _STR_TO_TORCH_DTYPE[case.dtype]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = torch.randn((case.m, case.n), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    residual = (
        (torch.randn((case.m, case.n), generator=gen, dtype=torch.float32) * 0.5).to(
            device=device, dtype=dtype
        )
        if case.has_residual
        else None
    )
    weight = (
        (1.0 + 0.1 * torch.randn((case.n,), generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
        if case.has_affine
        else None
    )
    bias = (
        (0.05 * torch.randn((case.n,), generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
        if case.has_affine
        else None
    )
    shift = (
        (
            0.1
            * torch.randn((case.batch_size, case.n), generator=gen, dtype=torch.float32)
        ).to(device=device, dtype=dtype)
        if case.has_adaln
        else None
    )
    scale = (
        (
            0.1
            * torch.randn((case.batch_size, case.n), generator=gen, dtype=torch.float32)
        ).to(device=device, dtype=dtype)
        if case.has_adaln
        else None
    )
    global_scale = torch.tensor([6.0], dtype=torch.float32, device=device)
    return {
        "x": x.contiguous(),
        "residual": None if residual is None else residual.contiguous(),
        "weight": None if weight is None else weight.contiguous(),
        "bias": None if bias is None else bias.contiguous(),
        "shift": None if shift is None else shift.contiguous(),
        "scale": None if scale is None else scale.contiguous(),
        "global_scale": global_scale,
    }


def _write_json(path_str: str | None, payload: dict[str, Any]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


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
    """Validate geometry, kernel construction, and baseline gating on CPU without CUDA."""
    # Never issue GPU queries on dry-run; resolve fallback L2 size statically.
    resolved_l2 = (
        (int(l2_flush_bytes) if l2_flush_bytes > 0 else _FALLBACK_L2_FLUSH_BYTES)
        if cold_l2
        else 0
    )
    header = (
        f"{'case':<24} {'M':>4} {'N':>5} {'dtype':<5} {'thr':>4} {'bpt':>3} "
        f"{'b12x_tma':<12} {'hbm_KB':>9}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, Any]] = []
    for c in cases:
        k = FusedLayerNormQuantNvfp4Kernel(
            hidden_size=c.n,
            in_dtype=c.dtype,
            has_residual=c.has_residual,
            has_residual_out=c.has_residual_out,
            weight_dtype=c.dtype if c.has_affine else None,
            bias_dtype=c.dtype if c.has_affine else None,
            shift_dtype=c.dtype if c.has_adaln else None,
            scale_dtype=c.dtype if c.has_adaln else None,
            scale_layout=c.scale_layout,
            use_pdl=True,
            fast_math=fast_math,
        )
        tma_ok, tma_reason = _b12x_unfused_support(c)
        tma_label = "supported" if tma_ok else "unsupported"
        print(
            f"{c.name:<24} {c.m:>4} {c.n:>5} {c.dtype:<5} {k.threads_per_cta:>4} "
            f"{k.blocks_per_thread:>3} {tma_label:<12} {c.hbm_bytes() / 1024.0:>9.2f}"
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

    # Lightweight CPU smoke-check exercising _reference and _unfused_pytorch.
    smoke_case = BenchCase("dry_cpu_smoke", 8, 48, "bf16", True, False, True, True, 2)
    smoke_inputs = _make_inputs(smoke_case, device=torch.device("cpu"), seed=2026)
    ref_fp4, ref_sf, _ = _reference(
        x=smoke_inputs["x"],
        global_scale=smoke_inputs["global_scale"],
        residual=smoke_inputs["residual"],
        weight=smoke_inputs["weight"],
        bias=smoke_inputs["bias"],
        shift=smoke_inputs["shift"],
        scale=smoke_inputs["scale"],
        eps=smoke_case.eps,
        scale_layout=smoke_case.scale_layout,
    )
    eager_fp4, eager_sf, _ = _unfused_pytorch(
        x=smoke_inputs["x"],
        global_scale=smoke_inputs["global_scale"],
        residual=smoke_inputs["residual"],
        weight=smoke_inputs["weight"],
        bias=smoke_inputs["bias"],
        shift=smoke_inputs["shift"],
        scale=smoke_inputs["scale"],
        eps=smoke_case.eps,
        scale_layout=smoke_case.scale_layout,
    )
    assert ref_fp4.shape == (8, 24) and eager_fp4.shape == (8, 24)
    assert ref_sf.shape == (128, 4) and eager_sf.shape == (128, 4)
    ref_dq = dequantize_nvfp4(
        ref_fp4, ref_sf, smoke_inputs["global_scale"], scale_layout="swizzled"
    )
    eager_dq = dequantize_nvfp4(
        eager_fp4, eager_sf, smoke_inputs["global_scale"], scale_layout="swizzled"
    )
    assert torch.isfinite(ref_dq).all().item() and torch.isfinite(eager_dq).all().item()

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
    """Run SM120 CUDA Graph benchmarks with warm/cold L2 and baseline arms."""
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
        out_fp4, out_scales = allocate_outputs(
            c.m, c.n, scale_layout=c.scale_layout, device=device
        )
        residual_out = torch.empty_like(inputs["x"]) if c.has_residual_out else None

        # Pre-compile fused arms strictly before PreparationSession / freeze.
        for pdl in (False, True):
            compile_fused_layer_norm_quant_nvfp4(
                hidden_size=c.n,
                in_dtype=c.dtype,
                has_residual=c.has_residual,
                has_residual_out=c.has_residual_out,
                weight_dtype=c.dtype if c.has_affine else None,
                bias_dtype=c.dtype if c.has_affine else None,
                shift_dtype=c.dtype if c.has_adaln else None,
                scale_dtype=c.dtype if c.has_adaln else None,
                scale_layout=c.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
                device=device,
            )

        def _run_fused(pdl: bool) -> None:
            fused_layer_norm_quant_nvfp4(
                x=inputs["x"],
                global_scale=inputs["global_scale"],
                out_fp4=out_fp4,
                out_scales=out_scales,
                residual=inputs["residual"],
                residual_out=residual_out,
                weight=inputs["weight"],
                bias=inputs["bias"],
                shift=inputs["shift"],
                scale=inputs["scale"],
                eps=c.eps,
                scale_layout=c.scale_layout,
                use_pdl=pdl,
                fast_math=fast_math,
            )

        def _run_eager() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            return _unfused_pytorch(
                x=inputs["x"],
                global_scale=inputs["global_scale"],
                residual=inputs["residual"],
                weight=inputs["weight"],
                bias=inputs["bias"],
                shift=inputs["shift"],
                scale=inputs["scale"],
                eps=c.eps,
                scale_layout=c.scale_layout,
            )

        # Always perform an uncaptured correctness launch even when warmup == 0.
        if verify:
            out_fp4.fill_(0xA5)
            out_scales.view(torch.uint8).fill_(0x5A)
            _run_fused(False)
            ref_fp4, ref_sf, ref_res = _reference(
                x=inputs["x"],
                global_scale=inputs["global_scale"],
                residual=inputs["residual"],
                weight=inputs["weight"],
                bias=inputs["bias"],
                shift=inputs["shift"],
                scale=inputs["scale"],
                eps=c.eps,
                scale_layout=c.scale_layout,
            )
            torch.cuda.synchronize(device)
            actual_dq = dequantize_nvfp4(
                out_fp4, out_scales, inputs["global_scale"], scale_layout=c.scale_layout
            )
            ref_dq = dequantize_nvfp4(
                ref_fp4, ref_sf, inputs["global_scale"], scale_layout=c.scale_layout
            )
            assert torch.isfinite(actual_dq).all().item(), (
                f"{c.name}: non-finite output"
            )
            rel_err = float(
                ((actual_dq - ref_dq).norm() / ref_dq.norm().clamp(min=1e-6)).item()
            )
            assert rel_err < 0.02, (
                f"{c.name} (fast_math={fast_math}): L2 rel_err={rel_err:.6f} >= 0.02"
            )
            if residual_out is not None and ref_res is not None:
                torch.testing.assert_close(residual_out, ref_res, atol=0.0, rtol=0.0)

        # Pre-warm standalone eager and fused arms before any freezing session.
        _run_fused(False)
        _run_fused(True)
        _run_eager()
        torch.cuda.synchronize(device)

        tma_ok, tma_reason = _b12x_unfused_support(c)
        b12x_us: float | None = None

        if tma_ok:
            nvfp4_plan = nvfp4.plan(c.m, c.n)
            nvfp4_outputs = nvfp4.allocate_outputs(nvfp4_plan, device=device)
            y_warm, _ = _apply_native_norm_and_mod(
                x=inputs["x"],
                residual=inputs["residual"],
                weight=inputs["weight"],
                bias=inputs["bias"],
                shift=inputs["shift"],
                scale=inputs["scale"],
                eps=c.eps,
            )
            config = nvfp4_plan.contract.default_config(nvfp4_plan.query, None)
            launch = compile_bf16_to_fp4_tma(
                c.m, c.n, liveness_strategy=config.liveness_strategy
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
                outs=nvfp4_outputs: PreparedCall(
                    run=lambda: state.run(y_w, gs, outs),
                ),
            )
            with PreparationSession(
                device=device, autotune=False, reclaim_programs=False
            ) as session:
                session.prepare((request,))
                session.freeze()

                def _run_b12x() -> tuple[
                    torch.Tensor, torch.Tensor, torch.Tensor | None
                ]:
                    return _unfused_b12x(
                        plan=nvfp4_plan,
                        outputs=nvfp4_outputs,
                        x=inputs["x"],
                        global_scale=inputs["global_scale"],
                        residual=inputs["residual"],
                        weight=inputs["weight"],
                        bias=inputs["bias"],
                        shift=inputs["shift"],
                        scale=inputs["scale"],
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
    parser.add_argument("--no-verify", action="store_true")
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
            verify=not args.no_verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
