# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark for single-launch FusedActMxfp6Kernel vs unfused baselines.

Compares:
  1. ``fused_act_mxfp6``: single-launch SM120 CuTe-DSL fused activation +
     block-32 UE8M0 + 4-in-3-byte packed MXFP6 E3M2 quantizer (PDL off and on).
  2. ``unfused_pytorch``: copy-free native-dtype eager PyTorch activation +
     vectorized MXFP6 E3M2 quantization (``out=None``, no redundant full-tensor
     FP32 materialization or ``.copy_()`` inside CUDA-graph closures).
  3. ``unfused_b12x_mxfp6``: copy-free native-dtype activation + shipping
     ``b12x.quantization.mxfp6.compile_bf16_to_fp6_tma(..., fmt="e3m2", emit="packed")``
     on shapes natively supported by the shipping TMA quantizer (``bfloat16``,
     ``M % 128 == 0``, ``I % 128 == 0``, ``scale_layout == "swizzled"``).
     Unsupported shapes are reported explicitly as unavailable.

Usage:
  python benchmarks/experimental/b12x/bench_fused_act_mxfp6.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_act_mxfp6.py --dry-run --cold-l2 --json-out /tmp/out/dry.json
  python benchmarks/experimental/b12x/bench_fused_act_mxfp6.py --iters 50 --cold-l2
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from b12x._lib.fp6 import _decode_fp6_e3m2, pack_fp6_codes_tensor
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.preparation import PreparationSession
from b12x.quantization._fused_act_mxfp6 import (
    GATED_ACTIVATIONS,
    MXFP6_BLOCK_SIZE,
    MXFP6_E3M2_MAX,
    SUPPORTED_ACTIVATIONS,
    SUPPORTED_GATE_LAYOUTS,
    SUPPORTED_SCALE_LAYOUTS,
    FusedActMxfp6Kernel,
    allocate_fused_act_mxfp6_outputs,
    compile_fused_act_mxfp6,
    fused_act_mxfp6,
    mxfp6_output_shapes,
)
from b12x.quantization._fused_act_mxfp6_reference import (
    dequantize_mxfp6,
    fused_act_mxfp6_reference,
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
    num_tokens: int
    intermediate_size: int
    activation: str = "silu_and_mul"
    gate_layout: str = "w13"

    def fused_hbm_bytes(self, *, scale_layout: str) -> int:
        in_cols = (
            self.intermediate_size * 2
            if self.activation in GATED_ACTIVATIONS
            else self.intermediate_size
        )
        packed_shape, scale_shape = mxfp6_output_shapes(
            self.num_tokens, self.intermediate_size, scale_layout=scale_layout
        )
        read_bytes = self.num_tokens * in_cols * 2
        write_bytes = (packed_shape[0] * packed_shape[1]) + (
            scale_shape[0] * scale_shape[1]
        )
        return read_bytes + write_bytes


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Decode / small-M LLM & DiT shapes (M in {1, 4, 16, 64})
    BenchCase("silu_m1_i2048", 1, 2048, "silu_and_mul", "w13"),
    BenchCase("silu_m1_i4096", 1, 4096, "silu_and_mul", "w13"),
    BenchCase("silu_m1_i8192", 1, 8192, "silu_and_mul", "w13"),
    BenchCase("silu_m4_i4096", 4, 4096, "silu_and_mul", "w13"),
    BenchCase("silu_m16_i6144", 16, 6144, "silu_and_mul", "w13"),
    BenchCase("silu_m64_i14336", 64, 14336, "silu_and_mul", "w13"),
    # Prefill / DiT shapes aligned to 128 (eligible for shipping b12x MXFP6 TMA arm)
    BenchCase("silu_m256_i3072", 256, 3072, "silu_and_mul", "w13"),
    BenchCase("silu_m256_i8192", 256, 8192, "silu_and_mul", "w13"),
    BenchCase("silu_m1024_i12288", 1024, 12288, "silu_and_mul", "w13"),
    BenchCase("silu_m4096_i16384", 4096, 16384, "silu_and_mul", "w13"),
    # GeGLU / GELU-tanh / ReLU2 coverage across LLM & DiT widths
    BenchCase("gelu_mul_m256_i4096", 256, 4096, "gelu_and_mul", "w31"),
    BenchCase("gelu_tanh_m256_i6144", 256, 6144, "gelu_tanh", "w13"),
    BenchCase("relu2_m1024_i14336", 1024, 14336, "relu2", "w13"),
    # Non-power-of-two tail widths
    BenchCase("tail_m4_i32", 4, 32, "gelu_tanh", "w13"),
    BenchCase("tail_m16_i96", 16, 96, "silu_and_mul", "w13"),
    BenchCase("tail_m64_i160", 64, 160, "relu2", "w13"),
)


def b12x_mxfp6_baseline_support(
    *,
    num_tokens: int,
    intermediate_size: int,
    scale_layout: str,
    input_dtype: torch.dtype,
) -> tuple[bool, str | None]:
    """Return ``(is_supported, reason)`` for shipping ``b12x.quantization.mxfp6`` TMA."""
    if input_dtype is not torch.bfloat16:
        return (
            False,
            f"shipping b12x.quantization.mxfp6 TMA requires bfloat16 (got {input_dtype})",
        )
    if scale_layout != "swizzled":
        return (
            False,
            "shipping b12x.quantization.mxfp6 TMA only emits swizzled 128x4 scales",
        )
    if num_tokens <= 0 or num_tokens % 128 != 0:
        return (
            False,
            f"shipping b12x.quantization.mxfp6 TMA requires M % 128 == 0 (got M={num_tokens})",
        )
    if intermediate_size <= 0 or intermediate_size % 128 != 0:
        return (
            False,
            f"shipping b12x.quantization.mxfp6 TMA requires I % 128 == 0 (got I={intermediate_size})",
        )
    return True, None


def _build_native_e3m2_tables(
    dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build native-dtype midpoints and 6-bit code table for copy-free PyTorch baseline."""
    pos_vals = torch.tensor(
        [_decode_fp6_e3m2(code) for code in range(32)],
        dtype=torch.float32,
        device="cpu",
    )
    midpoints = (0.5 * (pos_vals[:-1] + pos_vals[1:])).to(dtype=dtype)
    # bucketize assigns ties to the lower code. Odd lower codes must round up.
    midpoints[1::2] = torch.nextafter(
        midpoints[1::2], torch.zeros_like(midpoints[1::2])
    )
    midpoints = midpoints.to(device=device)
    codes = torch.arange(32, dtype=torch.uint8, device=device)
    return midpoints.contiguous(), codes.contiguous()


def _native_activation(
    x: torch.Tensor,
    *,
    activation: str,
    gate_layout: str,
) -> torch.Tensor:
    """Copy-free native-dtype PyTorch activation (``out=None``, stays in ``x.dtype``)."""
    if activation in GATED_ACTIVATIONS:
        width = x.shape[1] // 2
        if gate_layout == "w13":
            up, gate = x[:, :width], x[:, width:]
        else:
            gate, up = x[:, :width], x[:, width:]
        if activation == "silu_and_mul":
            return F.silu(gate) * up
        return F.gelu(gate, approximate="tanh") * up
    if activation == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    v = F.relu(x)
    return v * v


def _reference_act_mxfp6(
    x: torch.Tensor,
    *,
    activation: str,
    gate_layout: str,
    scale_layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference helper exercised directly in CPU unit tests."""
    return fused_act_mxfp6_reference(
        x,
        activation=activation,
        gate_layout=gate_layout,
        scale_layout=scale_layout,
    )


def _unfused_pytorch_act_mxfp6(
    x: torch.Tensor,
    *,
    activation: str,
    gate_layout: str,
    scale_layout: str,
    midpoints: torch.Tensor,
    mag_codes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype eager PyTorch activation + MXFP6 E3M2 quantizer."""
    act = _native_activation(x, activation=activation, gate_layout=gate_layout)
    m, width = act.shape
    num_blocks = width // MXFP6_BLOCK_SIZE
    blocks = act.reshape(m, num_blocks, MXFP6_BLOCK_SIZE)
    block_max = blocks.abs().amax(dim=-1)
    ratio = block_max.float() / float(MXFP6_E3M2_MAX)
    bits = ratio.view(torch.int32)
    ue_i32 = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    ue_i32 = torch.where(ratio <= 0.0, torch.zeros_like(ue_i32), ue_i32.clamp(0, 255))
    ue = ue_i32.to(torch.uint8)
    inv_scale = torch.where(
        ue_i32 == 0,
        torch.zeros_like(ratio),
        torch.exp2((127 - ue_i32).to(torch.float32)),
    ).to(dtype=act.dtype)
    scaled = blocks * inv_scale.unsqueeze(-1)
    abs_clamped = scaled.abs().clamp(max=float(MXFP6_E3M2_MAX))
    idx = torch.bucketize(abs_clamped.reshape(m, width), midpoints)
    mag = mag_codes[idx]
    sign_bit = torch.signbit(scaled.reshape(m, width)).to(torch.uint8) << 5
    nonzero = (
        (ue != 0)
        .unsqueeze(-1)
        .expand(m, num_blocks, MXFP6_BLOCK_SIZE)
        .reshape(m, width)
    )
    codes = torch.where(nonzero, mag | sign_bit, torch.zeros_like(mag))
    packed = pack_fp6_codes_tensor(codes)
    if scale_layout == "swizzled":
        scales = swizzle_block_scale(ue.view(torch.float8_e8m0fnu)).view(torch.uint8)
    else:
        scales = ue
    return packed, scales


def _unfused_b12x_mxfp6_act_quant(
    x: torch.Tensor,
    *,
    activation: str,
    gate_layout: str,
    tma_launch,
    unit_gs: torch.Tensor,
    tma_out,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy-free native-dtype BF16 activation + shipping ``b12x.quantization.mxfp6`` TMA."""
    act = _native_activation(x, activation=activation, gate_layout=gate_layout)
    tma_launch(act, unit_gs, tma_out.packed_a_flat, tma_out.scale_flat)
    return tma_out.packed_a_storage.squeeze(0), tma_out.scale_storage


def _resolve_dry_run_l2_flush_bytes(*, cold_l2: bool, l2_flush_bytes: int) -> int:
    if not cold_l2:
        return 0
    if l2_flush_bytes < 0:
        raise ValueError(f"l2_flush_bytes must be non-negative, got {l2_flush_bytes}")
    if l2_flush_bytes > 0:
        return int(l2_flush_bytes)
    return int(_FALLBACK_L2_FLUSH_BYTES)


def _write_json_out(path_str: str | None, payload: dict[str, object]) -> None:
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
    scale_layout: str,
    dtype_name: str,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
    json_out: str | None,
) -> dict[str, object]:
    """Validate benchmark geometry and baseline eligibility on CPU with zero GPU queries."""
    input_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    resolved_l2 = _resolve_dry_run_l2_flush_bytes(
        cold_l2=cold_l2, l2_flush_bytes=l2_flush_bytes
    )
    rows: list[dict[str, object]] = []
    header = (
        f"{'case':<22} {'M':>5} {'I':>6} {'act':<13} {'gate':<4} "
        f"{'b12x_tma':<9} {'hbm_KB':>10}"
    )
    print(header)
    print("-" * len(header))
    for c in cases:
        kernel = FusedActMxfp6Kernel(
            intermediate_size=c.intermediate_size,
            activation=c.activation,
            gate_layout=c.gate_layout,
            scale_layout=scale_layout,
            input_dtype=input_dtype,
            use_pdl=True,
            fast_math=fast_math,
        )
        tma_ok, tma_reason = b12x_mxfp6_baseline_support(
            num_tokens=c.num_tokens,
            intermediate_size=c.intermediate_size,
            scale_layout=scale_layout,
            input_dtype=input_dtype,
        )
        hbm_bytes = c.fused_hbm_bytes(scale_layout=scale_layout)
        print(
            f"{c.name:<22} {c.num_tokens:>5} {c.intermediate_size:>6} "
            f"{c.activation:<13} {kernel.gate_layout:<4} "
            f"{('yes' if tma_ok else 'n/a'):<9} {hbm_bytes / 1024.0:>10.2f}"
        )
        rows.append(
            {
                "case": c.name,
                "num_tokens": c.num_tokens,
                "intermediate_size": c.intermediate_size,
                "activation": c.activation,
                "gate_layout": kernel.gate_layout,
                "scale_layout": scale_layout,
                "dtype": dtype_name,
                "fused_hbm_bytes": hbm_bytes,
                "b12x_mxfp6_available": tma_ok,
                "b12x_mxfp6_unavailable_reason": tma_reason,
                "fused_us": None,
                "fused_pdl_us": None,
                "unfused_pytorch_us": None,
                "unfused_b12x_mxfp6_us": None,
            }
        )

    payload: dict[str, object] = {
        "benchmark": "bench_fused_act_mxfp6",
        "dry_run": True,
        "dtype": dtype_name,
        "scale_layout": scale_layout,
        "fast_math": bool(fast_math),
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes": resolved_l2,
        "l2_flush_bytes_source": (
            "disabled"
            if not cold_l2
            else ("explicit" if l2_flush_bytes > 0 else "dry_run_fallback")
        ),
        "warmup": int(warmup),
        "iters": int(iters),
        "cases": rows,
    }
    _write_json_out(json_out, payload)
    return payload


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    scale_layout: str,
    dtype_name: str,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes: int,
    warmup: int,
    iters: int,
    verify: bool,
    json_out: str | None,
) -> dict[str, object]:
    """Run SM120 CUDA-Graph benchmark with pre-warmed baselines and frozen session."""
    from b12x.quantization.mxfp6 import (
        allocate_bf16_to_fp6_tma_outputs,
        compile_bf16_to_fp6_tma,
    )

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is required to run GPU benchmarks (pass --dry-run on CPU)"
        )

    device = torch.device("cuda", torch.cuda.current_device())
    input_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    resolved_l2 = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, resolved_l2)
    midpoints, mag_codes = _build_native_e3m2_tables(input_dtype, device)
    unit_gs = torch.ones((1,), dtype=torch.float32, device=device)

    header = (
        f"{'case':<22} {'fused_us':>9} {'pdl_us':>8} {'pt_us':>9} {'vs_pt':>7} "
        f"{'b12x_us':>9} {'vs_b12x':>8} {'GB/s':>8}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict[str, object]] = []
    for c in cases:
        in_cols = (
            c.intermediate_size * 2
            if c.activation in GATED_ACTIVATIONS
            else c.intermediate_size
        )
        gen = torch.Generator(device="cpu").manual_seed(
            1009 + c.num_tokens * 31 + c.intermediate_size
        )
        x = (torch.randn((c.num_tokens, in_cols), generator=gen) * 1.25).to(
            device=device, dtype=input_dtype
        )
        packed_out, scale_out = allocate_fused_act_mxfp6_outputs(
            c.num_tokens, c.intermediate_size, scale_layout=scale_layout, device=device
        )

        # Pre-compile and pre-warm ALL kernels and unfused baselines strictly
        # BEFORE entering PreparationSession(..., reclaim_programs=False) + freeze().
        compiled_no_pdl = compile_fused_act_mxfp6(
            intermediate_size=c.intermediate_size,
            activation=c.activation,
            gate_layout=c.gate_layout,
            scale_layout=scale_layout,
            input_dtype=input_dtype,
            use_pdl=False,
            fast_math=fast_math,
            device=device,
        )
        compiled_pdl = compile_fused_act_mxfp6(
            intermediate_size=c.intermediate_size,
            activation=c.activation,
            gate_layout=c.gate_layout,
            scale_layout=scale_layout,
            input_dtype=input_dtype,
            use_pdl=True,
            fast_math=fast_math,
            device=device,
        )

        def _run_fused_no_pdl() -> None:
            fused_act_mxfp6(
                x,
                packed_out,
                scale_out,
                activation=c.activation,
                gate_layout=c.gate_layout,
                scale_layout=scale_layout,
                use_pdl=False,
                fast_math=fast_math,
                compiled=compiled_no_pdl,
            )

        def _run_fused_pdl() -> None:
            fused_act_mxfp6(
                x,
                packed_out,
                scale_out,
                activation=c.activation,
                gate_layout=c.gate_layout,
                scale_layout=scale_layout,
                use_pdl=True,
                fast_math=fast_math,
                compiled=compiled_pdl,
            )

        def _run_unfused_pytorch() -> tuple[torch.Tensor, torch.Tensor]:
            return _unfused_pytorch_act_mxfp6(
                x,
                activation=c.activation,
                gate_layout=c.gate_layout,
                scale_layout=scale_layout,
                midpoints=midpoints,
                mag_codes=mag_codes,
            )

        tma_ok, tma_reason = b12x_mxfp6_baseline_support(
            num_tokens=c.num_tokens,
            intermediate_size=c.intermediate_size,
            scale_layout=scale_layout,
            input_dtype=input_dtype,
        )
        tma_launch = None
        tma_out = None
        if tma_ok:
            tma_launch = compile_bf16_to_fp6_tma(
                c.num_tokens,
                c.intermediate_size,
                fmt="e3m2",
                emit="packed",
                per_row=False,
            )
            tma_out = allocate_bf16_to_fp6_tma_outputs(
                c.num_tokens,
                c.intermediate_size,
                device=device,
                emit="packed",
                zero_init=False,
            )

        def _run_unfused_b12x() -> tuple[torch.Tensor, torch.Tensor]:
            return _unfused_b12x_mxfp6_act_quant(
                x,
                activation=c.activation,
                gate_layout=c.gate_layout,
                tma_launch=tma_launch,
                unit_gs=unit_gs,
                tma_out=tma_out,
            )

        # Always execute at least one pre-warm / correctness launch even when --warmup 0.
        _run_fused_no_pdl()
        _run_fused_pdl()
        pt_packed, pt_scales = _run_unfused_pytorch()
        b12x_packed = None
        b12x_scales = None
        if tma_ok:
            b12x_packed, b12x_scales = _run_unfused_b12x()
        torch.cuda.synchronize(device)

        if verify:
            ref_packed, ref_scales = _reference_act_mxfp6(
                x,
                activation=c.activation,
                gate_layout=c.gate_layout,
                scale_layout=scale_layout,
            )
            ref_deq = dequantize_mxfp6(
                ref_packed,
                ref_scales,
                intermediate_size=c.intermediate_size,
                scale_layout=scale_layout,
            )
            fused_deq = dequantize_mxfp6(
                packed_out,
                scale_out,
                intermediate_size=c.intermediate_size,
                scale_layout=scale_layout,
            )
            pt_deq = dequantize_mxfp6(
                pt_packed,
                pt_scales,
                intermediate_size=c.intermediate_size,
                scale_layout=scale_layout,
            )
            cos_ref = float(
                F.cosine_similarity(
                    fused_deq.reshape(-1), ref_deq.reshape(-1), dim=0
                ).item()
            )
            assert cos_ref > 0.999, f"{c.name}: fused vs ref cosine={cos_ref}"
            cos_pt = float(
                F.cosine_similarity(
                    pt_deq.reshape(-1), ref_deq.reshape(-1), dim=0
                ).item()
            )
            assert cos_pt > 0.995, f"{c.name}: unfused_pytorch vs ref cosine={cos_pt}"
            if tma_ok and b12x_packed is not None and b12x_scales is not None:
                b12x_deq = dequantize_mxfp6(
                    b12x_packed,
                    b12x_scales,
                    intermediate_size=c.intermediate_size,
                    scale_layout="swizzled",
                )
                cos_b12x = float(
                    F.cosine_similarity(
                        b12x_deq.reshape(-1), ref_deq.reshape(-1), dim=0
                    ).item()
                )
                assert cos_b12x > 0.995, (
                    f"{c.name}: unfused_b12x_mxfp6 vs ref cosine={cos_b12x}"
                )

        if l2_flush is not None:
            l2_flush()
        torch.cuda.synchronize(device)

        with PreparationSession(
            device=device, autotune=False, reclaim_programs=False
        ) as session:
            session.freeze()
            g_fused = capture_cuda_graph(_run_fused_no_pdl, warmup=warmup)
            g_pdl = capture_cuda_graph(_run_fused_pdl, warmup=warmup)
            g_pt = capture_cuda_graph(_run_unfused_pytorch, warmup=warmup)
            g_b12x = (
                capture_cuda_graph(_run_unfused_b12x, warmup=warmup) if tma_ok else None
            )
            try:
                fused_samples = bench_cuda_graph(
                    g_fused, replays=iters, l2_flush=l2_flush
                )
                pdl_samples = bench_cuda_graph(g_pdl, replays=iters, l2_flush=l2_flush)
                pt_samples = bench_cuda_graph(g_pt, replays=iters, l2_flush=l2_flush)
                b12x_samples = (
                    bench_cuda_graph(g_b12x, replays=iters, l2_flush=l2_flush)
                    if g_b12x is not None
                    else None
                )
            finally:
                for graph in (g_fused, g_pdl, g_pt, g_b12x):
                    if graph is not None:
                        graph.reset()

        fused_us = float(statistics.median(fused_samples["replay_us"]))
        pdl_us = float(statistics.median(pdl_samples["replay_us"]))
        pt_us = float(statistics.median(pt_samples["replay_us"]))
        b12x_us = (
            float(statistics.median(b12x_samples["replay_us"]))
            if b12x_samples is not None
            else None
        )
        hbm_bytes = c.fused_hbm_bytes(scale_layout=scale_layout)
        gb_s = (hbm_bytes / (fused_us * 1e-6)) / 1e9
        vs_pt = pt_us / fused_us
        vs_b12x = (b12x_us / fused_us) if b12x_us is not None else None
        b12x_s = f"{b12x_us:>9.2f}" if b12x_us is not None else f"{'n/a':>9}"
        vs_b12x_s = f"{vs_b12x:>7.2f}x" if vs_b12x is not None else f"{'n/a':>8}"
        print(
            f"{c.name:<22} {fused_us:>9.2f} {pdl_us:>8.2f} {pt_us:>9.2f} "
            f"{vs_pt:>6.2f}x {b12x_s} {vs_b12x_s} {gb_s:>8.1f}"
        )
        rows.append(
            {
                "case": c.name,
                "num_tokens": c.num_tokens,
                "intermediate_size": c.intermediate_size,
                "activation": c.activation,
                "gate_layout": c.gate_layout,
                "scale_layout": scale_layout,
                "dtype": dtype_name,
                "fused_hbm_bytes": hbm_bytes,
                "fused_us": fused_us,
                "fused_pdl_us": pdl_us,
                "unfused_pytorch_us": pt_us,
                "speedup_vs_pytorch": vs_pt,
                "b12x_mxfp6_available": tma_ok,
                "b12x_mxfp6_unavailable_reason": tma_reason,
                "unfused_b12x_mxfp6_us": b12x_us,
                "speedup_vs_b12x_mxfp6": vs_b12x,
                "fused_gb_per_s": gb_s,
            }
        )

    payload: dict[str, object] = {
        "benchmark": "bench_fused_act_mxfp6",
        "dry_run": False,
        "device": str(device),
        "dtype": dtype_name,
        "scale_layout": scale_layout,
        "fast_math": bool(fast_math),
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes": resolved_l2,
        "warmup": int(warmup),
        "iters": int(iters),
        "cases": rows,
    }
    _write_json_out(json_out, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument(
        "--scale-layout",
        type=str,
        default="swizzled",
        choices=SUPPORTED_SCALE_LAYOUTS,
    )
    parser.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16"))
    parser.add_argument(
        "--activation", type=str, default="", choices=("", *SUPPORTED_ACTIVATIONS)
    )
    parser.add_argument(
        "--gate-layout", type=str, default="", choices=("", *SUPPORTED_GATE_LAYOUTS)
    )
    parser.add_argument("--fast-math", action="store_true", default=False)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--filter", type=str, default="")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}")
    if args.iters <= 0:
        raise ValueError(f"--iters must be > 0, got {args.iters}")
    if args.l2_flush_bytes < 0:
        raise ValueError(f"--l2-flush-bytes must be >= 0, got {args.l2_flush_bytes}")

    selected: list[BenchCase] = []
    for c in DEFAULT_CASES:
        if args.filter and args.filter not in c.name:
            continue
        act = args.activation or c.activation
        gate = args.gate_layout or c.gate_layout
        selected.append(
            BenchCase(
                name=c.name,
                num_tokens=c.num_tokens,
                intermediate_size=c.intermediate_size,
                activation=act,
                gate_layout=gate,
            )
        )
    cases = tuple(selected)
    if args.dry_run:
        run_dry_run(
            cases,
            scale_layout=args.scale_layout,
            dtype_name=args.dtype,
            fast_math=args.fast_math,
            cold_l2=args.cold_l2,
            l2_flush_bytes=args.l2_flush_bytes,
            warmup=args.warmup,
            iters=args.iters,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            scale_layout=args.scale_layout,
            dtype_name=args.dtype,
            fast_math=args.fast_math,
            cold_l2=args.cold_l2,
            l2_flush_bytes=args.l2_flush_bytes,
            warmup=args.warmup,
            iters=args.iters,
            verify=not args.no_verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
