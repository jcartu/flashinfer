# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA-graph benchmark for Bidirectional Diffusion SageAttention2++ (INT8-QK + FP8-PV).

Compares:
  1. End-to-end SageAttention2++ (Stage 1 K/V smooth+quant + Stage 2 INT8-QK/FP8-PV),
     both standard (``use_pdl=False``) and PDL-chained (``use_pdl=True``).
  2. Stage-2-only SageAttention2++ (against pre-quantized workspace).
  3. Shipping ``b12x.attention.varlen`` batched BF16/FP16 attention (on unmasked shapes).
  4. Copy-free native PyTorch ``F.scaled_dot_product_attention`` (FA2/cuDNN/CUTLASS).

All timed closures are copy-free in native input dtype (zero layout transposes,
allocations, or host syncs inside the timed CUDA-graph window).
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from b12x.attention._fused_sage2_diffusion_attn import (
    allocate_sage2_workspace,
    compile_fused_sage2_diffusion_attn,
    fused_sage2_diffusion_attn,
    fused_sage2_diffusion_attn_stage1,
    fused_sage2_diffusion_attn_stage2,
    is_supported,
)
from b12x.attention._fused_sage2_diffusion_attn_reference import (
    sage2_diffusion_attn_quantized_reference,
    sdpa_fp32_reference,
)
from benchmarks.experimental.b12x.common import (
    bench_cuda_graph,
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    batch_size: int
    seq_q: int
    seq_kv: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    has_key_valid: bool = False
    valid_prefix: int = 0
    valid_suffix_start: int = 0

    def torch_dtype(self) -> torch.dtype:
        if self.dtype == "bf16":
            return torch.bfloat16
        if self.dtype == "fp16":
            return torch.float16
        raise ValueError(f"unsupported dtype {self.dtype!r}")

    def attn_flops(self) -> float:
        """Exact non-causal bidirectional attention FLOPs: 4 * B * H_q * S_q * S_kv * D."""
        return float(
            4
            * self.batch_size
            * self.num_q_heads
            * self.seq_q
            * self.seq_kv
            * self.head_dim
        )


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # FLUX.1-schnell (12B): 24 heads, D=128, pure unmasked bidirectional.
    BenchCase("flux_1024_d128", 1, 4352, 4352, 24, 24, 128, "bf16"),
    BenchCase("flux_1536_d128", 1, 6400, 6400, 24, 24, 128, "bf16"),
    # Z-Image-Turbo (6.15B): 30 heads, D=128, refiner (unmasked) + main (1D key_valid).
    BenchCase("zimage_refiner_1024_d128", 1, 4096, 4096, 30, 30, 128, "bf16"),
    BenchCase(
        "zimage_main_1024_d128_mask",
        1,
        4608,
        4608,
        30,
        30,
        128,
        "bf16",
        has_key_valid=True,
        valid_prefix=4224,
        valid_suffix_start=4608,
    ),
    # Qwen-Image-2.1-Turbo (7B): 32 heads, D=128, cross-length S_q != S_kv + prefix mask.
    BenchCase(
        "qwen_image_1024_d128_cross_mask",
        1,
        4096,
        4608,
        32,
        32,
        128,
        "bf16",
        has_key_valid=True,
        valid_prefix=192,
        valid_suffix_start=512,
    ),
    BenchCase(
        "qwen_image_1536_d128_cross_mask",
        1,
        6144,
        6656,
        32,
        32,
        128,
        "bf16",
        has_key_valid=True,
        valid_prefix=192,
        valid_suffix_start=512,
    ),
    # Cosmos3 Gen stream: GQA 4:1 (32/8), D=128, cross-length + prefix mask.
    BenchCase(
        "cosmos3_gqa_1024_d128_mask",
        1,
        4096,
        4608,
        32,
        8,
        128,
        "bf16",
        has_key_valid=True,
        valid_prefix=256,
        valid_suffix_start=512,
    ),
    # Additional DiT shapes: D=64, FP16 tail, batched B=2.
    BenchCase("dit_1024_d64_bf16", 1, 4096, 4096, 24, 24, 64, "bf16"),
    BenchCase("dit_tail_1088_d128_fp16", 1, 1088, 1088, 24, 24, 128, "fp16"),
    BenchCase("dit_batch2_2048_d128_bf16", 2, 2048, 2048, 24, 24, 128, "bf16"),
)


def _make_inputs(
    case: BenchCase, *, device: torch.device, seed: int = 2026
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    dtype = case.torch_dtype()

    # Include per-channel DC offsets on K and V to reflect real DiT distributions
    # where K-mean and V-mean smoothing is critical for low-bit quantization fidelity.
    q = (
        torch.randn(
            (case.batch_size, case.seq_q, case.num_q_heads, case.head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.5
    ).to(dtype=dtype, device=device)
    k_bias = (
        torch.randn(
            (1, 1, case.num_kv_heads, case.head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        * 1.5
    )
    v_bias = (
        torch.randn(
            (1, 1, case.num_kv_heads, case.head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        * 1.0
    )
    k = (
        torch.randn(
            (case.batch_size, case.seq_kv, case.num_kv_heads, case.head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.5
        + k_bias
    ).to(dtype=dtype, device=device)
    v = (
        torch.randn(
            (case.batch_size, case.seq_kv, case.num_kv_heads, case.head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.5
        + v_bias
    ).to(dtype=dtype, device=device)

    key_valid: torch.Tensor | None = None
    sdpa_mask: torch.Tensor | None = None
    if case.has_key_valid:
        mask = torch.zeros((case.batch_size, case.seq_kv), dtype=torch.bool)
        mask[:, : case.valid_prefix] = True
        if case.valid_suffix_start < case.seq_kv:
            mask[:, case.valid_suffix_start :] = True
        key_valid = mask.to(device=device)
        add_m = torch.zeros(
            (case.batch_size, 1, 1, case.seq_kv), dtype=dtype, device=device
        )
        add_m.masked_fill_(~key_valid[:, None, None, :], float("-inf"))
        sdpa_mask = add_m

    return {
        "q": q.contiguous(),
        "k": k.contiguous(),
        "v": v.contiguous(),
        "key_valid": key_valid,
        "sdpa_mask": sdpa_mask,
        # Pre-permuted contiguous [B, H, S, D] copies for copy-free SDPA timing.
        "q_bhsd": q.permute(0, 2, 1, 3).contiguous(),
        "k_bhsd": k.permute(0, 2, 1, 3).contiguous(),
        "v_bhsd": v.permute(0, 2, 1, 3).contiguous(),
    }


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    return sdpa_fp32_reference(q, k, v, key_valid=key_valid)


def _unfused_sdpa(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    sdpa_mask: torch.Tensor | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q_bhsd,
        k_bhsd,
        v_bhsd,
        attn_mask=sdpa_mask,
        is_causal=False,
        enable_gqa=enable_gqa,
    )


def _cosine_and_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.to(torch.float32).reshape(-1)
    r = ref.to(torch.float32).reshape(-1)
    cos = float(F.cosine_similarity(a.unsqueeze(0), r.unsqueeze(0)).item())
    rel = float(((a - r).norm() / r.norm().clamp(min=1e-6)).item())
    return cos, rel


def _time_b12x_varlen(
    case: BenchCase,
    inputs: dict[str, Any],
    device: torch.device,
    time_fn,
) -> tuple[float | None, str]:
    """Time shipping b12x.attention.varlen batched baseline on unmasked shapes."""
    if case.has_key_valid:
        return None, "key_valid mask unsupported by b12x.attention.varlen"
    try:
        from b12x.attention import varlen as b12x_varlen
        from b12x.preparation import PreparationSession, PreparedCall, require_prepared
    except Exception as exc:
        return None, f"b12x.attention.varlen unavailable: {exc}"
    try:
        q = inputs["q"]
        k = inputs["k"]
        v = inputs["v"]
        out_v = torch.empty_like(q)
        declaration = b12x_varlen.plan_batched(q, k, v, causal=False)

        def prepare_call(state):
            (spec,) = state.scratch_plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            binding = state.bind(scratch=scratch, out=out_v, q=q, k=k, v=v)
            return PreparedCall(
                run=lambda: state.run(binding),
                owners=(q, k, v, out_v, scratch),
            )

        with PreparationSession(
            device=device, autotune=False, reclaim_programs=False
        ) as session:
            session.prepare(
                (
                    declaration.request(
                        name=f"varlen_{case.name}", prepare_call=prepare_call
                    ),
                )
            )
            session.freeze()
            state = require_prepared(declaration, "attention.varlen", device)
            (spec,) = state.scratch_plan.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            binding = b12x_varlen.bind_batched(
                declaration,
                scratch=scratch,
                out=out_v,
                q=q,
                k=k,
                v=v,
            )
            b12x_varlen.run_batched(binding)
            torch.cuda.synchronize(device)
            elapsed_us = float(time_fn(lambda: b12x_varlen.run_batched(binding)))
        return elapsed_us, "supported"
    except Exception as exc:
        return None, f"b12x.attention.varlen unsupported: {exc}"


def _select_cases(names: list[str] | None) -> list[BenchCase]:
    if not names:
        return list(DEFAULT_CASES)
    by_name = {c.name: c for c in DEFAULT_CASES}
    selected: list[BenchCase] = []
    for n in names:
        if n not in by_name:
            raise ValueError(f"Unknown case {n!r}; available: {sorted(by_name)}")
        selected.append(by_name[n])
    return selected


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    cases = _select_cases(args.cases)
    payload: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "cold_l2": bool(args.cold_l2),
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "cases": [],
    }

    if args.dry_run:
        header = (
            f"{'case':<32} {'B':>2} {'S_q':>5} {'S_kv':>5} "
            f"{'Hq/Hkv':>6} {'D':>3} {'dtype':>4} {'mask':>5} {'GFLOPs':>8}"
        )
        print(header)
        print("-" * len(header))
        for c in cases:
            gflops = c.attn_flops() / 1e9
            print(
                f"{c.name:<32} {c.batch_size:>2} {c.seq_q:>5} {c.seq_kv:>5} "
                f"{c.num_q_heads:>2}/{c.num_kv_heads:<3} {c.head_dim:>3} "
                f"{c.dtype:>4} {str(c.has_key_valid):>5} {gflops:>8.2f}"
            )
            payload["cases"].append(
                {**asdict(c), "gflops": round(gflops, 3), "status": "dry_run"}
            )
        return payload

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for non-dry-run benchmark execution")
    device = torch.device("cuda", torch.cuda.current_device())
    if not is_supported(device):
        raise RuntimeError(f"Unsupported CUDA device {device!r} (requires SM120/SM121)")

    l2_flush_bytes = resolve_l2_flush_bytes(args.l2_flush_bytes) if args.cold_l2 else 0
    l2_flush = make_l2_flush_fn(args.cold_l2, l2_flush_bytes)
    payload["device_name"] = torch.cuda.get_device_name(device)
    payload["resolved_l2_flush_bytes"] = int(l2_flush_bytes)

    header = (
        f"{'case':<32} {'Sage2(us)':>9} {'PDL(us)':>8} {'Stg2(us)':>8} "
        f"{'b12x(us)':>9} {'SDPA(us)':>9} {'vs b12x':>8} {'vs SDPA':>8} {'TFLOPS':>7}"
    )
    print(header)
    print("-" * len(header))

    for idx, c in enumerate(cases):
        inputs = _make_inputs(c, device=device, seed=2026 + idx)
        ws = allocate_sage2_workspace(
            c.batch_size, c.seq_kv, c.num_kv_heads, c.head_dim, device=device
        )
        out_e2e = torch.empty_like(inputs["q"])
        out_pdl = torch.empty_like(inputs["q"])
        out_s2 = torch.empty_like(inputs["q"])
        enable_gqa = c.num_q_heads != c.num_kv_heads

        compile_fused_sage2_diffusion_attn(
            head_dim=c.head_dim,
            in_dtype=c.torch_dtype(),
            has_key_valid=c.has_key_valid,
            use_pdl=False,
            device=device,
        )
        compile_fused_sage2_diffusion_attn(
            head_dim=c.head_dim,
            in_dtype=c.torch_dtype(),
            has_key_valid=c.has_key_valid,
            use_pdl=True,
            device=device,
        )

        fused_sage2_diffusion_attn(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            key_valid=inputs["key_valid"],
            out=out_e2e,
            workspace=ws,
            use_pdl=False,
        )
        fused_sage2_diffusion_attn(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            key_valid=inputs["key_valid"],
            out=out_pdl,
            workspace=ws,
            use_pdl=True,
        )
        _unfused_sdpa(
            inputs["q_bhsd"],
            inputs["k_bhsd"],
            inputs["v_bhsd"],
            sdpa_mask=inputs["sdpa_mask"],
            enable_gqa=enable_gqa,
        )
        torch.cuda.synchronize(device)

        cos_sdpa: float | None = None
        rel_sdpa: float | None = None
        rel_qref: float | None = None
        if args.verify:
            ref_sdpa = _reference(
                inputs["q"], inputs["k"], inputs["v"], key_valid=inputs["key_valid"]
            )
            ref_quant = sage2_diffusion_attn_quantized_reference(
                inputs["q"], inputs["k"], inputs["v"], key_valid=inputs["key_valid"]
            )
            assert torch.isfinite(out_e2e).all().item(), f"{c.name}: non-finite output"
            cos_sdpa, rel_sdpa = _cosine_and_rel_l2(out_e2e, ref_sdpa)
            _, rel_qref = _cosine_and_rel_l2(out_e2e, ref_quant)
            cos_pdl, rel_pdl = _cosine_and_rel_l2(out_pdl, ref_sdpa)
            assert cos_sdpa >= 0.999 and rel_sdpa < 0.025, (
                f"{c.name}: Sage2 vs FP32 SDPA cos={cos_sdpa:.6f}, rel={rel_sdpa:.6f}"
            )
            assert rel_qref < 0.005, (
                f"{c.name}: Sage2 vs quantized reference rel={rel_qref:.6f}"
            )
            assert cos_pdl >= 0.999 and rel_pdl < 0.025, (
                f"{c.name}: Sage2 PDL vs FP32 SDPA cos={cos_pdl:.6f}, rel={rel_pdl:.6f}"
            )

        ws_s2 = allocate_sage2_workspace(
            c.batch_size, c.seq_kv, c.num_kv_heads, c.head_dim, device=device
        )
        fused_sage2_diffusion_attn_stage1(
            inputs["k"],
            inputs["v"],
            key_valid=inputs["key_valid"],
            workspace=ws_s2,
            use_pdl=False,
        )
        torch.cuda.synchronize(device)

        def _time(fn) -> float:
            g = capture_cuda_graph(fn, warmup=max(1, args.warmup))
            try:
                samples = bench_cuda_graph(
                    g,
                    replays=args.iters,
                    l2_flush=l2_flush,
                )
                return float(statistics.median(samples["replay_us"]))
            finally:
                g.reset()

        e2e_us = _time(
            lambda: fused_sage2_diffusion_attn(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                key_valid=inputs["key_valid"],
                out=out_e2e,
                workspace=ws,
                use_pdl=False,
            )
        )
        pdl_us = _time(
            lambda: fused_sage2_diffusion_attn(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                key_valid=inputs["key_valid"],
                out=out_pdl,
                workspace=ws,
                use_pdl=True,
            )
        )
        stg2_us = _time(
            lambda: fused_sage2_diffusion_attn_stage2(
                inputs["q"],
                ws_s2,
                seq_kv=c.seq_kv,
                has_key_valid=c.has_key_valid,
                out=out_s2,
                use_pdl=False,
            )
        )
        sdpa_us = _time(
            lambda: _unfused_sdpa(
                inputs["q_bhsd"],
                inputs["k_bhsd"],
                inputs["v_bhsd"],
                sdpa_mask=inputs["sdpa_mask"],
                enable_gqa=enable_gqa,
            )
        )
        b12x_us, b12x_status = _time_b12x_varlen(c, inputs, device, _time)

        best_e2e = min(e2e_us, pdl_us)
        tflops = c.attn_flops() / (best_e2e * 1e6)
        vs_sdpa = sdpa_us / best_e2e
        vs_b12x = (b12x_us / best_e2e) if b12x_us is not None else None

        b12x_str = f"{b12x_us:9.2f}" if b12x_us is not None else f"{'n/a':>9}"
        vs_b12x_str = f"{vs_b12x:7.2f}x" if vs_b12x is not None else f"{'n/a':>8}"
        print(
            f"{c.name:<32} {e2e_us:9.2f} {pdl_us:8.2f} {stg2_us:8.2f} "
            f"{b12x_str} {sdpa_us:9.2f} {vs_b12x_str} {vs_sdpa:7.2f}x {tflops:7.1f}"
        )

        payload["cases"].append(
            {
                **asdict(c),
                "gflops": round(c.attn_flops() / 1e9, 3),
                "sage2_e2e_us": round(e2e_us, 3),
                "sage2_e2e_pdl_us": round(pdl_us, 3),
                "sage2_stage2_us": round(stg2_us, 3),
                "b12x_varlen_us": round(b12x_us, 3) if b12x_us is not None else None,
                "b12x_varlen_status": b12x_status,
                "sdpa_us": round(sdpa_us, 3),
                "speedup_vs_b12x": round(vs_b12x, 3) if vs_b12x is not None else None,
                "speedup_vs_sdpa": round(vs_sdpa, 3),
                "effective_tflops": round(tflops, 2),
                "cosine_vs_fp32_sdpa": round(cos_sdpa, 6)
                if cos_sdpa is not None
                else None,
                "rel_l2_vs_fp32_sdpa": round(rel_sdpa, 6)
                if rel_sdpa is not None
                else None,
                "rel_l2_vs_quant_ref": round(rel_qref, 6)
                if rel_qref is not None
                else None,
            }
        )

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SM120 SageAttention2++ Diffusion Attention Benchmark"
    )
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_benchmark(args)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
