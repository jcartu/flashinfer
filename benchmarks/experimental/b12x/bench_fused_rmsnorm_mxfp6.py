#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM120 cold-L2 CUDA-Graph benchmark for FusedRmsNormMxfp6Kernel.

Compares single-launch ``FusedRmsNormMxfp6Kernel`` (with and without PDL)
against BOTH:
  1. Unfused PyTorch eager baseline (residual add + FP64 RMSNorm + MXFP6
     block-32 quantization + swizzled UE8M0 scale layout), and
  2. Realistic in-repo ``b12x`` unfused baseline:
     ``b12x.norm.torch_rmsnorm`` (prepared via ``PreparationSession``) +
     ``bf16_to_fp6_small_m`` (for M <= 16) or ``fp6_row_gs`` +
     ``bf16_to_fp6_tma`` (for M > 16), using pure CuTe-DSL kernels without
     triggering bare-worktree ninja C++ JIT builds.

Usage:
  python benchmarks/experimental/b12x/bench_fused_rmsnorm_mxfp6.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_rmsnorm_mxfp6.py --cold-l2 --iters 50
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import pathlib
import statistics
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from b12x._lib.fp6 import FLOAT6_E2M3_MAX, FLOAT6_E3M2_MAX, mx_gs_numerator
from b12x._lib.intrinsics.math import align_up
from b12x.quantization.mxfp6._fused_rmsnorm_mxfp6 import (
    FusedRmsNormMxfp6Kernel,
    allocate_fused_rmsnorm_mxfp6_outputs,
    compile_fused_rmsnorm_mxfp6,
    is_supported,
    mxfp6_scale_storage_size,
)
from b12x.quantization.mxfp6._fused_rmsnorm_mxfp6_reference import (
    _fp6_pos_lut_cpu,
    _ue8m0_exact_torch,
    fused_rmsnorm_mxfp6_reference,
    swizzle_mxfp6_scales_flat,
)
from benchmarks.experimental.b12x.common import (
    capture_cuda_graph,
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    m: int
    k: int

    def fused_hbm_bytes(
        self,
        *,
        has_residual: bool,
        write_residual_out: bool,
        write_normed_out: bool,
        per_row_gs: bool,
    ) -> int:
        # Read: x (2*M*K) + optional residual (2*M*K) + weight (2*K)
        read_b = self.m * self.k * 2 + self.k * 2
        if has_residual:
            read_b += self.m * self.k * 2
        # Write: codes (M*K) + active scales (M*(K//32)) + optional residual_out +
        # optional normed_out + optional inv_gs (2*M) + alpha (4B)
        write_b = self.m * self.k + self.m * (self.k // 32) + 4
        if write_residual_out:
            write_b += self.m * self.k * 2
        if write_normed_out:
            write_b += self.m * self.k * 2
        if per_row_gs:
            write_b += self.m * 2
        return read_b + write_b


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Decode & MTP verify (small-M path, M <= 16)
    BenchCase("decode_m1_k4096", 1, 4096),
    BenchCase("decode_m1_k7168", 1, 7168),
    BenchCase("mtp_m4_k7168", 4, 7168),
    BenchCase("mtp_m16_k4096", 16, 4096),
    BenchCase("mtp_m16_k7168", 16, 7168),
    # Prefill / batched (large-M path, M > 16)
    BenchCase("batch_m64_k4096", 64, 4096),
    BenchCase("prefill_m128_k4096", 128, 4096),
    BenchCase("prefill_m128_k7168", 128, 7168),
    BenchCase("prefill_m512_k4096", 512, 4096),
    BenchCase("prefill_m512_k7168", 512, 7168),
    BenchCase("prefill_m1024_k7168", 1024, 7168),
)


def _active_sf_offsets(m: int, k: int) -> torch.Tensor:
    num_blocks = k // 32
    cpd4 = (num_blocks + 3) // 4
    rows = torch.arange(m, dtype=torch.int64)[:, None]
    blks = torch.arange(num_blocks, dtype=torch.int64)[None, :]
    r0 = rows >> 7
    r1 = (rows >> 5) & 3
    r2 = rows & 31
    c0 = blks >> 2
    c1 = blks & 3
    return (((r0 * cpd4 + c0) * 32 + r2) * 4 + r1) * 4 + c1


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    fmt: str,
    has_residual: bool,
    write_normed_out: bool,
    per_row_gs: bool,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes_hint: int,
    json_out: str | None,
) -> None:
    l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes_hint) if cold_l2 else 0
    header = (
        f"{'case':<22} {'M':>5} {'K':>5} {'thr':>4} {'chunks':>6} "
        f"{'reg_cache':>9} {'scale_KB':>9} {'hbm_KB':>9}"
    )
    print(header)
    print("-" * len(header))
    rows_out = []
    for c in cases:
        kernel = FusedRmsNormMxfp6Kernel(
            c.k,
            fmt=fmt,
            has_residual=has_residual,
            write_residual_out=has_residual,
            write_normed_out=write_normed_out,
            per_row_gs=per_row_gs,
            has_alpha=True,
            fast_math=fast_math,
            use_pdl=True,
        )
        scale_bytes = mxfp6_scale_storage_size(c.m, c.k)
        hbm_bytes = c.fused_hbm_bytes(
            has_residual=has_residual,
            write_residual_out=has_residual,
            write_normed_out=write_normed_out,
            per_row_gs=per_row_gs,
        )
        print(
            f"{c.name:<22} {c.m:>5} {c.k:>5} {kernel.threads_per_cta:>4} "
            f"{kernel.num_chunks:>6} {str(kernel.cache_in_regs):>9} "
            f"{scale_bytes / 1024.0:>9.2f} {hbm_bytes / 1024.0:>9.2f} [OK]"
        )
        rows_out.append(
            {
                **asdict(c),
                "threads_per_cta": kernel.threads_per_cta,
                "num_chunks": kernel.num_chunks,
                "cache_in_regs": kernel.cache_in_regs,
                "scale_bytes": scale_bytes,
                "hbm_bytes": hbm_bytes,
            }
        )

    # CPU reference smoke check.
    torch.manual_seed(0)
    x_cpu = torch.randn((4, 128), dtype=torch.bfloat16)
    res_cpu = torch.randn((4, 128), dtype=torch.bfloat16) if has_residual else None
    w_cpu = torch.ones((128,), dtype=torch.bfloat16)
    w_gs_cpu = torch.tensor([0.5], dtype=torch.float32)
    ref = fused_rmsnorm_mxfp6_reference(
        x_cpu,
        w_cpu,
        eps=1e-6,
        fmt=fmt,
        residual=res_cpu,
        per_row_gs=per_row_gs,
        w_gscale=w_gs_cpu,
    )
    assert ref.codes.shape == (128, 128)
    assert ref.scales.numel() == mxfp6_scale_storage_size(4, 128)

    if json_out:
        payload = {
            "mode": "dry_run",
            "fmt": fmt,
            "fast_math": fast_math,
            "has_residual": has_residual,
            "write_normed_out": write_normed_out,
            "per_row_gs": per_row_gs,
            "cold_l2": cold_l2,
            "l2_flush_bytes": l2_bytes,
            "cases": rows_out,
        }
        pathlib.Path(json_out).write_text(json.dumps(payload, indent=2) + "\n")


def _median_replay_us(graph, iters, flush):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        if flush is not None:
            flush()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples)


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    fmt: str,
    has_residual: bool,
    write_normed_out: bool,
    per_row_gs: bool,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes_hint: int,
    warmup: int,
    iters: int,
    verify: bool,
    json_out: str | None,
) -> None:
    if not is_supported():
        raise SystemExit("SM120/SM121 GPU with nvidia-cutlass-dsl >= 4.6.0 is required")

    from b12x.norm import torch_rmsnorm
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.quantization.mxfp6 import (
        allocate_bf16_to_fp6_tma_outputs,
        compile_bf16_to_fp6_tma,
    )
    from b12x.quantization.mxfp6.bf16_to_fp6_small_m import (
        SMALL_M_MAX,
        compile_bf16_to_fp6_small_m,
    )
    from b12x.quantization.mxfp6.fp6_row_gs import compile_fp6_row_gs

    device = torch.device("cuda", torch.cuda.current_device())
    l2_flush = make_l2_flush_fn(enabled=cold_l2, bytes_hint=l2_flush_bytes_hint)
    l2_flush_bytes = resolve_l2_flush_bytes(l2_flush_bytes_hint) if cold_l2 else 0

    header = (
        f"{'case':<22} {'fused_us':>9} {'pdl_us':>8} {'b12x_us':>9} "
        f"{'vs_b12x':>8} {'eager_us':>9} {'vs_eager':>9} {'pdl_GB/s':>10}"
    )
    print(
        f"FusedRmsNormMxfp6 SM120 Cold-L2 CUDA-Graph Benchmark "
        f"(fmt={fmt}, per_row_gs={per_row_gs}, residual={has_residual}, "
        f"normed_out={write_normed_out}, fast_math={fast_math}, "
        f"cold_l2={cold_l2}, l2_flush_bytes={l2_flush_bytes})"
    )
    print(header)
    print("-" * len(header))

    results = []
    for c in cases:
        torch.manual_seed(100 + c.m + c.k)
        eps = 1e-6
        m, k = c.m, c.k
        m_pad = align_up(m, 128)
        x = (torch.randn((m, k), device=device) * 0.5).to(torch.bfloat16)
        residual = (
            (torch.randn((m, k), device=device) * 0.3).to(torch.bfloat16)
            if has_residual
            else None
        )
        weight = (torch.randn((k,), device=device) * 0.6 + 0.5).to(torch.bfloat16)
        w_gscale = torch.tensor([0.5], dtype=torch.float32, device=device)
        unit_gs = torch.ones((1,), dtype=torch.float32, device=device)

        fused_out = allocate_fused_rmsnorm_mxfp6_outputs(
            m,
            k,
            device=device,
            write_normed_out=write_normed_out,
            write_residual_out=has_residual,
            per_row_gs=per_row_gs,
            has_alpha=True,
        )
        bundle_no_pdl = compile_fused_rmsnorm_mxfp6(
            k,
            max_m=m,
            fmt=fmt,
            has_residual=has_residual,
            write_residual_out=has_residual,
            write_normed_out=write_normed_out,
            per_row_gs=per_row_gs,
            has_global_scale=False,
            has_alpha=True,
            fast_math=fast_math,
            use_pdl=False,
            device=device,
        )
        bundle_pdl = compile_fused_rmsnorm_mxfp6(
            k,
            max_m=m,
            fmt=fmt,
            has_residual=has_residual,
            write_residual_out=has_residual,
            write_normed_out=write_normed_out,
            per_row_gs=per_row_gs,
            has_global_scale=False,
            has_alpha=True,
            fast_math=fast_math,
            use_pdl=True,
            device=device,
        )

        # Unfused in-repo b12x baseline buffers (non-mutating on residual).
        # Note: bf16_to_fp6_small_m(per_row=False) computes a dynamic per-tensor
        # activation global scale rather than unit_gs=1.0, so --no-per-row-gs
        # routes through the unit-GS TMA path for apples-to-apples parity on all M.
        use_small_m = m <= SMALL_M_MAX and per_row_gs
        b12x_m = m if use_small_m else m_pad
        b12x_res_out = (
            torch.empty((m, k), dtype=torch.bfloat16, device=device)
            if has_residual
            else None
        )
        if use_small_m:
            b12x_normed_pad = None
            b12x_normed = torch.empty((m, k), dtype=torch.bfloat16, device=device)
        else:
            # Write torch_rmsnorm directly into the leading [:m] slice of the
            # zero-initialized padded buffer so m != m_pad avoids a D2D copy.
            b12x_normed_pad = torch.zeros(
                (m_pad, k), dtype=torch.bfloat16, device=device
            )
            b12x_normed = b12x_normed_pad[:m]
        b12x_q = allocate_bf16_to_fp6_tma_outputs(
            b12x_m, k, device=device, emit="bytes"
        )
        b12x_alpha = torch.empty((1,), dtype=torch.float32, device=device)
        b12x_inv_gs = torch.empty((b12x_m,), dtype=torch.bfloat16, device=device)
        b12x_gs_pr = (
            torch.empty((m_pad,), dtype=torch.float32, device=device)
            if (not use_small_m and per_row_gs)
            else None
        )
        norm_plan = torch_rmsnorm.plan(
            torch_rmsnorm.RMSNormQuery(hidden_size=k), device=device
        )

        def prepare_norm(state):
            return PreparedCall(
                run=lambda: state.run(x, weight, out=b12x_normed, eps=eps),
                output=b12x_normed,
            )

        if use_small_m:
            small_quant = compile_bf16_to_fp6_small_m(m, k, fmt=fmt, per_row=True)

            def _run_b12x() -> None:
                src = x
                if has_residual:
                    torch.add(x, residual, out=b12x_res_out)
                    src = b12x_res_out
                torch_rmsnorm.run(src, weight, out=b12x_normed, eps=eps, plan=norm_plan)
                small_quant(
                    b12x_normed,
                    w_gscale,
                    b12x_q.packed_a_flat,
                    b12x_q.scale_flat,
                    b12x_alpha,
                    b12x_inv_gs,
                )
        else:
            tma_quant = compile_bf16_to_fp6_tma(
                m_pad, k, fmt=fmt, emit="bytes", per_row=per_row_gs
            )
            row_gs_launch = (
                compile_fp6_row_gs(m_pad, k, fmt=fmt) if per_row_gs else None
            )

            def _run_b12x() -> None:
                src = x
                if has_residual:
                    torch.add(x, residual, out=b12x_res_out)
                    src = b12x_res_out
                torch_rmsnorm.run(src, weight, out=b12x_normed, eps=eps, plan=norm_plan)
                assert b12x_normed_pad is not None
                if row_gs_launch is not None:
                    row_gs_launch(
                        b12x_normed_pad, w_gscale, b12x_gs_pr, b12x_inv_gs, b12x_alpha
                    )
                    tma_quant(
                        b12x_normed_pad,
                        b12x_gs_pr,
                        b12x_q.packed_a_flat,
                        b12x_q.scale_flat,
                    )
                else:
                    torch.reciprocal(w_gscale, out=b12x_alpha)
                    tma_quant(
                        b12x_normed_pad,
                        unit_gs,
                        b12x_q.packed_a_flat,
                        b12x_q.scale_flat,
                    )

        def _run_fused(bundle) -> None:
            bundle.launch(
                x,
                weight,
                codes=fused_out.codes,
                scales=fused_out.scales,
                eps=eps,
                residual=residual,
                residual_out=fused_out.residual_out,
                normed_out=fused_out.normed_out,
                w_gscale=w_gscale,
                alpha_out=fused_out.alpha_out,
                inv_gs_out=fused_out.inv_gs_out,
            )

        # Pre-allocate GPU lookup tables and output buffers so the eager PyTorch
        # baseline is 100% CUDA-graph capture safe with zero host-to-device copies.
        eager_lut = _fp6_pos_lut_cpu(fmt).to(device=device)
        eager_mids = 0.5 * (eager_lut[:-1] + eager_lut[1:])
        eager_odd_lower = (torch.arange(31, device=device) & 1) == 1
        eager_fmt_max = float(FLOAT6_E3M2_MAX if fmt == "e3m2" else FLOAT6_E2M3_MAX)
        eager_gs_num = float(mx_gs_numerator(fmt))
        eager_w64 = weight.to(torch.float64).unsqueeze(0)
        eager_res_out = (
            torch.empty((m, k), dtype=torch.bfloat16, device=device)
            if has_residual
            else None
        )
        eager_codes = torch.zeros((m_pad, k), dtype=torch.uint8, device=device)
        eager_scales = torch.zeros(
            (mxfp6_scale_storage_size(m, k),), dtype=torch.uint8, device=device
        )
        eager_alpha = torch.empty((1,), dtype=torch.float32, device=device)
        eager_inv_gs = (
            torch.empty((m,), dtype=torch.bfloat16, device=device)
            if per_row_gs
            else None
        )
        num_blocks = k // 32

        def _run_eager() -> None:
            if has_residual:
                torch.add(x, residual, out=eager_res_out)
                h64 = eager_res_out.to(torch.float64)
            else:
                h64 = x.to(torch.float64)
            inv_rms64 = torch.rsqrt(h64.square().mean(dim=-1, keepdim=True) + eps)
            normed = (h64 * inv_rms64 * eager_w64).to(torch.float32).to(torch.bfloat16)
            if per_row_gs:
                amax_r = normed.abs().amax(dim=1, keepdim=True).to(torch.float32)
                gs_r = (eager_gs_num / amax_r.clamp_min(1e-6).to(torch.float64)).to(
                    torch.float32
                )
                eager_inv_gs.copy_(
                    (1.0 / gs_r.to(torch.float64))
                    .to(torch.float32)
                    .to(torch.bfloat16)
                    .view(m)
                )
                q_in = (
                    (normed.to(torch.float32) * gs_r)
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
                gs_q = unit_gs.view(1, 1)
            else:
                q_in = normed.to(torch.float32)
                gs_q = unit_gs.view(1, 1)
            torch.reciprocal(w_gscale, out=eager_alpha)
            blocks = q_in.view(m, num_blocks, 32)
            bmax = blocks.abs().amax(dim=-1)
            ue, inv_scale = _ue8m0_exact_torch(bmax, gs_q, eager_fmt_max)
            scaled = blocks * inv_scale.unsqueeze(-1)
            bits_u32 = scaled.contiguous().view(torch.int32)
            sign_bit = ((bits_u32 >> 31) & 1).to(torch.uint8) << 5
            mag = scaled.abs().clamp(max=eager_fmt_max)
            gt_count = (mag.unsqueeze(-1) > eager_mids).sum(dim=-1)
            bump = ((mag.unsqueeze(-1) == eager_mids) & eager_odd_lower).any(dim=-1)
            codes_raw = (
                sign_bit | (gt_count + bump.to(gt_count.dtype)).to(torch.uint8)
            ).view(m, k)
            zero_mask = (
                (inv_scale == 0.0).unsqueeze(-1).expand(m, num_blocks, 32).reshape(m, k)
            )
            eager_codes[:m].copy_(
                torch.where(zero_mask, torch.zeros_like(codes_raw), codes_raw)
            )
            eager_scales.copy_(swizzle_mxfp6_scales_flat(ue))

        ref = None
        off = None
        if verify:
            ref = fused_rmsnorm_mxfp6_reference(
                x,
                weight,
                eps=eps,
                fmt=fmt,
                residual=residual,
                per_row_gs=per_row_gs,
                w_gscale=w_gscale,
                pad_rows=True,
            )
            off = _active_sf_offsets(m, k).to(device).reshape(-1)
            for bundle in (bundle_no_pdl, bundle_pdl):
                fused_out.codes.zero_()
                fused_out.scales.zero_()
                fused_out.alpha_out.zero_()
                if per_row_gs and fused_out.inv_gs_out is not None:
                    fused_out.inv_gs_out.zero_()
                _run_fused(bundle)
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    fused_out.codes[:m], ref.codes[:m], rtol=0.0, atol=0.0
                )
                torch.testing.assert_close(
                    fused_out.scales.view(-1)[off],
                    ref.scales.view(-1)[off],
                    rtol=0.0,
                    atol=0.0,
                )
                torch.testing.assert_close(
                    fused_out.alpha_out, ref.alpha_out, rtol=0.0, atol=0.0
                )
                if per_row_gs:
                    torch.testing.assert_close(
                        fused_out.inv_gs_out, ref.inv_gs_out, rtol=0.0, atol=0.0
                    )
            _run_eager()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(
                eager_codes[:m], ref.codes[:m], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                eager_scales.view(-1)[off],
                ref.scales.view(-1)[off],
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(eager_alpha, ref.alpha_out, rtol=0.0, atol=0.0)
            if per_row_gs:
                torch.testing.assert_close(
                    eager_inv_gs, ref.inv_gs_out, rtol=0.0, atol=0.0
                )

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                (norm_plan.request(name="norm", prepare_call=prepare_norm),)
            )
            session.freeze()
            if verify:
                assert ref is not None and off is not None
                _run_b12x()
                torch.cuda.synchronize(device)
                # torch_rmsnorm accumulates in FP32 (vs FP64 in fused/ref), so verify
                # close normed/inv_gs parity, exact alpha, valid 6-bit codes, and high exact match.
                torch.testing.assert_close(
                    b12x_normed.float(), ref.normed_out.float(), rtol=2e-2, atol=2e-2
                )
                torch.testing.assert_close(
                    b12x_alpha, ref.alpha_out, rtol=1e-5, atol=1e-5
                )
                if per_row_gs:
                    torch.testing.assert_close(
                        b12x_inv_gs[:m].float(),
                        ref.inv_gs_out.float(),
                        rtol=2e-2,
                        atol=2e-2,
                    )
                b12x_codes = b12x_q.packed_a_flat.view(-1, k)[:m]
                assert int((b12x_codes & 0xC0).max().item()) == 0
                code_match = (b12x_codes == ref.codes[:m]).float().mean().item()
                scale_match = (
                    (b12x_q.scale_flat.view(-1)[off] == ref.scales.view(-1)[off])
                    .float()
                    .mean()
                    .item()
                )
                assert code_match >= 0.98 and scale_match >= 0.98, (
                    f"b12x baseline parity drift on {c.name}: "
                    f"code_match={code_match:.4f} scale_match={scale_match:.4f}"
                )
            timings = []
            for fn in (
                lambda: _run_fused(bundle_no_pdl),
                lambda: _run_fused(bundle_pdl),
                _run_b12x,
                _run_eager,
            ):
                graph = capture_cuda_graph(fn, warmup=warmup)
                try:
                    timings.append(_median_replay_us(graph, iters, l2_flush))
                finally:
                    graph.reset()
            fused_us, pdl_us, b12x_us, eager_us = timings
        hbm_bytes = c.fused_hbm_bytes(
            has_residual=has_residual,
            write_residual_out=has_residual,
            write_normed_out=write_normed_out,
            per_row_gs=per_row_gs,
        )
        gb_s = (hbm_bytes / (pdl_us * 1e-6)) / 1e9
        print(
            f"{c.name:<22} {fused_us:>9.2f} {pdl_us:>8.2f} {b12x_us:>9.2f} "
            f"{b12x_us / pdl_us:>7.2f}x {eager_us:>9.2f} {eager_us / pdl_us:>8.2f}x "
            f"{gb_s:>10.1f}"
        )
        results.append(
            {
                "case": c.name,
                "m": m,
                "k": k,
                "fused_us": fused_us,
                "pdl_us": pdl_us,
                "b12x_unfused_us": b12x_us,
                "eager_us": eager_us,
                "speedup_vs_b12x": b12x_us / pdl_us,
                "speedup_vs_eager": eager_us / pdl_us,
                "effective_gb_s": gb_s,
                "pdl_gb_s": gb_s,
                "fused_gb_s": (hbm_bytes / (fused_us * 1e-6)) / 1e9,
            }
        )

    if json_out:
        payload = {
            "mode": "gpu",
            "device": torch.cuda.get_device_name(device),
            "fmt": fmt,
            "fast_math": fast_math,
            "has_residual": has_residual,
            "write_normed_out": write_normed_out,
            "per_row_gs": per_row_gs,
            "cold_l2": cold_l2,
            "l2_flush_bytes": l2_flush_bytes,
            "warmup": warmup,
            "iters": iters,
            "results": results,
        }
        pathlib.Path(json_out).write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate geometry and reference on CPU"
    )
    parser.add_argument("--fmt", choices=("e3m2", "e2m3"), default="e3m2")
    parser.add_argument(
        "--residual", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--normed-out", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--per-row-gs", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        default=False,
        help="Opt into approximate FP32 rsqrt instead of default Pure-FP64 RMSNorm",
    )
    parser.add_argument(
        "--cold-l2", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--l2-flush-bytes", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if args.dry_run:
        run_dry_run(
            cases,
            fmt=args.fmt,
            has_residual=args.residual,
            write_normed_out=args.normed_out,
            per_row_gs=args.per_row_gs,
            fast_math=args.fast_math,
            cold_l2=args.cold_l2,
            l2_flush_bytes_hint=args.l2_flush_bytes,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            fmt=args.fmt,
            has_residual=args.residual,
            write_normed_out=args.normed_out,
            per_row_gs=args.per_row_gs,
            fast_math=args.fast_math,
            cold_l2=args.cold_l2,
            l2_flush_bytes_hint=args.l2_flush_bytes,
            warmup=args.warmup,
            iters=args.iters,
            verify=not args.no_verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
