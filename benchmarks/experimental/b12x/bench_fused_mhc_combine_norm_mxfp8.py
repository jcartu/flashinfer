# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CUDA-graph benchmark: FusedMhcCombineNormMxfp8Kernel vs in-repo b12x 3-kernel pipeline.

Baseline (3 real in-repo b12x CuTe-DSL kernels):
  1. ``b12x.norm.mhc._kernels._run_mhc_collapse_launch`` (4-stream BF16 contraction)
  2. ``b12x.norm.torch_rmsnorm.run`` (BF16 FP32-reduction RMSNorm)
  3. ``b12x._lib.quant.mxfp8_rows.quantize_mxfp8_rows_cute`` (block-32 MXFP8 E4M3/UE8M0)

By default ``--round-combined`` is enabled so the fused kernel matches the baseline's
rounded-BF16 contraction contract. Pass ``--no-round-combined`` or ``--norm-precision fp64``
to benchmark the higher-precision fused variants (disclosed as non-equivalent contracts).
"""

from __future__ import annotations

import argparse
import statistics
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from b12x._lib.compile_plan import compile_only_launches, load_programs
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.norm import torch_rmsnorm
from b12x.norm.mhc._fused_mhc_combine_norm_mxfp8 import (
    compile_fused_mhc_combine_norm_mxfp8,
    is_supported,
    launch_fused_mhc_combine_norm_mxfp8,
    mxfp8_scale_nbytes,
)
from b12x.norm.mhc._kernels import _run_mhc_collapse_launch
from b12x.preparation import PreparationSession, PreparedCall


@dataclass(frozen=True)
class BenchShape:
    name: str
    hidden_size: int
    has_pre_mix: bool = True
    min_amax: float = 0.0


DEFAULT_SHAPES: tuple[BenchShape, ...] = (
    BenchShape("dsv4_7k", 7168, True, 1e-4),
    BenchShape("qwen4_5k", 5120, True, 0.0),
    BenchShape("llama_4k", 4096, True, 0.0),
    BenchShape("ernie_3k", 3072, True, 0.0),
    BenchShape("small_2k", 2048, True, 0.0),
)
DEFAULT_TOKENS: tuple[int, ...] = (1, 4, 16, 128, 512)


@contextmanager
def _prepared_torch_rmsnorm(
    source: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float
):
    query = torch_rmsnorm.query_from_call(source, weight, out=out, eps=eps)
    plan = torch_rmsnorm.plan(query, device=source.device)
    with PreparationSession(
        device=source.device, autotune=False, reclaim_programs=False
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="torch_rmsnorm",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(source, weight, out=out, eps=eps),
                        output=out,
                    ),
                ),
            )
        )
        session.freeze()
        yield plan


def _logical_bytes(
    hidden_size: int,
    num_tokens: int,
    scale_layout: str,
    *,
    has_pre_mix: bool = True,
) -> int:
    read_state = num_tokens * 4 * hidden_size * 2
    read_pre_mix = num_tokens * 4 * 4 if has_pre_mix else 0
    read_weight = hidden_size * 2
    write_fp8 = num_tokens * hidden_size
    write_sf = mxfp8_scale_nbytes(num_tokens, hidden_size, scale_layout)
    return read_state + read_pre_mix + read_weight + write_fp8 + write_sf


def _split_mxfp8_scales(
    scale_buf: torch.Tensor, m: int, hidden_size: int, scale_layout: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(live_scales [M, D//32], pad_scales [flat])`` decoded from layout."""
    groups_k = hidden_size // 32
    if scale_layout == "linear":
        return scale_buf.view(m, groups_k), scale_buf.new_empty((0,))
    k_tiles = hidden_size // 128
    m_tiles = (m + 127) // 128
    # Swizzled offset: (tile_m * k_tiles + k_tile) * 512 + row32 * 16 + row4 * 4 + sub
    logical = (
        scale_buf.view(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(m_tiles * 128, k_tiles * 4)
    )
    live_sf = logical[:m, :groups_k].contiguous()
    pad_sf = logical[m:, :].reshape(-1).contiguous()
    return live_sf, pad_sf


def _dequantize_mxfp8(fp8: torch.Tensor, live_sf: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 E4M3 values using their block-32 UE8M0 scales."""
    scale_f32 = torch.where(
        live_sf == 0,
        torch.zeros_like(live_sf, dtype=torch.float32),
        torch.ldexp(
            torch.ones_like(live_sf, dtype=torch.float32),
            live_sf.to(torch.int32) - 127,
        ),
    ).repeat_interleave(32, dim=-1)
    return fp8.to(torch.float32) * scale_f32


def _time_graph(
    graph: torch.cuda.CUDAGraph,
    flush_buf: torch.Tensor,
    *,
    warmup: int,
    iters: int,
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        if flush_buf.numel() > 0:
            flush_buf.add_(1)
        graph.replay()
    torch.cuda.synchronize()
    times_us: list[float] = []
    for _ in range(iters):
        if flush_buf.numel() > 0:
            flush_buf.add_(1)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times_us.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times_us)


def _run_case(
    shape: BenchShape,
    num_tokens: int,
    *,
    norm_precision: str,
    round_combined: bool,
    scale_layout: str,
    warmup: int,
    iters: int,
    flush_buf: torch.Tensor,
    device: torch.device,
) -> dict[str, float | int | str | bool]:
    hd = shape.hidden_size
    eps = 1e-6
    torch.manual_seed(42 + hd + num_tokens)

    state = torch.randn((num_tokens, 4, hd), device=device, dtype=torch.bfloat16)
    pre_mix = (
        torch.randn((num_tokens, 4), device=device, dtype=torch.float32)
        if shape.has_pre_mix
        else None
    )
    weight = torch.randn((hd,), device=device, dtype=torch.bfloat16) * 0.25 + 1.0

    # Fused outputs
    fp8_fused = torch.empty((num_tokens, hd), device=device, dtype=torch.float8_e4m3fn)
    sf_nbytes = mxfp8_scale_nbytes(num_tokens, hd, scale_layout)
    sf_shape = (num_tokens, hd // 32) if scale_layout == "linear" else (sf_nbytes,)
    sf_fused = torch.empty(sf_shape, device=device, dtype=torch.uint8)

    # Baseline intermediates & outputs
    comb_tmp = torch.empty((num_tokens, hd), device=device, dtype=torch.bfloat16)
    norm_tmp = torch.empty((num_tokens, hd), device=device, dtype=torch.bfloat16)
    fp8_base = torch.empty((num_tokens, hd), device=device, dtype=torch.float8_e4m3fn)
    swiz_nbytes = mxfp8_scale_nbytes(num_tokens, hd, "swizzled_128x4")
    sf_mma_base = torch.full((swiz_nbytes,), 0x7F, device=device, dtype=torch.uint8)
    # Only request linear scale writes from quantize_mxfp8_rows_cute when benchmarking
    # scale_layout=="linear"; in swizzled mode pass scale_rows=None to avoid extra writes.
    sf_rows_base = (
        torch.empty((num_tokens, hd // 32), device=device, dtype=torch.uint8)
        if scale_layout == "linear"
        else None
    )

    bundle = compile_fused_mhc_combine_norm_mxfp8(
        max_tokens=num_tokens,
        hidden_size=hd,
        has_pre_mix=shape.has_pre_mix,
        pre_mix_dtype="float32",
        weight_dtype="bfloat16",
        norm_precision=norm_precision,
        scale_layout=scale_layout,
        round_combined=round_combined,
        eps_outside_sqrt=False,
        emit_norm_bf16=False,
        emit_combined_bf16=False,
        min_amax=shape.min_amax,
        use_pdl=True,
        device_ordinal=device.index,
    )

    # Materialize the _MhcCollapse launcher and warm/compile quantize_mxfp8_rows_cute
    # strictly before entering PreparationSession / session.freeze().
    with compile_only_launches():
        prepared_collapse = _run_mhc_collapse_launch(state, pre_mix, comb_tmp)
    load_programs(prepared_collapse)
    norm_tmp.zero_()
    quantize_mxfp8_rows_cute(
        norm_tmp,
        fp8_base,
        sf_rows_base,
        sf_mma_base,
        expected_m=num_tokens,
        min_amax=shape.min_amax,
    )
    torch.cuda.synchronize(device)

    with _prepared_torch_rmsnorm(comb_tmp, weight, norm_tmp, eps) as norm_plan:
        # Warmup eager before capture
        launch_fused_mhc_combine_norm_mxfp8(
            state,
            weight,
            fp8_fused,
            sf_fused,
            pre_mix=pre_mix,
            eps=eps,
            norm_precision=norm_precision,
            scale_layout=scale_layout,
            round_combined=round_combined,
            min_amax=shape.min_amax,
            use_pdl=True,
            compiled=bundle,
        )
        _run_mhc_collapse_launch(state, pre_mix, comb_tmp, _prepared=prepared_collapse)
        torch_rmsnorm.run(comb_tmp, weight, out=norm_tmp, eps=eps, plan=norm_plan)
        quantize_mxfp8_rows_cute(
            norm_tmp,
            fp8_base,
            sf_rows_base,
            sf_mma_base,
            expected_m=num_tokens,
            min_amax=shape.min_amax,
        )
        torch.cuda.synchronize(device)

        # Capture fused CUDA graph
        g_fused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fused):
            launch_fused_mhc_combine_norm_mxfp8(
                state,
                weight,
                fp8_fused,
                sf_fused,
                pre_mix=pre_mix,
                eps=eps,
                norm_precision=norm_precision,
                scale_layout=scale_layout,
                round_combined=round_combined,
                min_amax=shape.min_amax,
                use_pdl=True,
                compiled=bundle,
            )

        # Capture 3-kernel b12x baseline CUDA graph
        g_base = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_base):
            _run_mhc_collapse_launch(
                state, pre_mix, comb_tmp, _prepared=prepared_collapse
            )
            torch_rmsnorm.run(comb_tmp, weight, out=norm_tmp, eps=eps, plan=norm_plan)
            quantize_mxfp8_rows_cute(
                norm_tmp,
                fp8_base,
                sf_rows_base,
                sf_mma_base,
                expected_m=num_tokens,
                min_amax=shape.min_amax,
            )

        # Mutate inputs + poison fused outputs before parity verification
        state.normal_(0.0, 1.25)
        if pre_mix is not None:
            pre_mix.normal_(0.0, 0.75)
        fp8_fused.view(torch.uint8).fill_(0x7F)
        sf_fused.fill_(0x55)
        g_fused.replay()
        g_base.replay()
        torch.cuda.synchronize()

        sf_ref = sf_rows_base if scale_layout == "linear" else sf_mma_base
        live_sf_fused, pad_sf_fused = _split_mxfp8_scales(
            sf_fused, num_tokens, hd, scale_layout
        )
        live_sf_base, _ = _split_mxfp8_scales(sf_ref, num_tokens, hd, scale_layout)

        # 1. Strict 100% deterministic padding verification (independent of live scales)
        pad_ok = pad_sf_fused.numel() == 0 or bool((pad_sf_fused == 0x7F).all().item())
        if not pad_ok:
            raise AssertionError(
                f"Swizzled pad bytes corrupted for {shape.name} M={num_tokens}"
            )

        # 2. Scale-aware MXFP8 dequantization parity check against unfused 3-kernel baseline
        deq_fused = _dequantize_mxfp8(fp8_fused, live_sf_fused)
        deq_base = _dequantize_mxfp8(fp8_base, live_sf_base)
        if not bool(torch.isfinite(deq_fused).all().item()):
            raise AssertionError(
                f"Non-finite dequantized output for {shape.name} M={num_tokens}"
            )
        torch.testing.assert_close(deq_fused, deq_base, rtol=1.5e-1, atol=2.5e-1)

        # 3. Live-only scale and FP8 byte agreement diagnostics vs unfused 3-kernel baseline
        live_sf_exact = float((live_sf_fused == live_sf_base).float().mean().item())
        fp8_exact = float(
            (fp8_fused.view(torch.uint8) == fp8_base.view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        max_deq_err = float((deq_fused - deq_base).abs().max().item())

        fused_us = _time_graph(g_fused, flush_buf, warmup=warmup, iters=iters)
        base_us = _time_graph(g_base, flush_buf, warmup=warmup, iters=iters)

    # 4. Canonical MXFP8 encoding gate (outside timed region and frozen preparation session):
    # capture the fused kernel's BF16 norm output on the same mutated inputs, quantize via
    # quantize_mxfp8_rows_cute, and assert BIT-EXACT raw FP8 + live scale byte equality
    # against the production output.
    norm_diag = torch.empty((num_tokens, hd), device=device, dtype=torch.bfloat16)
    fp8_diag = torch.empty_like(fp8_fused)
    sf_diag = torch.empty_like(sf_fused)
    launch_fused_mhc_combine_norm_mxfp8(
        state,
        weight,
        fp8_diag,
        sf_diag,
        pre_mix=pre_mix,
        norm_out=norm_diag,
        eps=eps,
        norm_precision=norm_precision,
        scale_layout=scale_layout,
        round_combined=round_combined,
        min_amax=shape.min_amax,
        use_pdl=True,
    )
    fp8_canon = torch.empty_like(fp8_fused)
    sf_mma_canon = torch.full((swiz_nbytes,), 0x7F, device=device, dtype=torch.uint8)
    sf_rows_canon = (
        torch.empty((num_tokens, hd // 32), device=device, dtype=torch.uint8)
        if scale_layout == "linear"
        else None
    )
    quantize_mxfp8_rows_cute(
        norm_diag,
        fp8_canon,
        sf_rows_canon,
        sf_mma_canon,
        expected_m=num_tokens,
        min_amax=shape.min_amax,
    )
    torch.cuda.synchronize()
    sf_canon_ref = sf_rows_canon if scale_layout == "linear" else sf_mma_canon
    live_sf_canon, _ = _split_mxfp8_scales(sf_canon_ref, num_tokens, hd, scale_layout)
    # Note: _time_graph replayed g_fused on the exact same mutated (state, pre_mix),
    # so fp8_fused and live_sf_fused remain identical to the pre-timing snapshot.
    if not bool(torch.equal(fp8_fused.view(torch.uint8), fp8_canon.view(torch.uint8))):
        raise AssertionError(
            f"Production FP8 bytes diverge from canonical MXFP8 oracle for {shape.name} M={num_tokens}"
        )
    if not bool(torch.equal(live_sf_fused, live_sf_canon)):
        raise AssertionError(
            f"Production live UE8M0 scales diverge from canonical MXFP8 oracle for {shape.name} M={num_tokens}"
        )

    lbytes = _logical_bytes(hd, num_tokens, scale_layout, has_pre_mix=shape.has_pre_mix)
    bw_gbs = (lbytes / (fused_us * 1e-6)) / 1e9 if fused_us > 0 else 0.0
    return {
        "shape": shape.name,
        "M": num_tokens,
        "D": hd,
        "fused_us": fused_us,
        "base_us": base_us,
        "speedup": base_us / fused_us if fused_us > 0 else 0.0,
        "bw_gbs": bw_gbs,
        "fp8_exact": fp8_exact,
        "live_sf_exact": live_sf_exact,
        "max_deq_err": max_deq_err,
        "pad_ok": pad_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument(
        "--scale-layout", choices=("swizzled_128x4", "linear"), default="swizzled_128x4"
    )
    parser.add_argument(
        "--round-combined",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Round combined row to BF16 before RMSNorm (default: True, matching _MhcCollapse)",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--flush-mib", type=int, default=128)
    parser.add_argument("--shape", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.iters < 1:
        raise SystemExit(f"--iters must be >= 1, got {args.iters}")
    if args.warmup < 0:
        raise SystemExit(f"--warmup must be >= 0, got {args.warmup}")
    if args.flush_mib < 0:
        raise SystemExit(f"--flush-mib must be >= 0, got {args.flush_mib}")

    shapes = tuple(
        s for s in DEFAULT_SHAPES if args.shape is None or s.name == args.shape
    )
    if not shapes:
        raise SystemExit(f"Unknown --shape {args.shape!r}")

    contract_notes: list[str] = []
    if not args.round_combined:
        contract_notes.append(
            "fused keeps unrounded FP32 combined row vs baseline BF16 _MhcCollapse"
        )
    if args.norm_precision == "fp64":
        contract_notes.append(
            "fused uses pure-FP64 RMSNorm+affine vs baseline FP32 torch_rmsnorm"
        )
    if args.scale_layout == "linear":
        contract_notes.append(
            "baseline quantize_mxfp8_rows_cute also writes scale_mma alongside linear scale_rows"
        )

    if args.dry_run:
        print(
            f"[DRY-RUN] FusedMhcCombineNormMxfp8Kernel vs b12x_3k_unfused | "
            f"norm_precision={args.norm_precision} scale_layout={args.scale_layout} "
            f"round_combined={args.round_combined} shapes={len(shapes)} tokens={len(DEFAULT_TOKENS)}"
        )
        if contract_notes:
            print(f"[CONTRACT-NOTES] {'; '.join(contract_notes)}")
        for s in shapes:
            for t in DEFAULT_TOKENS:
                lb = _logical_bytes(
                    s.hidden_size, t, args.scale_layout, has_pre_mix=s.has_pre_mix
                )
                print(
                    f"[OK] {s.name:8s} M={t:4d} D={s.hidden_size:4d} "
                    f"min_amax={s.min_amax:.0e} logical_bytes={lb}"
                )
        return 0

    if not torch.cuda.is_available() or not is_supported():
        raise SystemExit("SM120/SM121 Blackwell GPU required (use --dry-run on CPU)")

    device = torch.device("cuda", torch.cuda.current_device())
    l2_bytes = int(
        getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0)
    )
    req_bytes = int(args.flush_mib) * 1024 * 1024
    eff_flush_bytes = max(req_bytes, 2 * l2_bytes) if req_bytes > 0 else 0
    flush_buf = (
        torch.randint(0, 255, (eff_flush_bytes,), dtype=torch.uint8, device=device)
        if eff_flush_bytes > 0
        else torch.empty((0,), dtype=torch.uint8, device=device)
    )

    print(
        f"FusedMhcCombineNormMxfp8Kernel Benchmark vs b12x_3k_unfused "
        f"(run_collapse + torch_rmsnorm + quantize_mxfp8_rows_cute) | "
        f"norm_precision={args.norm_precision} | scale_layout={args.scale_layout} | "
        f"round_combined={args.round_combined} | timing=median after "
        f"{eff_flush_bytes / (1024 * 1024):.1f} MiB RMW L2 eviction sweep "
        f"(L2={l2_bytes / (1024 * 1024):.1f} MiB) | iters={args.iters}"
    )
    if contract_notes:
        print(f"[NON-EQUIVALENT CONTRACT NOTES] {'; '.join(contract_notes)}")
    else:
        print(
            "[CONTRACT] Baseline-equivalent rounded-BF16 contraction + FP32 RMSNorm "
            "+ swizzled MXFP8 (note: torch_rmsnorm uses fastmath rsqrt vs fused IEEE sqrt+div)"
        )
    print(
        f"{'shape':8s} {'M':>4s} {'D':>5s} {'fused_us':>10s} {'b12x3k_us':>10s} "
        f"{'speedup':>9s} {'eff_log_GB/s':>12s} {'fp8_m':>7s} {'lsf_m':>7s} "
        f"{'max_deq':>8s} {'pad':>4s}"
    )
    for s in shapes:
        for t in DEFAULT_TOKENS:
            r = _run_case(
                s,
                t,
                norm_precision=args.norm_precision,
                round_combined=args.round_combined,
                scale_layout=args.scale_layout,
                warmup=args.warmup,
                iters=args.iters,
                flush_buf=flush_buf,
                device=device,
            )
            print(
                f"{r['shape']:8s} {r['M']:4d} {r['D']:5d} {r['fused_us']:10.2f} "
                f"{r['base_us']:10.2f} {r['speedup']:8.2f}x {r['bw_gbs']:12.1f} "
                f"{r['fp8_exact']:7.4f} {r['live_sf_exact']:7.4f} "
                f"{r['max_deq_err']:8.4f} {'OK' if r['pad_ok'] else 'FAIL':>4s}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
