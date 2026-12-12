# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark: single-launch fused FlowMatch Euler step (+ optional VAE
unscale/shift) vs eager unfused PyTorch across FLUX, Qwen-Image, and Z-Image
target latent shapes.

Usage:
  python benchmarks/experimental/b12x/bench_fused_flow_match_euler_step.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_flow_match_euler_step.py --dry-run --cold-l2 --json-out results/dry.json
  python benchmarks/experimental/b12x/bench_fused_flow_match_euler_step.py --iters 100 --cold-l2
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics

import torch

from b12x.preparation import PreparationSession, PreparedCall, require_prepared
from b12x.sequence._fused_flow_match_euler_step import (
    DEFAULT_THREADS_PER_BLOCK,
    FLOW_MATCH_EULER_STEP_COMPONENT,
    FusedFlowMatchEulerStepKernel,
    compute_grid_x,
    fused_flow_match_euler_step,
    fused_flow_match_euler_step_reference,
    plan_fused_flow_match_euler_step,
)
from benchmarks.experimental.b12x.common import (
    make_l2_flush_fn,
    resolve_l2_flush_bytes,
)

BASELINE_LABEL = "eager_unfused_pytorch"
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


@dataclass(frozen=True)
class BenchCase:
    name: str
    dit_family: str
    shape: tuple[int, ...]
    model_out_dtype: str = "bf16"
    out_dtype: str = "fp32"
    schedule_mode: str = "sigmas"
    step_index_dtype: str = "i32"
    unscale_mode: str = "none"
    velocity_sign: float = 1.0
    shift: float = 1.0
    scaling_factor: float = 0.3611
    shift_factor: float = 0.1159
    in_place: bool = False
    step_k: int = 12
    step_count: int = 28

    @property
    def num_elements(self) -> int:
        return math.prod(self.shape)

    @property
    def num_channels(self) -> int:
        return int(self.shape[-1])

    def fused_hbm_bytes(self) -> int:
        n = self.num_elements
        mo_bytes = 4 if self.model_out_dtype == "fp32" else 2
        out_bytes = 4 if self.out_dtype == "fp32" else 2
        total = n * (4 + mo_bytes + out_bytes) + 8
        if self.unscale_mode == "per_channel":
            total += 2 * self.num_channels * 4
        return total


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # FLUX (velocity_sign = +1.0, sigmas schedule, scalar VAE unscale/shift)
    BenchCase(
        name="flux_1024x1024_step",
        dit_family="flux",
        shape=(1, 4096, 64),
        model_out_dtype="bf16",
        out_dtype="fp32",
        schedule_mode="sigmas",
        unscale_mode="none",
        velocity_sign=1.0,
        in_place=True,
    ),
    BenchCase(
        name="flux_1024x1024_terminal",
        dit_family="flux",
        shape=(1, 4096, 64),
        model_out_dtype="bf16",
        out_dtype="bf16",
        schedule_mode="sigmas",
        unscale_mode="scalar",
        velocity_sign=1.0,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        step_k=27,
        step_count=28,
    ),
    BenchCase(
        name="flux_1280x768_step",
        dit_family="flux",
        shape=(1, 3840, 64),
        model_out_dtype="bf16",
        out_dtype="fp32",
        schedule_mode="sigmas",
        unscale_mode="none",
        velocity_sign=1.0,
        in_place=True,
    ),
    BenchCase(
        name="flux_1536x1024_step",
        dit_family="flux",
        shape=(1, 6144, 64),
        model_out_dtype="bf16",
        out_dtype="fp32",
        schedule_mode="sigmas",
        unscale_mode="none",
        velocity_sign=1.0,
        in_place=True,
    ),
    BenchCase(
        name="flux_2048x2048_terminal",
        dit_family="flux",
        shape=(1, 16384, 64),
        model_out_dtype="bf16",
        out_dtype="bf16",
        schedule_mode="sigmas",
        unscale_mode="scalar",
        velocity_sign=1.0,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        step_k=27,
        step_count=28,
    ),
    # Qwen-Image (velocity_sign = +1.0, shifted step_index, per-channel VAE affine)
    BenchCase(
        name="qwen_image_1024x1024_terminal",
        dit_family="qwen_image",
        shape=(1, 4096, 64),
        model_out_dtype="bf16",
        out_dtype="bf16",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="per_channel",
        velocity_sign=1.0,
        shift=2.2,
        step_k=27,
        step_count=28,
    ),
    BenchCase(
        name="qwen_image_1536x1024_terminal",
        dit_family="qwen_image",
        shape=(1, 6144, 64),
        model_out_dtype="bf16",
        out_dtype="fp32",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="per_channel",
        velocity_sign=1.0,
        shift=2.5,
        step_k=27,
        step_count=28,
    ),
    BenchCase(
        name="qwen_image_2048x2048_terminal",
        dit_family="qwen_image",
        shape=(1, 16384, 64),
        model_out_dtype="bf16",
        out_dtype="bf16",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="per_channel",
        velocity_sign=1.0,
        shift=3.2,
        step_k=27,
        step_count=28,
    ),
    # Z-Image (velocity_sign = -1.0, shifted step_index shift=3.0, scalar VAE unscale)
    BenchCase(
        name="z_image_1024x1024_step",
        dit_family="z_image",
        shape=(1, 4096, 64),
        model_out_dtype="bf16",
        out_dtype="fp32",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="none",
        velocity_sign=-1.0,
        shift=3.0,
        in_place=True,
        step_k=4,
        step_count=9,
    ),
    BenchCase(
        name="z_image_1280x768_terminal",
        dit_family="z_image",
        shape=(1, 3840, 64),
        model_out_dtype="bf16",
        out_dtype="bf16",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="scalar",
        velocity_sign=-1.0,
        shift=3.0,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        step_k=8,
        step_count=9,
    ),
    BenchCase(
        name="z_image_2048x2048_fp16_terminal",
        dit_family="z_image",
        shape=(1, 16384, 64),
        model_out_dtype="fp16",
        out_dtype="fp16",
        schedule_mode="step_index",
        step_index_dtype="i32",
        unscale_mode="scalar",
        velocity_sign=-1.0,
        shift=3.0,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        step_k=8,
        step_count=9,
    ),
)


def _unfused_flow_match_euler_step(
    *,
    latents: torch.Tensor,
    model_out: torch.Tensor,
    out: torch.Tensor,
    sigma_k: torch.Tensor | None = None,
    sigma_next: torch.Tensor | None = None,
    step_index: torch.Tensor | None = None,
    step_count: torch.Tensor | None = None,
    shift: float = 1.0,
    velocity_sign: float = 1.0,
    unscale_mode: str = "none",
    scaling_factor: float = 1.0,
    shift_factor: float = 0.0,
    channel_std_view: torch.Tensor | None = None,
    channel_mean_view: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture-safe eager unfused PyTorch baseline (no host syncs, no CPU RNG)."""
    if sigma_k is not None and sigma_next is not None:
        s_k = sigma_k.reshape(())
        s_next = sigma_next.reshape(())
    else:
        assert step_index is not None and step_count is not None
        k = step_index.reshape(()).long()
        n = step_count.reshape(()).long()
        valid = (k >= 0) & (k < n)
        remaining = torch.where(valid, n - k, 0)
        n_f = n.clamp_min(1).float()
        t_k = remaining.float() / n_f
        t_next = (remaining - 1).clamp_min(0).float() / n_f
        shift_m1 = shift - 1.0
        s_k = (shift * t_k) / (1.0 + shift_m1 * t_k)
        s_next = (shift * t_next) / (1.0 + shift_m1 * t_next)

    dt_signed = (s_next - s_k) * velocity_sign
    next_latents = latents + dt_signed * model_out.to(torch.float32)

    if unscale_mode == "scalar":
        result = next_latents / scaling_factor + shift_factor
    elif unscale_mode == "per_channel":
        assert channel_std_view is not None and channel_mean_view is not None
        result = next_latents * channel_std_view + channel_mean_view
    else:
        result = next_latents

    out.copy_(result.to(out.dtype))
    return out


def _make_case_inputs(
    case: BenchCase, *, device: torch.device, seed: int
) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latents_init = torch.randn(case.shape, dtype=torch.float32, generator=gen).to(
        device
    )
    model_out = (
        torch.randn(case.shape, dtype=torch.float32, generator=gen)
        .to(_DTYPE_MAP[case.model_out_dtype])
        .to(device)
    )
    out_dtype = _DTYPE_MAP[case.out_dtype]

    if case.schedule_mode == "sigmas":
        t_k = float(case.step_count - case.step_k) / float(case.step_count)
        t_next = float(case.step_count - case.step_k - 1) / float(case.step_count)
        sigma_k = torch.tensor(t_k, dtype=torch.float32, device=device)
        sigma_next = torch.tensor(t_next, dtype=torch.float32, device=device)
        step_index = None
        step_count = None
    else:
        idx_dtype = torch.int32 if case.step_index_dtype == "i32" else torch.int64
        sigma_k = None
        sigma_next = None
        step_index = torch.tensor(case.step_k, dtype=idx_dtype, device=device)
        step_count = torch.tensor(case.step_count, dtype=idx_dtype, device=device)

    if case.unscale_mode == "per_channel":
        c = case.num_channels
        channel_std = (
            torch.rand((c,), dtype=torch.float32, generator=gen) * 0.5 + 0.5
        ).to(device)
        channel_mean = (
            torch.randn((c,), dtype=torch.float32, generator=gen) * 0.25
        ).to(device)
        view_shape = [1] * len(case.shape)
        view_shape[-1] = c
        channel_std_view = channel_std.view(view_shape)
        channel_mean_view = channel_mean.view(view_shape)
    else:
        channel_std = None
        channel_mean = None
        channel_std_view = None
        channel_mean_view = None

    return {
        "latents_init": latents_init,
        "model_out": model_out,
        "out_dtype": out_dtype,
        "sigma_k": sigma_k,
        "sigma_next": sigma_next,
        "step_index": step_index,
        "step_count": step_count,
        "channel_std": channel_std,
        "channel_mean": channel_mean,
        "channel_std_view": channel_std_view,
        "channel_mean_view": channel_mean_view,
    }


def _case_kwargs(case: BenchCase, inputs: dict[str, object]) -> dict[str, object]:
    kw: dict[str, object] = {
        "velocity_sign": case.velocity_sign,
        "out_dtype": inputs["out_dtype"],
    }
    if case.schedule_mode == "sigmas":
        kw["sigma_k"] = inputs["sigma_k"]
        kw["sigma_next"] = inputs["sigma_next"]
    else:
        kw["step_index"] = inputs["step_index"]
        kw["step_count"] = inputs["step_count"]
        kw["shift"] = case.shift

    if case.unscale_mode == "scalar":
        kw["scaling_factor"] = case.scaling_factor
        kw["shift_factor"] = case.shift_factor
    elif case.unscale_mode == "per_channel":
        kw["channel_std"] = inputs["channel_std"]
        kw["channel_mean"] = inputs["channel_mean"]
    return kw


def _write_json(path_str: str | None, payload: dict[str, object]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _time_cuda_graph_us(
    graph: torch.cuda.CUDAGraph,
    *,
    stream: torch.cuda.Stream,
    warmup: int,
    iters: int,
    l2_flush: Callable[[], None] | None,
) -> list[float]:
    """Time one graph replay per sample with optional pre-event same-stream L2 eviction."""
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            if l2_flush is not None:
                l2_flush()
            graph.replay()
    stream.synchronize()

    samples_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        for _ in range(iters):
            if l2_flush is not None:
                l2_flush()
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            samples_us.append(float(start.elapsed_time(end)) * 1000.0)
    return samples_us


def _summary_us(samples_us: list[float]) -> dict[str, float]:
    ordered = sorted(samples_us)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "median_us": float(statistics.median(ordered)),
        "mean_us": float(statistics.fmean(ordered)),
        "min_us": float(ordered[0]),
        "p95_us": float(ordered[p95_idx]),
    }


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes: int,
    json_out: str | None,
) -> dict[str, object]:
    """Validate kernel geometry and CPU baseline vs reference parity without CUDA."""
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    header = (
        f"{'case':<32} {'shape':<16} {'sched':<10} {'unscale':<11} "
        f"{'grid_x':>6} {'hbm_MB':>8}"
    )
    print(header)
    print("-" * len(header))

    records: list[dict[str, object]] = []
    for idx, case in enumerate(cases):
        kernel = FusedFlowMatchEulerStepKernel(
            model_out_dtype=case.model_out_dtype,
            out_dtype=case.out_dtype,
            schedule_mode=case.schedule_mode,
            step_index_dtype=case.step_index_dtype,
            unscale_mode=case.unscale_mode,
            use_pdl=True,
            fast_math=fast_math,
            threads_per_block=DEFAULT_THREADS_PER_BLOCK,
        )
        grid_x = compute_grid_x(case.num_elements, kernel.threads_per_block)

        inputs = _make_case_inputs(case, device=torch.device("cpu"), seed=400 + idx)
        latents = inputs["latents_init"].clone()
        out_unfused = (
            latents
            if case.in_place and case.out_dtype == "fp32"
            else torch.empty(
                case.shape, dtype=inputs["out_dtype"], device=torch.device("cpu")
            )
        )
        _unfused_flow_match_euler_step(
            latents=latents,
            model_out=inputs["model_out"],
            out=out_unfused,
            sigma_k=inputs["sigma_k"],
            sigma_next=inputs["sigma_next"],
            step_index=inputs["step_index"],
            step_count=inputs["step_count"],
            shift=case.shift,
            velocity_sign=case.velocity_sign,
            unscale_mode=case.unscale_mode,
            scaling_factor=case.scaling_factor,
            shift_factor=case.shift_factor,
            channel_std_view=inputs["channel_std_view"],
            channel_mean_view=inputs["channel_mean_view"],
        )
        ref = fused_flow_match_euler_step_reference(
            latents=inputs["latents_init"],
            model_out=inputs["model_out"],
            **_case_kwargs(case, inputs),
        )
        atol = 1e-6 if case.out_dtype == "fp32" else 1e-2
        rtol = 1e-6 if case.out_dtype == "fp32" else 1e-2
        torch.testing.assert_close(out_unfused, ref, atol=atol, rtol=rtol)

        hbm_mb = case.fused_hbm_bytes() / (1024.0 * 1024.0)
        print(
            f"{case.name:<32} {str(case.shape):<16} {case.schedule_mode:<10} "
            f"{case.unscale_mode:<11} {grid_x:>6} {hbm_mb:>8.2f} [OK]"
        )
        records.append(
            {
                "name": case.name,
                "dit_family": case.dit_family,
                "shape": list(case.shape),
                "model_out_dtype": case.model_out_dtype,
                "out_dtype": case.out_dtype,
                "schedule_mode": case.schedule_mode,
                "unscale_mode": case.unscale_mode,
                "velocity_sign": case.velocity_sign,
                "grid_x": grid_x,
                "fused_hbm_bytes": case.fused_hbm_bytes(),
                "cpu_baseline_parity": True,
            }
        )

    payload: dict[str, object] = {
        "mode": "dry_run",
        "baseline_label": BASELINE_LABEL,
        "fast_math": bool(fast_math),
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes": int(resolved_l2_bytes),
        "cases": records,
    }
    _write_json(json_out, payload)
    return payload


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    verify: bool,
    fast_math: bool,
    cold_l2: bool,
    l2_flush_bytes: int,
    json_out: str | None,
) -> dict[str, object]:
    """Run SM120 CUDA-Graph benchmark with PreparationSession and unfused PyTorch baseline."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU benchmark; pass --dry-run on CPU")
    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, l2_flush_bytes)

    header = (
        f"{'case':<32} {'fused_us':>9} {'pdl_us':>8} {'unfused_us':>11} "
        f"{'speedup':>8} {'fused_GB/s':>10}"
    )
    print(
        f"Device: {torch.cuda.get_device_name(device)} | fast_math={fast_math} | "
        f"cold_l2={cold_l2} (l2_flush_bytes={resolved_l2_bytes}) | "
        f"baseline={BASELINE_LABEL}"
    )
    print(header)
    print("-" * len(header))

    records: list[dict[str, object]] = []
    for idx, case in enumerate(cases):
        # Strictly pre-allocate and warm unfused baseline BEFORE PreparationSession / freeze.
        inputs = _make_case_inputs(case, device=device, seed=1000 + idx)
        latents_fused = inputs["latents_init"].clone()
        latents_pdl = inputs["latents_init"].clone()
        latents_unfused = inputs["latents_init"].clone()

        if case.in_place and case.out_dtype == "fp32":
            out_fused = latents_fused
            out_pdl = latents_pdl
            out_unfused = latents_unfused
        else:
            out_fused = torch.empty(
                case.shape, dtype=inputs["out_dtype"], device=device
            )
            out_pdl = torch.empty(case.shape, dtype=inputs["out_dtype"], device=device)
            out_unfused = torch.empty(
                case.shape, dtype=inputs["out_dtype"], device=device
            )

        def _run_unfused(
            _lat=latents_unfused,
            _mo=inputs["model_out"],
            _out=out_unfused,
            _sk=inputs["sigma_k"],
            _sn=inputs["sigma_next"],
            _si=inputs["step_index"],
            _sc=inputs["step_count"],
            _sv=inputs["channel_std_view"],
            _mv=inputs["channel_mean_view"],
            _case=case,
        ) -> None:
            _unfused_flow_match_euler_step(
                latents=_lat,
                model_out=_mo,
                out=_out,
                sigma_k=_sk,
                sigma_next=_sn,
                step_index=_si,
                step_count=_sc,
                shift=_case.shift,
                velocity_sign=_case.velocity_sign,
                unscale_mode=_case.unscale_mode,
                scaling_factor=_case.scaling_factor,
                shift_factor=_case.shift_factor,
                channel_std_view=_sv,
                channel_mean_view=_mv,
            )

        timing_stream = torch.cuda.Stream(device=device)
        timing_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(timing_stream):
            for _ in range(max(warmup, 2)):
                _run_unfused()
            if l2_flush is not None:
                l2_flush()
        timing_stream.synchronize()
        torch.cuda.synchronize(device)

        case_kw = _case_kwargs(case, inputs)

        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=1,
            reclaim_programs=False,
        ) as session:
            plan_no_pdl = plan_fused_flow_match_euler_step(
                model_out_dtype=case.model_out_dtype,
                out_dtype=case.out_dtype,
                schedule_mode=case.schedule_mode,
                step_index_dtype=case.step_index_dtype,
                unscale_mode=case.unscale_mode,
                use_pdl=False,
                fast_math=fast_math,
                threads_per_block=DEFAULT_THREADS_PER_BLOCK,
                device=device,
            )
            plan_pdl = plan_fused_flow_match_euler_step(
                model_out_dtype=case.model_out_dtype,
                out_dtype=case.out_dtype,
                schedule_mode=case.schedule_mode,
                step_index_dtype=case.step_index_dtype,
                unscale_mode=case.unscale_mode,
                use_pdl=True,
                fast_math=fast_math,
                threads_per_block=DEFAULT_THREADS_PER_BLOCK,
                device=device,
            )

            session.prepare(
                (
                    plan_no_pdl.request(
                        name=f"{case.name}-no-pdl",
                        prepare_call=lambda state, _lat=latents_fused, _out=out_fused: (
                            PreparedCall(
                                run=lambda: fused_flow_match_euler_step(
                                    latents=_lat,
                                    model_out=inputs["model_out"],
                                    out=_out,
                                    use_pdl=False,
                                    fast_math=fast_math,
                                    prepared=state,
                                    **case_kw,
                                ),
                                owners=(state, _lat, _out),
                            )
                        ),
                    ),
                    plan_pdl.request(
                        name=f"{case.name}-pdl",
                        prepare_call=lambda state, _lat=latents_pdl, _out=out_pdl: (
                            PreparedCall(
                                run=lambda: fused_flow_match_euler_step(
                                    latents=_lat,
                                    model_out=inputs["model_out"],
                                    out=_out,
                                    use_pdl=True,
                                    fast_math=fast_math,
                                    prepared=state,
                                    **case_kw,
                                ),
                                owners=(state, _lat, _out),
                            )
                        ),
                    ),
                )
            )
            state_no_pdl = require_prepared(
                plan_no_pdl, FLOW_MATCH_EULER_STEP_COMPONENT, device
            )
            state_pdl = require_prepared(
                plan_pdl, FLOW_MATCH_EULER_STEP_COMPONENT, device
            )
            session.freeze()

            if verify:
                latents_fused.copy_(inputs["latents_init"])
                latents_pdl.copy_(inputs["latents_init"])
                latents_unfused.copy_(inputs["latents_init"])
                fused_flow_match_euler_step(
                    latents=latents_fused,
                    model_out=inputs["model_out"],
                    out=out_fused,
                    use_pdl=False,
                    fast_math=fast_math,
                    prepared=state_no_pdl,
                    **case_kw,
                )
                fused_flow_match_euler_step(
                    latents=latents_pdl,
                    model_out=inputs["model_out"],
                    out=out_pdl,
                    use_pdl=True,
                    fast_math=fast_math,
                    prepared=state_pdl,
                    **case_kw,
                )
                _run_unfused()
                ref = fused_flow_match_euler_step_reference(
                    latents=inputs["latents_init"],
                    model_out=inputs["model_out"],
                    **case_kw,
                )
                torch.cuda.synchronize(device)
                atol = 1e-5 if case.out_dtype == "fp32" else 1e-2
                rtol = 1e-5 if case.out_dtype == "fp32" else 1e-2
                torch.testing.assert_close(out_fused, ref, atol=atol, rtol=rtol)
                torch.testing.assert_close(out_pdl, ref, atol=atol, rtol=rtol)
                torch.testing.assert_close(out_unfused, ref, atol=atol, rtol=rtol)

            timing_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(timing_stream):
                fused_flow_match_euler_step(
                    latents=latents_fused,
                    model_out=inputs["model_out"],
                    out=out_fused,
                    use_pdl=False,
                    fast_math=fast_math,
                    prepared=state_no_pdl,
                    **case_kw,
                )
                fused_flow_match_euler_step(
                    latents=latents_pdl,
                    model_out=inputs["model_out"],
                    out=out_pdl,
                    use_pdl=True,
                    fast_math=fast_math,
                    prepared=state_pdl,
                    **case_kw,
                )
            timing_stream.synchronize()

            g_fused = torch.cuda.CUDAGraph()
            g_pdl = torch.cuda.CUDAGraph()
            g_unfused = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g_fused, stream=timing_stream):
                    fused_flow_match_euler_step(
                        latents=latents_fused,
                        model_out=inputs["model_out"],
                        out=out_fused,
                        use_pdl=False,
                        fast_math=fast_math,
                        prepared=state_no_pdl,
                        **case_kw,
                    )
                with torch.cuda.graph(g_pdl, stream=timing_stream):
                    fused_flow_match_euler_step(
                        latents=latents_pdl,
                        model_out=inputs["model_out"],
                        out=out_pdl,
                        use_pdl=True,
                        fast_math=fast_math,
                        prepared=state_pdl,
                        **case_kw,
                    )
                with torch.cuda.graph(g_unfused, stream=timing_stream):
                    _run_unfused()

                fused_stats = _summary_us(
                    _time_cuda_graph_us(
                        g_fused,
                        stream=timing_stream,
                        warmup=warmup,
                        iters=iters,
                        l2_flush=l2_flush,
                    )
                )
                pdl_stats = _summary_us(
                    _time_cuda_graph_us(
                        g_pdl,
                        stream=timing_stream,
                        warmup=warmup,
                        iters=iters,
                        l2_flush=l2_flush,
                    )
                )
                unfused_stats = _summary_us(
                    _time_cuda_graph_us(
                        g_unfused,
                        stream=timing_stream,
                        warmup=warmup,
                        iters=iters,
                        l2_flush=l2_flush,
                    )
                )
            finally:
                g_fused.reset()
                g_pdl.reset()
                g_unfused.reset()

        fused_med = fused_stats["median_us"]
        pdl_med = pdl_stats["median_us"]
        unfused_med = unfused_stats["median_us"]
        speedup = unfused_med / fused_med if fused_med > 0.0 else 0.0
        eff_gb_s = (
            (case.fused_hbm_bytes() / (fused_med * 1e-6)) / 1e9
            if fused_med > 0.0
            else 0.0
        )
        print(
            f"{case.name:<32} {fused_med:>9.2f} {pdl_med:>8.2f} {unfused_med:>11.2f} "
            f"{speedup:>7.2f}x {eff_gb_s:>10.1f}"
        )
        records.append(
            {
                "name": case.name,
                "dit_family": case.dit_family,
                "shape": list(case.shape),
                "model_out_dtype": case.model_out_dtype,
                "out_dtype": case.out_dtype,
                "schedule_mode": case.schedule_mode,
                "unscale_mode": case.unscale_mode,
                "velocity_sign": case.velocity_sign,
                "fused_hbm_bytes": case.fused_hbm_bytes(),
                "fused_no_pdl": fused_stats,
                "fused_pdl": pdl_stats,
                BASELINE_LABEL: unfused_stats,
                "speedup_vs_unfused": speedup,
                "effective_gb_s": eff_gb_s,
            }
        )

    payload: dict[str, object] = {
        "mode": "gpu",
        "device": torch.cuda.get_device_name(device),
        "baseline_label": BASELINE_LABEL,
        "fast_math": bool(fast_math),
        "cold_l2": bool(cold_l2),
        "l2_flush_bytes": int(resolved_l2_bytes),
        "warmup": int(warmup),
        "iters": int(iters),
        "cases": records,
    }
    _write_json(json_out, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry and CPU reference parity without CUDA",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--fast-math",
        action="store_true",
        default=False,
        help="Enable approximate reciprocal division (default: False)",
    )
    parser.add_argument(
        "--cold-l2",
        action="store_true",
        default=False,
        help="Evict L2 cache before each timed graph replay",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Explicit L2 eviction sweep size in bytes (0 = auto 2x device L2)",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Substring filter on case name",
    )
    parser.add_argument(
        "--json-out",
        "--output",
        dest="json_out",
        type=str,
        default=None,
        help="Write structured benchmark JSON report to this path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if args.dry_run:
        run_dry_run(
            cases,
            fast_math=bool(args.fast_math),
            cold_l2=bool(args.cold_l2),
            l2_flush_bytes=int(args.l2_flush_bytes),
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            warmup=int(args.warmup),
            iters=int(args.iters),
            verify=not args.no_verify,
            fast_math=bool(args.fast_math),
            cold_l2=bool(args.cold_l2),
            l2_flush_bytes=int(args.l2_flush_bytes),
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
