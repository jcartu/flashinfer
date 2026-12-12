# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark: single-launch FusedSubspaceSteeringKernel vs unfused PyTorch.

Covers target LLM and Diffusion DUO dimensions across decode (M in {1, 4, 16, 64})
and prefill/diffusion (S in {77, 256, 512, 4096}) for rank K in {1, 2, 4},
including mixed stock+steered batches with bitwise-exact zero-scale bypass.

Usage:
  python benchmarks/experimental/b12x/bench_fused_subspace_steering.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_subspace_steering.py --iters 50
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import statistics

import torch

from b12x.norm._fused_subspace_steering import (
    FusedSubspaceSteeringKernel,
    SubspaceSteeringQuery,
    fused_subspace_steering_reference,
    plan as plan_subspace_steering,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    batch: int
    seq_len: int
    hidden_dim: int
    rank: int
    dtype_code: str = "bf16"
    mixed_zero_fraction: float = 0.5
    inplace: bool = False

    @property
    def num_rows(self) -> int:
        return self.batch * self.seq_len

    def fused_hbm_bytes(self) -> int:
        elem_b = 4 if self.dtype_code == "fp32" else 2
        m, d, k = self.num_rows, self.hidden_dim, self.rank
        active_frac = 1.0 - self.mixed_zero_fraction
        if self.inplace:
            # In-place bypassed rows do not write back; active rows read + write x.
            x_bytes = int(round(m * d * elem_b * (2.0 * active_frac)))
        else:
            x_bytes = 2 * m * d * elem_b
        basis_bytes = k * d * 4
        scale_bytes = self.batch * 4
        return x_bytes + basis_bytes + scale_bytes


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Diffusion DUO: CLIP-L (D=768, S=77), Qwen3 Z-Image (D=2560, S=256), FLUX (D=3072, S=512)
    BenchCase("clip_l_b4_s77_d768_k1", 4, 77, 768, 1, "bf16", 0.5, False),
    BenchCase("clip_l_b4_s77_d768_k4", 4, 77, 768, 4, "bf16", 0.5, True),
    BenchCase("qwen3_zimg_b4_s256_d2560_k2", 4, 256, 2560, 2, "bf16", 0.5, False),
    BenchCase("qwen3_zimg_b4_s256_d2560_k4", 4, 256, 2560, 4, "bf16", 0.0, False),
    BenchCase("flux_b2_s512_d3072_k4", 2, 512, 3072, 4, "bf16", 0.5, False),
    # Qwen3-VL / LLM decode & prefill: D in {3840, 4096, 5120, 7168}
    BenchCase("qwen3vl_m16_d3840_k4", 16, 1, 3840, 4, "bf16", 0.5, False),
    BenchCase("llm_m1_d4096_k4", 1, 1, 4096, 4, "bf16", 0.0, False),
    BenchCase("llm_m4_d4096_k4", 4, 1, 4096, 4, "bf16", 0.5, True),
    BenchCase("llm_m16_d4096_k2", 16, 1, 4096, 2, "fp16", 0.5, False),
    BenchCase("llm_m64_d5120_k4", 64, 1, 5120, 4, "bf16", 0.5, False),
    BenchCase("dsv41_m1_d7168_k4", 1, 1, 7168, 4, "bf16", 0.0, False),
    BenchCase("dsv41_m4_d7168_k4", 4, 1, 7168, 4, "bf16", 0.5, False),
    BenchCase("dsv41_m16_d7168_k4", 16, 1, 7168, 4, "bf16", 0.5, True),
    BenchCase("dsv41_m64_d7168_k4", 64, 1, 7168, 4, "bf16", 0.5, False),
    BenchCase("dsv41_b1_s4096_d7168_k4", 1, 4096, 7168, 4, "bf16", 0.0, False),
    BenchCase("dsv41_m16_d7168_k4_fp32", 16, 1, 7168, 4, "fp32", 0.5, False),
)

_CODE_TO_DTYPE = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def _make_orthonormal_basis(
    rank: int, hidden_dim: int, *, seed: int, device: torch.device | str
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden_dim, rank), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.t().contiguous().to(device=device)


def _unfused_subspace_steering(
    x: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
    strength: float | Sequence[float] | torch.Tensor = 1.0,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture-safe unfused PyTorch baseline with bitwise-exact zero-scale bypass."""
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D or 3D, got shape {tuple(x.shape)}")
    hidden_dim = int(x.shape[-1])
    num_rows = int(x.shape[0]) if x.ndim == 2 else int(x.shape[0] * x.shape[1])
    rank = int(basis.shape[0])
    out_tensor = torch.empty_like(x) if out is None else out
    if num_rows == 0:
        return out_tensor

    x_2d = x.reshape(num_rows, hidden_dim)
    out_2d = out_tensor.reshape(num_rows, hidden_dim)
    raw_dtype = torch.int32 if x.dtype == torch.float32 else torch.int16

    if scale.ndim == 0 or scale.shape == (1,):
        scale_rows = scale.reshape(1).expand(num_rows)
    elif x.ndim == 2 and scale.shape == (x.shape[0],):
        scale_rows = scale
    elif x.ndim == 3 and scale.shape == (x.shape[0],):
        scale_rows = scale.repeat_interleave(int(x.shape[1]))
    elif x.ndim == 3 and scale.shape == (x.shape[0], x.shape[1]):
        scale_rows = scale.reshape(num_rows)
    else:
        raise ValueError(
            f"scale shape {tuple(scale.shape)} incompatible with x shape {tuple(x.shape)}"
        )

    if isinstance(strength, torch.Tensor):
        if strength.ndim == 0 or strength.shape == (1,):
            strength_vec = strength.reshape(1).expand(rank)
        else:
            strength_vec = strength
    elif isinstance(strength, (int, float)):
        strength_vec = torch.full(
            (rank,), float(strength), dtype=torch.float32, device=x.device
        )
    else:
        strength_vec = torch.tensor(
            [float(v) for v in strength], dtype=torch.float32, device=x.device
        )

    x_f32 = x_2d.to(torch.float32)
    proj = torch.matmul(x_f32, basis.t())
    coeff = (scale_rows.unsqueeze(-1) * strength_vec.unsqueeze(0)) * proj
    y_cast = (x_f32 - torch.matmul(coeff, basis)).to(x.dtype)

    zero_mask = (
        (scale_rows.contiguous().view(torch.int32) & 0x7FFFFFFF) == 0
    ).unsqueeze(-1)
    torch.where(
        zero_mask,
        x_2d.view(raw_dtype),
        y_cast.view(raw_dtype),
        out=out_2d.view(raw_dtype),
    )
    return out_tensor


def _time_single_graph_replay_us(
    graph: torch.cuda.CUDAGraph,
    *,
    stream: torch.cuda.Stream,
    iters: int,
    l2_flush: Callable[[], None] | None,
    restore: Callable[[], object] | None = None,
) -> list[float]:
    """Record one CUDA event pair per graph replay, converting ms to us once."""
    samples_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        with torch.cuda.stream(stream):
            if restore is not None:
                restore()
            if l2_flush is not None:
                l2_flush()
            start.record(stream)
            graph.replay()
            end.record(stream)
        stream.synchronize()
        samples_us.append(float(start.elapsed_time(end)) * 1000.0)
    return samples_us


def _write_json(path_str: str, payload: dict[str, object]) -> None:
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    l2_flush: bool,
    l2_flush_bytes: int,
    json_out: str | None,
) -> dict[str, object]:
    """Validate geometry and CPU reference/unfused parity without any GPU queries."""
    header = (
        f"{'case':<28} {'B':>4} {'S':>4} {'D':>5} {'K':>2} "
        f"{'dtype':<5} {'thr':>4} {'iters':>5} {'cache_x':>7} {'hbm_KB':>9}"
    )
    print(header)
    print("-" * len(header))
    rows: list[dict[str, object]] = []
    for c in cases:
        kernel = FusedSubspaceSteeringKernel(
            hidden_dim=c.hidden_dim,
            rank=c.rank,
            dtype_code=c.dtype_code,
            vec_aligned=True,
            use_pdl=True,
        )
        print(
            f"{c.name:<28} {c.batch:>4} {c.seq_len:>4} {c.hidden_dim:>5} {c.rank:>2} "
            f"{c.dtype_code:<5} {kernel.block_threads:>4} {kernel.iters:>5} "
            f"{str(kernel.cache_x_in_regs):>7} {c.fused_hbm_bytes() / 1024.0:>9.2f} [OK]"
        )
        rows.append(
            {
                "name": c.name,
                "batch": c.batch,
                "seq_len": c.seq_len,
                "hidden_dim": c.hidden_dim,
                "rank": c.rank,
                "dtype_code": c.dtype_code,
                "mixed_zero_fraction": c.mixed_zero_fraction,
                "inplace": c.inplace,
                "block_threads": kernel.block_threads,
                "iters_per_thread": kernel.iters,
                "cache_x_in_regs": kernel.cache_x_in_regs,
                "fused_hbm_bytes": c.fused_hbm_bytes(),
            }
        )

    # CPU smoke check verifying _unfused_subspace_steering matches exact reference.
    gen = torch.Generator(device="cpu").manual_seed(17)
    smoke_x = torch.randn((4, 3, 768), generator=gen, dtype=torch.bfloat16)
    smoke_basis = _make_orthonormal_basis(4, 768, seed=19, device="cpu")
    smoke_scale = torch.tensor([0.0, 1.0, -0.0, -0.5], dtype=torch.float32)
    smoke_strength = torch.tensor([1.0, 0.5, 0.0, 1.5], dtype=torch.float32)
    ref_out = fused_subspace_steering_reference(
        smoke_x, smoke_basis, smoke_scale, strength=smoke_strength
    )
    unfused_out = _unfused_subspace_steering(
        smoke_x, smoke_basis, smoke_scale, strength=smoke_strength
    )
    assert torch.equal(ref_out.view(torch.uint16), unfused_out.view(torch.uint16)), (
        "dry-run CPU smoke check failed: unfused baseline diverged from reference"
    )

    payload: dict[str, object] = {
        "mode": "dry_run",
        "l2_flush": bool(l2_flush),
        "l2_flush_bytes": int(l2_flush_bytes),
        "cases": rows,
    }
    if json_out:
        _write_json(json_out, payload)
    return payload


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    verify: bool,
    l2_flush: bool,
    l2_flush_bytes: int,
    json_out: str | None,
) -> dict[str, object]:
    from b12x.preparation import PreparationSession, PreparedCall
    from benchmarks.experimental.b12x.common import (
        make_l2_flush_fn,
        resolve_l2_flush_bytes,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU benchmark; use --dry-run on CPU")

    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes) if l2_flush else 0
    l2_flush_fn = make_l2_flush_fn(l2_flush, resolved_l2_bytes) if l2_flush else None

    header = (
        f"{'case':<28} {'fused_us':>9} {'pdl_us':>8} {'unfused_us':>10} "
        f"{'speedup':>8} {'pdl_spd':>8} {'fused_GB/s':>10}"
    )
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    for idx, c in enumerate(cases):
        dtype = _CODE_TO_DTYPE[c.dtype_code]
        gen = torch.Generator(device="cpu").manual_seed(1000 + idx)
        shape = (
            (c.batch, c.seq_len, c.hidden_dim)
            if c.seq_len > 1
            else (c.batch, c.hidden_dim)
        )
        x_src = torch.randn(shape, generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        basis = _make_orthonormal_basis(
            c.rank, c.hidden_dim, seed=2000 + idx, device=device
        )
        scale_list = [
            0.0 if (b % 2 == 0 and c.mixed_zero_fraction > 0.0) else 1.0
            for b in range(c.batch)
        ]
        if c.batch >= 3 and c.mixed_zero_fraction > 0.0:
            scale_list[2] = -0.0
        scale = torch.tensor(scale_list, dtype=torch.float32, device=device)
        strength = torch.linspace(
            0.5, 1.5, steps=c.rank, dtype=torch.float32, device=device
        )

        x_fused = x_src.clone()
        x_pdl = x_src.clone()
        x_unfused = x_src.clone()
        out_fused = x_fused if c.inplace else torch.empty_like(x_fused)
        out_pdl = x_pdl if c.inplace else torch.empty_like(x_pdl)
        out_unfused = x_unfused if c.inplace else torch.empty_like(x_unfused)

        # Pre-allocate, warm, and synchronize the unfused baseline strictly BEFORE
        # entering PreparationSession / session.freeze().
        _unfused_subspace_steering(
            x_unfused, basis, scale, strength=strength, out=out_unfused
        )
        for _ in range(warmup):
            if c.inplace:
                x_unfused.copy_(x_src)
            _unfused_subspace_steering(
                x_unfused, basis, scale, strength=strength, out=out_unfused
            )
        torch.cuda.synchronize(device)

        q_no_pdl = SubspaceSteeringQuery(
            hidden_dim=c.hidden_dim,
            rank=c.rank,
            dtype_code=c.dtype_code,
            vec_aligned=True,
            use_pdl=False,
        )
        q_pdl = SubspaceSteeringQuery(
            hidden_dim=c.hidden_dim,
            rank=c.rank,
            dtype_code=c.dtype_code,
            vec_aligned=True,
            use_pdl=True,
        )
        p_no_pdl = plan_subspace_steering(q_no_pdl, device=device)
        p_pdl = plan_subspace_steering(q_pdl, device=device)

        with PreparationSession(
            device=device,
            autotune=False,
            compile_workers=0,
            reclaim_programs=False,
        ) as session:
            session.prepare(
                (
                    p_no_pdl.request(
                        name=f"{c.name}_no_pdl",
                        prepare_call=lambda state,
                        _x=x_fused,
                        _o=out_fused: PreparedCall(
                            run=lambda: state.run(
                                _x, basis, scale, strength=strength, out=_o
                            ),
                            output=_o,
                        ),
                    ),
                    p_pdl.request(
                        name=f"{c.name}_pdl",
                        prepare_call=lambda state, _x=x_pdl, _o=out_pdl: PreparedCall(
                            run=lambda: state.run(
                                _x, basis, scale, strength=strength, out=_o
                            ),
                            output=_o,
                        ),
                    ),
                )
            )
            session.freeze()

            state_no_pdl = p_no_pdl.prepared.state
            state_pdl = p_pdl.prepared.state

            # Always execute at least one correctness launch even with --warmup 0.
            if verify:
                x_fused.copy_(x_src)
                x_pdl.copy_(x_src)
                x_unfused.copy_(x_src)
                state_no_pdl.run(
                    x_fused, basis, scale, strength=strength, out=out_fused
                )
                state_pdl.run(x_pdl, basis, scale, strength=strength, out=out_pdl)
                _unfused_subspace_steering(
                    x_unfused, basis, scale, strength=strength, out=out_unfused
                )
                torch.cuda.synchronize(device)
                atol = (
                    1e-2
                    if c.dtype_code == "bf16"
                    else (2e-3 if c.dtype_code == "fp16" else 1e-4)
                )
                rtol = (
                    1e-2
                    if c.dtype_code == "bf16"
                    else (2e-3 if c.dtype_code == "fp16" else 1e-4)
                )
                torch.testing.assert_close(out_fused, out_unfused, atol=atol, rtol=rtol)
                torch.testing.assert_close(out_pdl, out_unfused, atol=atol, rtol=rtol)
                raw_dtype = torch.int32 if dtype == torch.float32 else torch.uint16
                for b, s_val in enumerate(scale_list):
                    if s_val == 0.0:
                        assert torch.equal(
                            out_fused[b].view(raw_dtype), x_src[b].view(raw_dtype)
                        ), f"{c.name}: stock identity mismatch on batch {b} (no_pdl)"
                        assert torch.equal(
                            out_pdl[b].view(raw_dtype), x_src[b].view(raw_dtype)
                        ), f"{c.name}: stock identity mismatch on batch {b} (pdl)"

            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))

            def _capture(fn: Callable[[], object]) -> torch.cuda.CUDAGraph:
                with torch.cuda.stream(stream):
                    for _ in range(max(warmup, 1)):
                        fn()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    fn()
                stream.synchronize()
                return graph

            g_fused = _capture(
                lambda: state_no_pdl.run(
                    x_fused, basis, scale, strength=strength, out=out_fused
                )
            )
            g_pdl = _capture(
                lambda: state_pdl.run(
                    x_pdl, basis, scale, strength=strength, out=out_pdl
                )
            )
            g_unfused = _capture(
                lambda: _unfused_subspace_steering(
                    x_unfused, basis, scale, strength=strength, out=out_unfused
                )
            )
            try:
                fused_samples = _time_single_graph_replay_us(
                    g_fused,
                    stream=stream,
                    iters=iters,
                    l2_flush=l2_flush_fn,
                    restore=(lambda: x_fused.copy_(x_src)) if c.inplace else None,
                )
                pdl_samples = _time_single_graph_replay_us(
                    g_pdl,
                    stream=stream,
                    iters=iters,
                    l2_flush=l2_flush_fn,
                    restore=(lambda: x_pdl.copy_(x_src)) if c.inplace else None,
                )
                unfused_samples = _time_single_graph_replay_us(
                    g_unfused,
                    stream=stream,
                    iters=iters,
                    l2_flush=l2_flush_fn,
                    restore=(lambda: x_unfused.copy_(x_src)) if c.inplace else None,
                )
            finally:
                g_fused.reset()
                g_pdl.reset()
                g_unfused.reset()

        fused_us = statistics.median(fused_samples)
        pdl_us = statistics.median(pdl_samples)
        unfused_us = statistics.median(unfused_samples)
        speedup = unfused_us / fused_us
        pdl_speedup = unfused_us / pdl_us
        eff_gb_s = (c.fused_hbm_bytes() / (fused_us * 1e-6)) / 1e9
        print(
            f"{c.name:<28} {fused_us:>9.2f} {pdl_us:>8.2f} {unfused_us:>10.2f} "
            f"{speedup:>7.2f}x {pdl_speedup:>7.2f}x {eff_gb_s:>10.1f}"
        )
        results.append(
            {
                "name": c.name,
                "batch": c.batch,
                "seq_len": c.seq_len,
                "hidden_dim": c.hidden_dim,
                "rank": c.rank,
                "dtype_code": c.dtype_code,
                "mixed_zero_fraction": c.mixed_zero_fraction,
                "inplace": c.inplace,
                "fused_median_us": fused_us,
                "pdl_median_us": pdl_us,
                "unfused_median_us": unfused_us,
                "speedup_vs_unfused": speedup,
                "pdl_speedup_vs_unfused": pdl_speedup,
                "fused_effective_gb_s": eff_gb_s,
            }
        )

    payload: dict[str, object] = {
        "mode": "gpu",
        "device": str(device),
        "l2_flush": bool(l2_flush),
        "l2_flush_bytes": int(resolved_l2_bytes),
        "warmup": int(warmup),
        "iters": int(iters),
        "cases": results,
    }
    if json_out:
        _write_json(json_out, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate geometry on CPU without CUDA"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--l2-flush",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evict L2 cache before each timed graph replay",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Override L2 eviction buffer size in bytes (0 = auto on GPU)",
    )
    parser.add_argument(
        "--filter", type=str, default="", help="Substring filter on case name"
    )
    parser.add_argument(
        "--json-out", type=str, default=None, help="Optional JSON results output path"
    )
    args = parser.parse_args(argv)
    if args.iters < 1 or args.warmup < 0 or args.l2_flush_bytes < 0:
        parser.error(
            "iters must be positive and warmup and l2-flush-bytes must be nonnegative"
        )

    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if args.dry_run:
        run_dry_run(
            cases,
            l2_flush=args.l2_flush,
            l2_flush_bytes=args.l2_flush_bytes,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            warmup=args.warmup,
            iters=args.iters,
            verify=not args.no_verify,
            l2_flush=args.l2_flush,
            l2_flush_bytes=args.l2_flush_bytes,
            json_out=args.json_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
