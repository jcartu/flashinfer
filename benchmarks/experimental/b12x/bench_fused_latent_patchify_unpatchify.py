# Copyright (c) 2026 by the b12x authors.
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

"""SM120 CUDA-Graph benchmark for FusedLatentPatchifyUnpatchifyKernel.

Compares single-launch SM120 CuTe-DSL 2x2 latent patchify / unpatchify (with
optional fused FP32 scalar or per-channel VAE unscale/shift, PDL off and on)
against an unfused eager PyTorch Diffusers-style baseline across FLUX, Z-Image,
Qwen-Image, SD3, and Flux2 latent geometries.

Usage:
  python benchmarks/experimental/b12x/bench_fused_latent_patchify_unpatchify.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_latent_patchify_unpatchify.py --dry-run --cold-l2 --json-out /tmp/out/dry.json
  python benchmarks/experimental/b12x/bench_fused_latent_patchify_unpatchify.py --iters 100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
from typing import Any

import torch

from b12x.sequence._fused_latent_patchify_unpatchify import (
    FusedLatentPatchifyUnpatchifyKernel,
    compile_fused_latent_patchify_unpatchify,
    fused_latent_patchify,
    fused_latent_patchify_reference,
    fused_latent_unpatchify,
    fused_latent_unpatchify_reference,
)

try:
    from benchmarks.experimental.b12x.common import (
        bench_cuda_graph,
        capture_cuda_graph,
        make_l2_flush_fn,
        resolve_l2_flush_bytes,
    )
except ModuleNotFoundError:
    from common import (  # type: ignore[no-redef]
        bench_cuda_graph,
        capture_cuda_graph,
        make_l2_flush_fn,
        resolve_l2_flush_bytes,
    )


_DRY_RUN_FALLBACK_L2_FLUSH_BYTES = 128 << 20
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
_DTYPE_ELEM_BYTES: dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
}


@dataclass(frozen=True)
class BenchCase:
    """One DiT latent patchify/unpatchify benchmark workload."""

    name: str
    mode: str
    batch_size: int
    channels: int
    height: int
    width: int
    dtype: str = "bf16"
    patch_layout: str = "chw_2x2"
    affine_mode: str = "none"
    scale_scalar: float | None = None
    shift_scalar: float | None = None

    def hbm_bytes(self) -> int:
        elem_b = _DTYPE_ELEM_BYTES[self.dtype]
        tensor_b = self.batch_size * self.channels * self.height * self.width * elem_b
        affine_b = 2 * self.channels * 4 if self.affine_mode == "channel" else 0
        return 2 * tensor_b + affine_b


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # FLUX / Z-Image / Qwen-Image 16-ch VAE patchify & unpatchify
    BenchCase(
        "flux_p_b1_c16_64x64_bf16", "patchify", 1, 16, 64, 64, "bf16", "chw_2x2", "none"
    ),
    BenchCase(
        "flux_p_b1_c16_128x128_bf16",
        "patchify",
        1,
        16,
        128,
        128,
        "bf16",
        "chw_2x2",
        "none",
    ),
    BenchCase(
        "flux_u_b1_c16_128x128_scalar",
        "unpatchify",
        1,
        16,
        128,
        128,
        "bf16",
        "chw_2x2",
        "scalar",
        1.0 / 0.3611,
        0.1159,
    ),
    BenchCase(
        "flux_u_b2_c16_128x192_scalar",
        "unpatchify",
        2,
        16,
        128,
        192,
        "bf16",
        "chw_2x2",
        "scalar",
        1.0 / 0.3611,
        0.1159,
    ),
    BenchCase(
        "qwen_u_b1_c16_192x128_chan",
        "unpatchify",
        1,
        16,
        192,
        128,
        "bf16",
        "chw_2x2",
        "channel",
    ),
    BenchCase(
        "qwen_p_b4_c16_128x128_chan",
        "patchify",
        4,
        16,
        128,
        128,
        "bf16",
        "chw_2x2",
        "channel",
    ),
    BenchCase(
        "flux_u_b1_c16_256x256_scalar",
        "unpatchify",
        1,
        16,
        256,
        256,
        "bf16",
        "chw_2x2",
        "scalar",
        1.0 / 0.3611,
        0.1159,
    ),
    # Odd patch count edge shape (15 x 23 patches)
    BenchCase(
        "odd_u_b1_c16_30x46_chan",
        "unpatchify",
        1,
        16,
        30,
        46,
        "bf16",
        "chw_2x2",
        "channel",
    ),
    # SD3 / Flux2 32-ch VAE
    BenchCase(
        "sd3_p_b1_c32_128x128_fp16",
        "patchify",
        1,
        32,
        128,
        128,
        "fp16",
        "chw_2x2",
        "none",
    ),
    BenchCase(
        "flux2_u_b2_c32_128x192_chan",
        "unpatchify",
        2,
        32,
        128,
        192,
        "bf16",
        "chw_2x2",
        "channel",
    ),
    BenchCase(
        "flux2_u_b1_c32_256x256_fp32",
        "unpatchify",
        1,
        32,
        256,
        256,
        "fp32",
        "chw_2x2",
        "scalar",
        1.0 / 0.3611,
        0.1159,
    ),
    # 64-ch latent + alternative hwc_2x2 layout
    BenchCase(
        "dit_p_b1_c64_128x128_bf16",
        "patchify",
        1,
        64,
        128,
        128,
        "bf16",
        "chw_2x2",
        "none",
    ),
    BenchCase(
        "dit_u_b1_c64_128x128_hwc",
        "unpatchify",
        1,
        64,
        128,
        128,
        "bf16",
        "hwc_2x2",
        "channel",
    ),
)


def _unfused_patchify(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    scale: float | int | torch.Tensor | None = None,
    shift: float | int | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Capture-safe unfused eager PyTorch baseline for 2x2 latent patchify."""
    b, c, h, w = x.shape
    hp = h // 2
    wp = w // 2
    target_dtype = (
        out.dtype if out is not None else (x.dtype if out_dtype is None else out_dtype)
    )
    y = x
    if scale is not None or shift is not None:
        yf = y.to(torch.float32)
        if scale is not None:
            s = (
                scale.view(1, c, 1, 1)
                if isinstance(scale, torch.Tensor)
                else float(scale)
            )
            yf = yf * s
        if shift is not None:
            sh = (
                shift.view(1, c, 1, 1)
                if isinstance(shift, torch.Tensor)
                else float(shift)
            )
            yf = yf + sh
        y = yf.to(target_dtype)
    elif target_dtype != x.dtype:
        y = y.to(torch.float32).to(target_dtype)

    if patch_layout == "chw_2x2":
        perm = y.view(b, c, hp, 2, wp, 2).permute(0, 2, 4, 1, 3, 5)
        if out is not None:
            out.view(b, hp, wp, c, 2, 2).copy_(perm)
            return out
        return perm.reshape(b, hp * wp, c * 4).contiguous()
    if patch_layout == "hwc_2x2":
        perm = y.view(b, c, hp, 2, wp, 2).permute(0, 2, 4, 3, 5, 1)
        if out is not None:
            out.view(b, hp, wp, 2, 2, c).copy_(perm)
            return out
        return perm.reshape(b, hp * wp, c * 4).contiguous()
    raise ValueError(f"unsupported patch_layout: {patch_layout!r}")


def _unfused_unpatchify(
    x: torch.Tensor,
    *,
    height: int,
    width: int,
    out: torch.Tensor | None = None,
    scale: float | int | torch.Tensor | None = None,
    shift: float | int | torch.Tensor | None = None,
    patch_layout: str = "chw_2x2",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Capture-safe unfused eager PyTorch baseline for 2x2 latent unpatchify."""
    b, _np, d = x.shape
    c = d // 4
    hp = height // 2
    wp = width // 2
    target_dtype = (
        out.dtype if out is not None else (x.dtype if out_dtype is None else out_dtype)
    )

    if patch_layout == "chw_2x2":
        perm = x.view(b, hp, wp, c, 2, 2).permute(0, 3, 1, 4, 2, 5)
    elif patch_layout == "hwc_2x2":
        perm = x.view(b, hp, wp, 2, 2, c).permute(0, 5, 1, 3, 2, 4)
    else:
        raise ValueError(f"unsupported patch_layout: {patch_layout!r}")

    if scale is None and shift is None and target_dtype == x.dtype:
        if out is not None:
            out.view(b, c, hp, 2, wp, 2).copy_(perm)
            return out
        return perm.reshape(b, c, height, width).contiguous()

    y = perm.reshape(b, c, height, width)
    yf = y.to(torch.float32)
    if scale is not None:
        s = scale.view(1, c, 1, 1) if isinstance(scale, torch.Tensor) else float(scale)
        yf = yf * s
    if shift is not None:
        sh = shift.view(1, c, 1, 1) if isinstance(shift, torch.Tensor) else float(shift)
        yf = yf + sh

    if out is not None:
        out.copy_(yf)
        return out
    return yf.to(target_dtype).contiguous()


def _summarize_us(samples_us: list[float]) -> dict[str, float]:
    ordered = sorted(samples_us)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "median_us": float(statistics.median(ordered)),
        "mean_us": float(statistics.fmean(ordered)),
        "min_us": float(ordered[0]),
        "p95_us": float(ordered[p95_idx]),
        "max_us": float(ordered[-1]),
    }


def _resolve_dry_run_l2_bytes(cold_l2: bool, l2_flush_bytes_arg: int) -> int:
    if not cold_l2:
        return 0
    if l2_flush_bytes_arg > 0:
        return resolve_l2_flush_bytes(l2_flush_bytes_arg)
    return _DRY_RUN_FALLBACK_L2_FLUSH_BYTES


def _write_json_out(path_text: str, payload: dict[str, Any]) -> None:
    out_path = Path(path_text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_dry_run(
    cases: tuple[BenchCase, ...],
    *,
    cold_l2: bool,
    l2_flush_bytes_arg: int,
    fast_math: bool,
    json_out: str | None,
) -> dict[str, Any]:
    """Validate kernel geometry and CPU baselines without any GPU queries."""
    resolved_l2_bytes = _resolve_dry_run_l2_bytes(cold_l2, l2_flush_bytes_arg)
    header = (
        f"{'case':<30} {'mode':<10} {'B':>2} {'C':>3} {'HxW':>9} "
        f"{'dtype':>5} {'layout':<7} {'affine':<7} {'grid_x':>7} {'HBM_KB':>9}"
    )
    print(header)
    print("-" * len(header))

    records: list[dict[str, Any]] = []
    for c in cases:
        dt = _DTYPE_MAP[c.dtype]
        k = FusedLatentPatchifyUnpatchifyKernel(
            channels=c.channels,
            mode=c.mode,
            patch_layout=c.patch_layout,
            in_dtype=dt,
            out_dtype=dt,
            affine_mode=c.affine_mode,
            use_pdl=True,
            fast_math=fast_math,
        )
        hp = c.height // 2
        wp = c.width // 2
        num_wp_tiles = (wp + k.tile_wp - 1) // k.tile_wp
        grid_x = c.batch_size * hp * num_wp_tiles * k.num_c_tiles
        hbm_kb = c.hbm_bytes() / 1024.0
        print(
            f"{c.name:<30} {c.mode:<10} {c.batch_size:>2} {c.channels:>3} "
            f"{f'{c.height}x{c.width}':>9} {c.dtype:>5} {c.patch_layout:<7} "
            f"{c.affine_mode:<7} {grid_x:>7} {hbm_kb:>9.1f} [OK]"
        )
        records.append(
            {
                "name": c.name,
                "mode": c.mode,
                "batch_size": c.batch_size,
                "channels": c.channels,
                "height": c.height,
                "width": c.width,
                "dtype": c.dtype,
                "patch_layout": c.patch_layout,
                "affine_mode": c.affine_mode,
                "grid_x": grid_x,
                "hbm_bytes": c.hbm_bytes(),
                "status": "dry_run_ok",
            }
        )

    # CPU smoke check of both unfused baselines against module references.
    gen = torch.Generator(device="cpu").manual_seed(42)
    x_cpu = torch.randn((2, 16, 14, 22), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    s_cpu = torch.randn((16,), generator=gen, dtype=torch.float32) * 0.5 + 1.0
    b_cpu = torch.randn((16,), generator=gen, dtype=torch.float32) * 0.1
    p_ref = fused_latent_patchify_reference(x_cpu, scale=s_cpu, shift=b_cpu)
    p_unf = _unfused_patchify(x_cpu, scale=s_cpu, shift=b_cpu)
    torch.testing.assert_close(p_unf, p_ref, atol=0.0, rtol=0.0)
    u_ref = fused_latent_unpatchify_reference(
        p_ref, height=14, width=22, scale=1.0 / 0.3611, shift=0.1159
    )
    u_unf = _unfused_unpatchify(
        p_ref, height=14, width=22, scale=1.0 / 0.3611, shift=0.1159
    )
    torch.testing.assert_close(u_unf, u_ref, atol=0.0, rtol=0.0)

    payload: dict[str, Any] = {
        "benchmark": "fused_latent_patchify_unpatchify",
        "dry_run": True,
        "fast_math": fast_math,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2_bytes,
        "cases": records,
    }
    if json_out:
        _write_json_out(json_out, payload)
    return payload


@torch.inference_mode()
def run_gpu_benchmark(
    cases: tuple[BenchCase, ...],
    *,
    warmup: int,
    iters: int,
    cold_l2: bool,
    l2_flush_bytes_arg: int,
    fast_math: bool,
    verify: bool,
    json_out: str | None,
) -> dict[str, Any]:
    """Run SM120 CUDA-Graph latency and bandwidth benchmark."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is required to run GPU benchmarks (pass --dry-run on CPU)"
        )

    device = torch.device("cuda", torch.cuda.current_device())
    resolved_l2_bytes = resolve_l2_flush_bytes(l2_flush_bytes_arg) if cold_l2 else 0
    l2_flush = make_l2_flush_fn(cold_l2, bytes_hint=resolved_l2_bytes)

    header = (
        f"{'case':<30} {'fused_us':>9} {'pdl_us':>8} {'unfus_us':>9} "
        f"{'speedup':>8} {'pdl_spd':>8} {'fused_GB/s':>10}"
    )
    print(
        f"device={device} cold_l2={cold_l2} l2_flush_bytes={resolved_l2_bytes} "
        f"fast_math={fast_math} warmup={warmup} iters={iters}"
    )
    print(header)
    print("-" * len(header))

    records: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        dt = _DTYPE_MAP[c.dtype]
        hp = c.height // 2
        wp = c.width // 2
        gen = torch.Generator(device="cpu").manual_seed(1000 + idx)

        if c.mode == "patchify":
            x = torch.randn(
                (c.batch_size, c.channels, c.height, c.width),
                generator=gen,
                dtype=torch.float32,
            ).to(device=device, dtype=dt)
            out_shape = (c.batch_size, hp * wp, c.channels * 4)
        else:
            x = torch.randn(
                (c.batch_size, hp * wp, c.channels * 4),
                generator=gen,
                dtype=torch.float32,
            ).to(device=device, dtype=dt)
            out_shape = (c.batch_size, c.channels, c.height, c.width)

        out_fused = torch.empty(out_shape, dtype=dt, device=device)
        out_pdl = torch.empty(out_shape, dtype=dt, device=device)
        out_unfused = torch.empty(out_shape, dtype=dt, device=device)

        if c.affine_mode == "channel":
            scale_arg: float | torch.Tensor | None = (
                torch.randn((c.channels,), generator=gen, dtype=torch.float32) * 0.25
                + 1.5
            ).to(device=device)
            shift_arg: float | torch.Tensor | None = (
                torch.randn((c.channels,), generator=gen, dtype=torch.float32) * 0.2
            ).to(device=device)
        elif c.affine_mode == "scalar":
            scale_arg = c.scale_scalar
            shift_arg = c.shift_scalar
        else:
            scale_arg = None
            shift_arg = None

        # Precompile both PDL modes before capture.
        for pdl in (False, True):
            compile_fused_latent_patchify_unpatchify(
                channels=c.channels,
                mode=c.mode,
                patch_layout=c.patch_layout,
                in_dtype=dt,
                out_dtype=dt,
                affine_mode=c.affine_mode,
                use_pdl=pdl,
                fast_math=fast_math,
                device=device,
            )

        if c.mode == "patchify":

            def run_fused(
                _x=x,
                _o=out_fused,
                _s=scale_arg,
                _b=shift_arg,
                _l=c.patch_layout,
            ) -> torch.Tensor:
                return fused_latent_patchify(
                    _x,
                    out=_o,
                    scale=_s,
                    shift=_b,
                    patch_layout=_l,
                    use_pdl=False,
                    fast_math=fast_math,
                )

            def run_pdl(
                _x=x,
                _o=out_pdl,
                _s=scale_arg,
                _b=shift_arg,
                _l=c.patch_layout,
            ) -> torch.Tensor:
                return fused_latent_patchify(
                    _x,
                    out=_o,
                    scale=_s,
                    shift=_b,
                    patch_layout=_l,
                    use_pdl=True,
                    fast_math=fast_math,
                )

            def run_unfused(
                _x=x,
                _o=out_unfused,
                _s=scale_arg,
                _b=shift_arg,
                _l=c.patch_layout,
            ) -> torch.Tensor:
                return _unfused_patchify(
                    _x,
                    out=_o,
                    scale=_s,
                    shift=_b,
                    patch_layout=_l,
                )

        else:

            def run_fused(
                _x=x,
                _o=out_fused,
                _h=c.height,
                _w=c.width,
                _s=scale_arg,
                _b=shift_arg,
                _l=c.patch_layout,
            ) -> torch.Tensor:
                return fused_latent_unpatchify(
                    _x,
                    height=_h,
                    width=_w,
                    out=_o,
                    scale=_s,
                    shift=_b,
                    patch_layout=_l,
                    use_pdl=False,
                    fast_math=fast_math,
                )

            def run_pdl(
                _x=x,
                _o=out_pdl,
                _h=c.height,
                _w=c.width,
                _s=scale_arg,
                _b=shift_arg,
                _l=c.patch_layout,
            ) -> torch.Tensor:
                return fused_latent_unpatchify(
                    _x,
                    height=_h,
                    width=_w,
                    out=_o,
                    scale=_s,
                    shift=_b,
                    patch_layout=_l,
                    use_pdl=True,
                    fast_math=fast_math,
                )

            def run_unfused(
                _x=x,
                _o=out_unfused,
                _h=c.height,
                _w=c.width,
                _s=scale_arg,
                _b=shift_arg,
                _l=c.patch_layout,
            ) -> torch.Tensor:
                return _unfused_unpatchify(
                    _x,
                    height=_h,
                    width=_w,
                    out=_o,
                    scale=_s,
                    shift=_b,
                    patch_layout=_l,
                )

        # Always run at least one correctness/warm launch even when --warmup 0.
        run_fused()
        run_pdl()
        run_unfused()
        torch.cuda.synchronize(device)

        if verify:
            if c.mode == "patchify":
                ref = fused_latent_patchify_reference(
                    x,
                    scale=scale_arg,
                    shift=shift_arg,
                    patch_layout=c.patch_layout,
                )
            else:
                ref = fused_latent_unpatchify_reference(
                    x,
                    height=c.height,
                    width=c.width,
                    scale=scale_arg,
                    shift=shift_arg,
                    patch_layout=c.patch_layout,
                )
            torch.cuda.synchronize(device)
            if c.affine_mode == "none":
                assert torch.equal(out_fused, ref), (
                    f"{c.name}: fused passthrough mismatch"
                )
                assert torch.equal(out_pdl, ref), f"{c.name}: pdl passthrough mismatch"
                assert torch.equal(out_unfused, ref), (
                    f"{c.name}: unfused passthrough mismatch"
                )
            else:
                atol = (
                    0.0 if not fast_math else (1e-2 if dt == torch.bfloat16 else 1e-3)
                )
                rtol = (
                    0.0 if not fast_math else (1e-2 if dt == torch.bfloat16 else 1e-3)
                )
                torch.testing.assert_close(out_fused, ref, atol=atol, rtol=rtol)
                torch.testing.assert_close(out_pdl, ref, atol=atol, rtol=rtol)
                torch.testing.assert_close(out_unfused, ref, atol=0.0, rtol=0.0)

        g_fused = capture_cuda_graph(run_fused, warmup=warmup)
        g_pdl = capture_cuda_graph(run_pdl, warmup=warmup)
        g_unfused = capture_cuda_graph(run_unfused, warmup=warmup)
        try:
            fused_stats = _summarize_us(
                bench_cuda_graph(g_fused, replays=iters, l2_flush=l2_flush)["replay_us"]
            )
            pdl_stats = _summarize_us(
                bench_cuda_graph(g_pdl, replays=iters, l2_flush=l2_flush)["replay_us"]
            )
            unfused_stats = _summarize_us(
                bench_cuda_graph(g_unfused, replays=iters, l2_flush=l2_flush)[
                    "replay_us"
                ]
            )
        finally:
            g_fused.reset()
            g_pdl.reset()
            g_unfused.reset()

        fused_med = fused_stats["median_us"]
        pdl_med = pdl_stats["median_us"]
        unfused_med = unfused_stats["median_us"]
        speedup = unfused_med / fused_med
        pdl_speedup = unfused_med / pdl_med
        eff_gb_s = (c.hbm_bytes() / (fused_med * 1e-6)) / 1e9

        print(
            f"{c.name:<30} {fused_med:>9.2f} {pdl_med:>8.2f} {unfused_med:>9.2f} "
            f"{speedup:>7.2f}x {pdl_speedup:>7.2f}x {eff_gb_s:>10.1f}"
        )
        records.append(
            {
                "name": c.name,
                "mode": c.mode,
                "batch_size": c.batch_size,
                "channels": c.channels,
                "height": c.height,
                "width": c.width,
                "dtype": c.dtype,
                "patch_layout": c.patch_layout,
                "affine_mode": c.affine_mode,
                "hbm_bytes": c.hbm_bytes(),
                "fused": fused_stats,
                "pdl": pdl_stats,
                "unfused": unfused_stats,
                "speedup_vs_unfused": speedup,
                "pdl_speedup_vs_unfused": pdl_speedup,
                "fused_effective_gb_s": eff_gb_s,
            }
        )

    payload: dict[str, Any] = {
        "benchmark": "fused_latent_patchify_unpatchify",
        "dry_run": False,
        "device": str(device),
        "fast_math": fast_math,
        "cold_l2": cold_l2,
        "l2_flush_bytes": resolved_l2_bytes,
        "warmup": warmup,
        "iters": iters,
        "cases": records,
    }
    if json_out:
        _write_json_out(json_out, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry and CPU baselines without CUDA or GPU queries",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--cold-l2",
        action="store_true",
        help="Flush L2 cache before each timed CUDA graph replay",
    )
    parser.add_argument(
        "--l2-flush-bytes",
        type=int,
        default=0,
        help="Explicit L2 flush size in bytes when --cold-l2 is enabled (0 = auto)",
    )
    parser.add_argument(
        "--fast-math",
        action="store_true",
        default=False,
        help="Enable single-instruction FMA affine math (default: False)",
    )
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--filter",
        type=str,
        default="",
        help="Substring filter on benchmark case names",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write benchmark results JSON to this path (creating parent dirs)",
    )
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.iters < 1:
        parser.error("--iters must be positive")
    if args.l2_flush_bytes < 0:
        parser.error("--l2-flush-bytes must be non-negative")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if not cases:
        raise SystemExit(f"No benchmark cases matched --filter={args.filter!r}")
    if args.dry_run:
        run_dry_run(
            cases,
            cold_l2=args.cold_l2,
            l2_flush_bytes_arg=args.l2_flush_bytes,
            fast_math=args.fast_math,
            json_out=args.json_out,
        )
    else:
        run_gpu_benchmark(
            cases,
            warmup=args.warmup,
            iters=args.iters,
            cold_l2=args.cold_l2,
            l2_flush_bytes_arg=args.l2_flush_bytes,
            fast_math=args.fast_math,
            verify=not args.no_verify,
            json_out=args.json_out,
        )


if __name__ == "__main__":
    main()
