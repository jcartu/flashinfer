# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark: 1-launch fused QK-RMSNorm + RoPE + NVFP4 paged KV write
vs production multi-kernel FlashInfer stack (``flashinfer.norm.rmsnorm`` +
``flashinfer.rope.apply_rope_with_cos_sin_cache_inplace`` + ``b12x``
``paged_kv_write``), ``paged_kv_write`` alone, and eager unfused PyTorch
baselines (decode B=1..64 and speculative W=1..16).

Usage:
  python benchmarks/experimental/b12x/bench_fused_rope_nvfp4_kv_write.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_rope_nvfp4_kv_write.py --iters 100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from b12x.attention.fused_rope_nvfp4_kv import (
    FusedQkNormRopeNvfp4KvWriteKernel,
    _get_e2m1_lut,
    compile_fused_rope_nvfp4_kv_write,
    dequantize_nvfp4_paged_kv,
    fused_qk_norm_rope_nvfp4_kv_write,
    fused_qk_norm_rope_nvfp4_kv_write_reference,
    make_rope_inv_freq,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    page_size: int
    rope_interleaved: bool = False
    scaling_type: str = "none"
    factor: float = 1.0

    def fused_hbm_bytes(self) -> int:
        """Analytical minimum HBM traffic for 1-launch fused QK-Norm+RoPE+NVFP4-KV-write."""
        t, hq, hkv, d = self.tokens, self.num_q_heads, self.num_kv_heads, self.head_dim
        read_bytes = (
            t * (hq + 2 * hkv) * d * 2 + t * 16 + 2 * d * 2 + (self.rope_dim // 2) * 4
        )
        write_bytes = t * hq * d * 2 + t * 2 * hkv * (d // 2 + d // 16)
        return read_bytes + write_bytes

    def analytical_4stage_hbm_bytes(self) -> int:
        """Analytical HBM traffic for an idealized 4-kernel unfused pipeline
        (qk_norm -> rope -> quant_nvfp4 -> paged_write)."""
        t, hq, hkv, d = self.tokens, self.num_q_heads, self.num_kv_heads, self.head_dim
        s1 = 2 * t * (hq + hkv) * d * 2
        s2 = 2 * t * (hq + hkv) * d * 2
        kv_packed = t * 2 * hkv * (d // 2 + d // 16)
        s3 = t * 2 * hkv * d * 2 + kv_packed
        s4 = 2 * kv_packed + t * 8
        return s1 + s2 + s3 + s4


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # Decode B=1..64, D=128, P=64/128 (Llama-3 / Qwen-3 geometry)
    BenchCase("dec_b1_d128_p64", 1, 32, 8, 128, 128, 64),
    BenchCase("dec_b4_d128_p64", 4, 32, 8, 128, 128, 64),
    BenchCase("dec_b16_d128_p64", 16, 32, 8, 128, 128, 64),
    BenchCase("dec_b64_d128_p64", 64, 32, 8, 128, 128, 64),
    # Speculative verify B*W (W=4, 8, 16), D=128, P=128, YaRN/NTK
    BenchCase("spec_b4w4_d128_p128_yarn", 16, 32, 8, 128, 128, 128, False, "yarn", 4.0),
    BenchCase("spec_b4w8_d128_p128_yarn", 32, 32, 8, 128, 128, 128, False, "yarn", 4.0),
    BenchCase("spec_b8w16_d128_p128_ilv", 128, 32, 8, 128, 128, 128, True, "ntk", 4.0),
    # Decode & speculative verify D=256, P=64/128 (Gemma-3/4 / Qwen-3.5 geometry)
    BenchCase("dec_b1_d256_p64", 1, 32, 8, 256, 256, 64),
    BenchCase("dec_b16_d256_p64", 16, 32, 8, 256, 256, 64),
    BenchCase("dec_b64_d256_p128", 64, 32, 8, 256, 256, 128),
    BenchCase("spec_b8w8_d256_p128_yarn", 64, 32, 8, 256, 192, 128, False, "yarn", 4.0),
    BenchCase("spec_b16w16_d256_p128", 256, 32, 8, 256, 256, 128),
)


def _eager_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    ).to(torch.bfloat16)


def _eager_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mscale: float,
    rope_dim: int,
    interleaved: bool,
) -> torch.Tensor:
    xf = x.float()
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = (mscale * torch.cos(angles))[:, None, :]
    sin = (mscale * torch.sin(angles))[:, None, :]
    xr = xf[..., :rope_dim]
    xp = xf[..., rope_dim:]
    if interleaved:
        x0, x1 = xr[..., 0::2], xr[..., 1::2]
        yr = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).reshape_as(
            xr
        )
    else:
        half = rope_dim // 2
        x0, x1 = xr[..., :half], xr[..., half:]
        yr = torch.cat((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1)
    out = torch.cat((yr, xp), dim=-1) if rope_dim < xf.shape[-1] else yr
    return out.to(torch.bfloat16)


def _time_cuda_graph(
    fn, *, warmup: int, iters: int, repeats_per_graph: int, device: torch.device
) -> float:
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g, stream=stream):
            for _ in range(repeats_per_graph):
                fn()
        stream.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            start.record(stream)
            for _ in range(iters):
                g.replay()
            end.record(stream)
        stream.synchronize()
        total_ms = start.elapsed_time(end)
        return (total_ms * 1000.0) / float(iters * repeats_per_graph)
    finally:
        g.reset()


def run_dry_run(cases: tuple[BenchCase, ...]) -> None:
    _ensure_flashinfer_jit_data_dirs()
    header = (
        f"{'case':<28} {'T':>4} {'Hq':>3} {'Hkv':>3} {'D':>4} {'P':>4} "
        f"{'grid_y':>6} {'fused_KB':>9} {'4stg_KB':>9} {'bw_red':>7}"
    )
    print(header)
    print("-" * len(header))
    for c in cases:
        k = FusedQkNormRopeNvfp4KvWriteKernel(
            num_q_heads=c.num_q_heads,
            num_kv_heads=c.num_kv_heads,
            head_dim=c.head_dim,
            rope_dim=c.rope_dim,
            page_size=c.page_size,
            rope_interleaved=c.rope_interleaved,
            use_pdl=True,
        )
        inv_freq, mscale = make_rope_inv_freq(
            c.rope_dim,
            base=500000.0 if c.scaling_type == "none" else 10000.0,
            scaling_type=c.scaling_type,
            factor=c.factor,
        )
        assert inv_freq.shape == (c.rope_dim // 2,) and mscale > 0.0
        fb = c.fused_hbm_bytes()
        ub = c.analytical_4stage_hbm_bytes()
        print(
            f"{c.name:<28} {c.tokens:>4} {c.num_q_heads:>3} {c.num_kv_heads:>3} "
            f"{c.head_dim:>4} {c.page_size:>4} {k.grid_y:>6} "
            f"{fb / 1024.0:>9.1f} {ub / 1024.0:>9.1f} {ub / fb:>6.2f}x [OK]"
        )


def _ensure_flashinfer_jit_data_dirs() -> None:
    """Resolve flashinfer.jit.env data paths when run from a bare git worktree."""
    import pathlib
    import site
    import sys

    from flashinfer.jit import env as jit_env

    if jit_env.FLASHINFER_CSRC_DIR.exists() and jit_env.FLASHINFER_INCLUDE_DIR.exists():
        return
    data_root: pathlib.Path | None = None
    for sp in [*site.getsitepackages(), *sys.path]:
        if not sp:
            continue
        cand = pathlib.Path(sp) / "flashinfer" / "data"
        if (cand / "csrc").exists() and (cand / "include").exists():
            data_root = cand
            break
    repo_root = pathlib.Path(jit_env.__file__).resolve().parents[2]
    if (repo_root / "csrc").exists():
        jit_env.FLASHINFER_CSRC_DIR = repo_root / "csrc"
    elif data_root is not None:
        jit_env.FLASHINFER_CSRC_DIR = data_root / "csrc"
    if (repo_root / "include").exists():
        jit_env.FLASHINFER_INCLUDE_DIR = repo_root / "include"
    elif data_root is not None:
        jit_env.FLASHINFER_INCLUDE_DIR = data_root / "include"
    if data_root is not None:
        jit_env.FLASHINFER_DATA = data_root
        if (data_root / "cutlass" / "include").exists():
            jit_env.CUTLASS_INCLUDE_DIRS = [
                data_root / "cutlass" / "include",
                data_root / "cutlass" / "tools" / "util" / "include",
            ]
        if (data_root / "spdlog" / "include").exists():
            jit_env.SPDLOG_INCLUDE_DIR = data_root / "spdlog" / "include"
        if (data_root / "cccl" / "cub").exists():
            jit_env.CCCL_INCLUDE_DIRS = [
                data_root / "cccl" / "cub",
                data_root / "cccl" / "libcudacxx" / "include",
                data_root / "cccl" / "thrust",
            ]


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...], *, warmup: int, iters: int, verify: bool
) -> None:
    _ensure_flashinfer_jit_data_dirs()
    from b12x.attention import paged_kv_write
    from b12x.preparation import PreparationSession, PreparedCall
    from flashinfer.norm import rmsnorm as fi_rmsnorm
    from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace

    device = torch.device("cuda", torch.cuda.current_device())
    _get_e2m1_lut(device)
    print(
        "Note: prod_us = flashinfer.norm.rmsnorm (Q, K) + "
        "flashinfer.rope.apply_rope_with_cos_sin_cache_inplace + b12x paged_kv_write; "
        "kvw_us = paged_kv_write alone; ekv_us = eager PyTorch QK-norm/RoPE + paged_kv_write."
    )
    header = (
        f"{'case':<28} {'fused_us':>9} {'pdl_us':>8} {'prod_us':>8} {'vs_prod':>7} "
        f"{'kvw_us':>8} {'ekv_us':>8} {'vs_ekv':>7} {'fused_GB/s':>10}"
    )
    print(header)
    print("-" * len(header))
    for c in cases:
        torch.manual_seed(123 + c.tokens + c.head_dim)
        pages = max(4, (c.tokens + c.page_size - 1) // c.page_size + 1)
        q = torch.randn(
            (c.tokens, c.num_q_heads, c.head_dim), dtype=torch.bfloat16, device=device
        )
        k = torch.randn(
            (c.tokens, c.num_kv_heads, c.head_dim), dtype=torch.bfloat16, device=device
        )
        v = torch.randn(
            (c.tokens, c.num_kv_heads, c.head_dim), dtype=torch.bfloat16, device=device
        )
        q_out = torch.empty_like(q)
        kc = torch.zeros(
            (pages, c.page_size, c.num_kv_heads, c.head_dim // 2),
            dtype=torch.uint8,
            device=device,
        )
        ks = torch.zeros(
            (pages, c.page_size, c.num_kv_heads, c.head_dim // 16),
            dtype=torch.uint8,
            device=device,
        )
        vc = torch.zeros(
            (pages, c.page_size, c.num_kv_heads, c.head_dim // 2),
            dtype=torch.uint8,
            device=device,
        )
        vs = torch.zeros(
            (pages, c.page_size, c.num_kv_heads, c.head_dim // 16),
            dtype=torch.uint8,
            device=device,
        )
        slot_mapping = torch.arange(c.tokens, dtype=torch.int64, device=device)
        positions = torch.arange(c.tokens, dtype=torch.int64, device=device) + 4096
        inv_freq, mscale = make_rope_inv_freq(
            c.rope_dim,
            base=500000.0 if c.scaling_type == "none" else 10000.0,
            scaling_type=c.scaling_type,
            factor=c.factor,
            device=device,
        )
        qw = torch.randn((c.head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
        kw = torch.randn((c.head_dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
        # Pre-allocate production multi-kernel baseline buffers & cos/sin cache outside timed loop.
        kn_prod = torch.empty_like(k)
        q_2d = q.reshape(-1, c.head_dim)
        q_out_2d = q_out.reshape(-1, c.head_dim)
        k_2d = k.reshape(-1, c.head_dim)
        kn_prod_2d = kn_prod.reshape(-1, c.head_dim)
        q_out_rope = q_out.view(c.tokens, c.num_q_heads * c.head_dim)
        kn_prod_rope = kn_prod.view(c.tokens, c.num_kv_heads * c.head_dim)
        pos_table = torch.arange(4096 + c.tokens, dtype=torch.float32, device=device)
        angles_table = pos_table[:, None] * inv_freq[None, :]
        cos_sin_cache = torch.cat(
            (mscale * torch.cos(angles_table), mscale * torch.sin(angles_table)),
            dim=-1,
        ).contiguous()

        # Pre-compile both fused variants + production paged_kv_write baseline.
        for pdl in (False, True):
            compile_fused_rope_nvfp4_kv_write(
                num_q_heads=c.num_q_heads,
                num_kv_heads=c.num_kv_heads,
                head_dim=c.head_dim,
                rope_dim=c.rope_dim,
                page_size=c.page_size,
                rope_interleaved=c.rope_interleaved,
                has_qk_norm=True,
                norm_weight_bf16=True,
                use_pdl=pdl,
                device=device,
            )
        kv_plan = paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=c.num_kv_heads,
                head_dim_k=c.head_dim,
                head_dim_v=c.head_dim,
                page_size=c.page_size,
                kv_dtype="nvfp4_4o6k",
            )
        )
        with PreparationSession(device=device, autotune=False) as session:
            session.prepare(
                (
                    kv_plan.request(
                        name="kv_write",
                        prepare_call=lambda state: PreparedCall(run=lambda: None),
                    ),
                )
            )

        if verify:
            q_ref = torch.empty_like(q_out)
            kc_ref, ks_ref, vc_ref, vs_ref = (
                torch.zeros_like(kc),
                torch.zeros_like(ks),
                torch.zeros_like(vc),
                torch.zeros_like(vs),
            )
            fused_qk_norm_rope_nvfp4_kv_write(
                query=q,
                key=k,
                value=v,
                q_out=q_out,
                k_cache=kc,
                k_scales=ks,
                v_cache=vc,
                v_scales=vs,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=qw,
                k_norm_weight=kw,
                eps=1e-6,
                mscale=mscale,
                rope_interleaved=c.rope_interleaved,
            )
            fused_qk_norm_rope_nvfp4_kv_write_reference(
                query=q,
                key=k,
                value=v,
                q_out=q_ref,
                k_cache=kc_ref,
                k_scales=ks_ref,
                v_cache=vc_ref,
                v_scales=vs_ref,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=qw,
                k_norm_weight=kw,
                eps=1e-6,
                mscale=mscale,
                rope_interleaved=c.rope_interleaved,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(vc, vc_ref) and torch.equal(vs, vs_ref)
            k_dq = dequantize_nvfp4_paged_kv(kc, ks).float()
            k_dq_ref = dequantize_nvfp4_paged_kv(kc_ref, ks_ref).float()
            cos_k = float(
                torch.dot(k_dq.reshape(-1), k_dq_ref.reshape(-1)).item()
                / (k_dq.norm().item() * k_dq_ref.norm().item() + 1e-12)
            )
            ref_rms = float(k_dq_ref.pow(2).mean().sqrt().item())
            rms_err = float((k_dq - k_dq_ref).pow(2).mean().sqrt().item())
            assert cos_k >= 0.9999 and rms_err <= max(0.02 * ref_rms, 1e-3), (
                f"{c.name}: K parity failed (cos={cos_k:.6f}, rms_err={rms_err:.5f})"
            )

        repeats = 10 if c.tokens <= 64 else 4

        def _run_fused(pdl: bool) -> None:
            fused_qk_norm_rope_nvfp4_kv_write(
                query=q,
                key=k,
                value=v,
                q_out=q_out,
                k_cache=kc,
                k_scales=ks,
                v_cache=vc,
                v_scales=vs,
                slot_mapping=slot_mapping,
                positions=positions,
                inv_freq=inv_freq,
                q_norm_weight=qw,
                k_norm_weight=kw,
                eps=1e-6,
                mscale=mscale,
                rope_interleaved=c.rope_interleaved,
                use_pdl=pdl,
            )

        def _run_prod_stack() -> None:
            """Production multi-kernel baseline: flashinfer rmsnorm + RoPE + b12x paged_kv_write."""
            fi_rmsnorm(q_2d, qw, eps=1e-6, out=q_out_2d)
            fi_rmsnorm(k_2d, kw, eps=1e-6, out=kn_prod_2d)
            apply_rope_with_cos_sin_cache_inplace(
                positions,
                q_out_rope,
                kn_prod_rope,
                head_size=c.head_dim,
                cos_sin_cache=cos_sin_cache,
                is_neox=not c.rope_interleaved,
            )
            paged_kv_write.run(
                kv_plan,
                key=kn_prod,
                value=v,
                k_cache=kc,
                v_cache=vc,
                slot_mapping=slot_mapping,
                k_scales=ks,
                v_scales=vs,
            )

        if verify:
            _run_prod_stack()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
            k_dq_prod = dequantize_nvfp4_paged_kv(kc, ks).float()
            cos_prod = float(
                torch.dot(k_dq_prod.reshape(-1), k_dq_ref.reshape(-1)).item()
                / (k_dq_prod.norm().item() * k_dq_ref.norm().item() + 1e-12)
            )
            assert cos_prod >= 0.999, (
                f"{c.name}: production stack K parity failed (cos={cos_prod:.6f})"
            )

        def _run_kv_write_only() -> None:
            """Production b12x.attention.paged_kv_write alone (1 kernel, no QK-norm/RoPE)."""
            paged_kv_write.run(
                kv_plan,
                key=k,
                value=v,
                k_cache=kc,
                v_cache=vc,
                slot_mapping=slot_mapping,
                k_scales=ks,
                v_scales=vs,
            )

        def _run_eager_plus_kv_write() -> None:
            """Eager PyTorch QK-norm + RoPE followed by production paged_kv_write."""
            qn = _eager_rmsnorm(q, qw, 1e-6)
            kn = _eager_rmsnorm(k, kw, 1e-6)
            qr = _eager_rope(
                qn, positions, inv_freq, mscale, c.rope_dim, c.rope_interleaved
            )
            kr = _eager_rope(
                kn, positions, inv_freq, mscale, c.rope_dim, c.rope_interleaved
            )
            q_out.copy_(qr)
            paged_kv_write.run(
                kv_plan,
                key=kr,
                value=v,
                k_cache=kc,
                v_cache=vc,
                slot_mapping=slot_mapping,
                k_scales=ks,
                v_scales=vs,
            )

        fused_us = _time_cuda_graph(
            lambda: _run_fused(False),
            warmup=warmup,
            iters=iters,
            repeats_per_graph=repeats,
            device=device,
        )
        pdl_us = _time_cuda_graph(
            lambda: _run_fused(True),
            warmup=warmup,
            iters=iters,
            repeats_per_graph=repeats,
            device=device,
        )
        prod_us = _time_cuda_graph(
            _run_prod_stack,
            warmup=warmup,
            iters=iters,
            repeats_per_graph=repeats,
            device=device,
        )
        kvw_us = _time_cuda_graph(
            _run_kv_write_only,
            warmup=warmup,
            iters=iters,
            repeats_per_graph=repeats,
            device=device,
        )
        ekv_us = _time_cuda_graph(
            _run_eager_plus_kv_write,
            warmup=warmup,
            iters=iters,
            repeats_per_graph=repeats,
            device=device,
        )
        eff_gb_s = (c.fused_hbm_bytes() / (fused_us * 1e-6)) / 1e9
        print(
            f"{c.name:<28} {fused_us:>9.2f} {pdl_us:>8.2f} {prod_us:>8.2f} "
            f"{prod_us / fused_us:>6.2f}x {kvw_us:>8.2f} {ekv_us:>8.2f} "
            f"{ekv_us / fused_us:>6.2f}x {eff_gb_s:>10.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate geometry on CPU without CUDA"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument(
        "--filter", type=str, default="", help="Substring filter on case name"
    )
    args = parser.parse_args()

    cases = tuple(c for c in DEFAULT_CASES if not args.filter or args.filter in c.name)
    if args.dry_run:
        run_dry_run(cases)
    else:
        run_gpu_benchmark(
            cases, warmup=args.warmup, iters=args.iters, verify=not args.no_verify
        )


if __name__ == "__main__":
    main()
