# SPDX-License-Identifier: Apache-2.0
"""Benchmark the experimental SM12x fused QK norm, RoPE and FP8 paged append.

Use --dry-run for a CPU reference check, or --cache-mode cold to stream a
separate buffer before each timed CUDA graph replay. Outputs one JSON object.
"""

import argparse
import json
import statistics

import torch

from b12x.attention._fused_qk_norm_rope_fp8_kv_write import (
    fused_qk_norm_rope_fp8_kv_write,
)
from b12x.attention._fused_qk_norm_rope_fp8_kv_write_reference import (
    _rotate,
    fused_qk_norm_rope_fp8_kv_write_reference,
)
from benchmarks.experimental.b12x.common import (
    _FALLBACK_L2_FLUSH_BYTES,
    resolve_l2_flush_bytes,
)


def _unfused_eager_baseline(
    *,
    q,
    k,
    v,
    q_weight,
    k_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    out_q,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    eps=1e-6,
    is_neox=True,
):
    """Graph-capturable unfused Torch baseline for valid in-bounds slots."""
    cos, sin = cos_sin_cache.index_select(0, positions).unsqueeze(1).chunk(2, dim=-1)
    out_q.copy_(_rotate(q, q_weight, cos, sin, eps, is_neox).to(q.dtype))
    keys = _rotate(k, k_weight, cos, sin, eps, is_neox)
    for x, cache, scale in (
        (keys, k_cache, k_scale),
        (v.float(), v_cache, v_scale),
    ):
        if scale.ndim == 3:
            peak = x.abs().amax(dim=-1).clamp_min(1e-6)
            divisor = peak / peak.new_tensor(448.0)
            scale.view(-1, scale.shape[-1]).index_copy_(0, slot_mapping, divisor)
        else:
            divisor = scale
        payload = (
            (x / divisor.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        cache.view(torch.uint8).view(-1, cache.shape[-2], cache.shape[-1]).index_copy_(
            0, slot_mapping, payload.view(torch.uint8)
        )
    return out_q


def _inputs(args, device):
    m, hq, hk = args.tokens, args.q_heads, args.kv_heads
    d, size = args.head_dim, args.page_size
    pages = (m + size - 1) // size
    packed = torch.randn((m, hq + 2 * hk, d), device=device, dtype=torch.bfloat16)
    q, k, v = packed.split((hq, hk, hk), dim=1)
    theta = torch.randn((m, d // 2), device=device)
    cache = torch.zeros((pages, size, hk, d), dtype=torch.float8_e4m3fn, device=device)
    if args.scale_mode == "dynamic":
        scale = torch.zeros((pages, size, hk), device=device)
    else:
        scale = torch.full(
            (hk if args.scale_mode == "head" else 1,), 0.01, device=device
        )
    return dict(
        q=q,
        k=k,
        v=v,
        q_weight=torch.randn(d, device=device),
        k_weight=torch.randn(d, device=device),
        cos_sin_cache=torch.cat((theta.cos(), theta.sin()), dim=1),
        positions=torch.arange(m, device=device),
        slot_mapping=torch.randperm(pages * size, device=device)[:m],
        out_q=torch.empty_like(q),
        k_cache=cache,
        v_cache=cache.clone(),
        k_scale=scale,
        v_scale=scale.clone(),
        is_neox=not args.interleaved,
    )


def _time(run, flush_bytes, warmup, iters):
    flush = (
        torch.zeros(flush_bytes, dtype=torch.uint8, device="cuda")
        if flush_bytes
        else None
    )
    kernel_graph = torch.cuda.CUDAGraph()
    flush_graph = torch.cuda.CUDAGraph() if flush is not None else None
    try:
        with torch.cuda.graph(kernel_graph):
            run()
        if flush_graph is not None:
            with torch.cuda.graph(flush_graph):
                flush.add_(1)
        pairs = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(iters)
        ]
        for _ in range(warmup):
            if flush_graph is not None:
                flush_graph.replay()
            kernel_graph.replay()
        for start, end in pairs:
            if flush_graph is not None:
                flush_graph.replay()
            start.record()
            kernel_graph.replay()
            end.record()
        pairs[-1][1].synchronize()
        return statistics.median(start.elapsed_time(end) * 1000 for start, end in pairs)
    finally:
        kernel_graph.reset()
        if flush_graph is not None:
            flush_graph.reset()


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--page-size", type=int, choices=(16, 64), default=16)
    parser.add_argument("--interleaved", action="store_true")
    parser.add_argument("--use-pdl", action="store_true")
    parser.add_argument(
        "--scale-mode", choices=("static", "head", "dynamic"), default="static"
    )
    parser.add_argument("--cache-mode", choices=("warm", "cold"), default="warm")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args(argv)
    if min(args.q_heads, args.kv_heads, args.tokens, args.iters, args.warmup) <= 0:
        parser.error("counts must be positive")
    if args.q_heads % args.kv_heads or args.q_heads + args.kv_heads > 4 * 65535:
        parser.error("invalid grouped query head counts")
    torch.manual_seed(42)
    device = "cpu" if args.dry_run else "cuda"
    inputs = _inputs(args, device)
    if args.cache_mode == "cold":
        flush_bytes = (
            _FALLBACK_L2_FLUSH_BYTES if args.dry_run else resolve_l2_flush_bytes(0)
        )
    else:
        flush_bytes = 0
    result = dict(vars(args), flush_bytes=flush_bytes)
    outputs = ("out_q", "k_cache", "v_cache", "k_scale", "v_scale")
    expected = inputs | {key: inputs[key].clone() for key in outputs}
    fused_qk_norm_rope_fp8_kv_write_reference(**expected)
    eager_inputs = inputs | {key: inputs[key].clone() for key in outputs}
    _unfused_eager_baseline(**eager_inputs)
    for name in outputs:
        if not torch.isfinite(expected[name].float()).all():
            raise ValueError(f"nonfinite reference {name}")
        torch.testing.assert_close(
            eager_inputs[name].float(), expected[name].float(), rtol=0, atol=0
        )
    if not args.dry_run:

        def run_fused():
            fused_qk_norm_rope_fp8_kv_write(**inputs, use_pdl=args.use_pdl)

        def run_eager():
            _unfused_eager_baseline(**eager_inputs)

        run_fused()
        for name in outputs:
            rtol, atol = {
                "out_q": (0.008, 2e-5),
                "k_cache": (0.125, 2**-9),
                "k_scale": (2e-6, 0),
            }.get(name, (0, 0))
            torch.testing.assert_close(
                inputs[name].float(), expected[name].float(), rtol=rtol, atol=atol
            )
        fused_us = _time(run_fused, flush_bytes, args.warmup, args.iters)
        eager_us = _time(run_eager, flush_bytes, args.warmup, args.iters)
        result["gpu"] = torch.cuda.get_device_name()
        result["median_us"] = fused_us
        result["fused_median_us"] = fused_us
        result["eager_median_us"] = eager_us
        result["speedup_x"] = eager_us / fused_us
    print(json.dumps(result, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
