# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare a fused paged append with four PyTorch-wrapped Triton kernels.

The baseline materializes normalized Q/K, rotated K and quantized K/V before
scatter. Both arms use preallocated buffers, physical slots and linear scales.
The independent eager PyTorch oracle runs outside capture and timing.

    python benchmarks/experimental/b12x/bench_fused_qk_norm_rope_nvfp4_kv_write.py --dry-run --cache-mode cold
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import triton
import triton.language as tl

from b12x.attention._fused_qk_norm_rope_nvfp4_kv_write import (
    fused_qk_norm_rope_nvfp4_kv_write,
    is_supported,
)
from b12x.attention._fused_qk_norm_rope_nvfp4_kv_write_reference import (
    fused_qk_norm_rope_nvfp4_kv_write_reference,
)


@triton.jit
def _norm(Q, K, QW, KW, Norm, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = row % (HQ + HK)
    token = row // (HQ + HK)
    cols = tl.arange(0, D)
    if head < HQ:
        x = tl.load(Q + (token * HQ + head) * D + cols).to(tl.float32)
        w = tl.load(QW + cols).to(tl.float32)
    else:
        x = tl.load(K + (token * HK + head - HQ) * D + cols).to(tl.float32)
        w = tl.load(KW + cols).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / D + 1e-6) * w
    tl.store(Norm + row * D + cols, y)


@triton.jit
def _rope(
    Norm, CS, Pos, QOut, RotK, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    head = row % (HQ + HK)
    token = row // (HQ + HK)
    cols = tl.arange(0, D // 2)
    base = tl.load(Pos + token) * D
    c = tl.load(CS + base + cols)
    s = tl.load(CS + base + cols + D // 2)
    a = tl.load(Norm + row * D + cols)
    b = tl.load(Norm + row * D + cols + D // 2)
    if head < HQ:
        dst = QOut + (token * HQ + head) * D
    else:
        dst = RotK + (token * HK + head - HQ) * D
    tl.store(dst + cols, a * c - b * s)
    tl.store(dst + cols + D // 2, b * c + a * s)


@triton.jit
def _quantize(RotK, V, Packed, Scales, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row % 2 == 0:
        src = RotK + (row // 2) * D
    else:
        src = V + (row // 2) * D
    x = tl.load(src + tl.arange(0, D)).to(tl.float32)
    blocks = tl.reshape(x, (D // 16, 16))
    amax = tl.max(tl.abs(blocks), 1)
    sf = tl.minimum(448.0, tl.div_rn(amax, 6.0))
    sf = tl.where(amax > 0.0, tl.maximum(sf, 0.001953125), 0.0).to(tl.float8e4nv)
    tl.store(
        Scales + row * (D // 16) + tl.arange(0, D // 16), sf.to(tl.uint8, bitcast=True)
    )
    divisor = tl.where(amax > 0, sf.to(tl.float32), 1.0)
    z = tl.div_rn(blocks, tl.broadcast_to(divisor[:, None], D // 16, 16))
    even, odd = tl.split(tl.reshape(z, (D // 2, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; cvt.u32.u8 $0, q; }",
        constraints="=r,f,f",
        args=(even, odd),
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    tl.store(Packed + row * (D // 2) + tl.arange(0, D // 2), packed)


@triton.jit
def _scatter(Packed, Scales, Slots, KC, VC, KS, VS, HK: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row // HK)
    dst = slot * HK + row % HK
    data = tl.arange(0, D // 2)
    groups = tl.arange(0, D // 16)
    tl.store(KC + dst * (D // 2) + data, tl.load(Packed + row * D + data))
    tl.store(VC + dst * (D // 2) + data, tl.load(Packed + row * D + D // 2 + data))
    tl.store(KS + dst * (D // 16) + groups, tl.load(Scales + row * (D // 8) + groups))
    tl.store(
        VS + dst * (D // 16) + groups,
        tl.load(Scales + row * (D // 8) + D // 16 + groups),
    )


def _unfused(args):
    q, k, v = args["q"], args["k"], args["v"]
    m, hq, d = q.shape
    hk = k.shape[1]
    norm = q.new_empty((m, hq + hk, d), dtype=torch.float32)
    rot_k = torch.empty_like(k)
    packed = k.new_empty((m, hk, 2, d // 2), dtype=torch.uint8)
    sf = k.new_empty((m, hk, 2, d // 16), dtype=torch.uint8)
    qk_grid = (m * (hq + hk),)
    kv_grid = (m * hk,)

    def run():
        torch.library.wrap_triton(_norm)[qk_grid](
            q,
            k,
            args["q_weight"],
            args["k_weight"],
            norm,
            hq,
            hk,
            d,
            num_warps=1,
        )
        torch.library.wrap_triton(_rope)[qk_grid](
            norm,
            args["cos_sin_cache"],
            args["positions"],
            args["q_out"],
            rot_k,
            hq,
            hk,
            d,
            num_warps=1,
        )
        torch.library.wrap_triton(_quantize)[(2 * m * hk,)](
            rot_k, v, packed, sf, d, num_warps=1
        )
        torch.library.wrap_triton(_scatter)[kv_grid](
            packed,
            sf,
            args["slot_mapping"],
            args["k_cache"],
            args["v_cache"],
            args["k_scales"],
            args["v_scales"],
            hk,
            d,
            num_warps=1,
        )

    return run


def _inputs(args, device):
    m, hq, hk = args.num_tokens, args.num_q_heads, args.num_kv_heads
    d, p = args.head_dim, args.page_size
    pages = (m + p - 1) // p
    rng = torch.Generator(device=device).manual_seed(42)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=rng)

    q = rand(m, hq, d)
    angles = torch.randn((m, d // 2), device=device, generator=rng)
    cache = torch.zeros((pages, p, hk, d // 2), dtype=torch.uint8, device=device)
    scales = torch.zeros((pages, p, hk, d // 16), dtype=torch.uint8, device=device)
    return dict(
        q=q,
        k=rand(m, hk, d),
        v=rand(m, hk, d),
        q_weight=rand(d),
        k_weight=rand(d),
        cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        positions=torch.arange(m, device=device),
        slot_mapping=torch.randperm(pages * p, device=device, generator=rng)[:m],
        q_out=torch.empty_like(q),
        k_cache=cache,
        v_cache=torch.zeros_like(cache),
        k_scales=scales,
        v_scales=torch.zeros_like(scales),
    )


def _canonical(x):
    lo, hi = x & 15, x >> 4
    return lo.masked_fill(lo == 8, 0) | (hi.masked_fill(hi == 8, 0) << 4)


def _check(actual, expected):
    torch.testing.assert_close(actual["q_out"], expected["q_out"], rtol=8e-3, atol=2e-3)
    for name in ("k_scales", "v_scales"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    for name in ("k_cache", "v_cache"):
        torch.testing.assert_close(
            _canonical(actual[name]), _canonical(expected[name]), rtol=0, atol=0
        )


def _median_us(run, flush, warmup, iters):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    kernel_graph = torch.cuda.CUDAGraph()
    flush_graph = torch.cuda.CUDAGraph() if flush is not None else None
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    try:
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                run()
            if flush_graph is not None:
                flush.add_(1.0)
                with torch.cuda.graph(flush_graph, stream=stream):
                    flush.add_(1.0)
                flush_graph.replay()
            with torch.cuda.graph(kernel_graph, stream=stream):
                run()
            kernel_graph.replay()
            for start, end in events:
                if flush_graph is not None:
                    flush_graph.replay()
                start.record(stream)
                kernel_graph.replay()
                end.record(stream)
        stream.synchronize()
        return statistics.median(
            start.elapsed_time(end) * 1000 for start, end in events
        )
    finally:
        kernel_graph.reset()
        if flush_graph is not None:
            flush_graph.reset()


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cache-mode", choices=("cold", "warm"), default="warm")
    parser.add_argument("--num-tokens", type=int, default=16)
    parser.add_argument("--num-q-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--page-size", type=int, choices=(16, 64), default=16)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--use-pdl", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args(argv)
    if (
        min(
            args.num_tokens,
            args.num_q_heads,
            args.num_kv_heads,
            args.iters,
            args.warmup,
        )
        <= 0
        or args.num_q_heads % args.num_kv_heads
    ):
        parser.error(
            "positive extents, integral GQA and positive iteration counts required"
        )
    flush_bytes = 128 << 20 if args.cache_mode == "cold" else 0
    report = dict(vars(args), flush_bytes=flush_bytes)
    device = torch.device("cpu" if args.dry_run else "cuda")
    if not args.dry_run and not is_supported(device):
        parser.error("requires SM120 or SM121")
    tensors = _inputs(args, device)
    expected = tensors | {
        name: tensors[name].clone()
        for name in ("q_out", "k_cache", "v_cache", "k_scales", "v_scales")
    }
    fused_qk_norm_rope_nvfp4_kv_write_reference(**expected)
    if not args.dry_run:
        flush = torch.zeros(flush_bytes // 4, device=device) if flush_bytes else None
        report["gpu"] = torch.cuda.get_device_name(device)

        def fused():
            fused_qk_norm_rope_nvfp4_kv_write(**tensors, use_pdl=args.use_pdl)

        for arm, run in (
            ("fused", fused),
            ("pytorch_triton_4_kernel", _unfused(tensors)),
        ):
            for name in ("q_out", "k_cache", "v_cache", "k_scales", "v_scales"):
                tensors[name].zero_()
            run()
            _check(tensors, expected)
            report[arm + "_median_us"] = _median_us(run, flush, args.warmup, args.iters)
            _check(tensors, expected)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
