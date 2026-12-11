# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 benchmark: 1-launch fused MoE router + histogram + prefix-sum + permute
vs in-repo b12x.moe._shared.routing.route_topk (+ permute tail on overlapping
softmax/sigmoid modes) and unfused eager PyTorch router + topk + histogram +
cumsum + argsort/scatter across DeepSeek-V4.1, Qwen4, Kimi-3.1, and MiniMax-M3.

Usage:
  python benchmarks/experimental/b12x/bench_fused_router_permute.py --dry-run
  python benchmarks/experimental/b12x/bench_fused_router_permute.py --iters 100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from b12x.moe._shared.routing import route_topk
from b12x.moe.fused_router_permute import (
    FusedMoERouterPermuteKernel,
    compile_fused_router_permute,
    fused_router_permute,
    fused_router_permute_reference,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    num_tokens: int
    num_experts: int
    top_k: int
    routing_mode: str
    n_group: int = 1
    topk_group: int = 1
    has_bias: bool = False
    scaling: float = 1.0
    logits_bf16: bool = True

    def fused_hbm_bytes(self) -> int:
        m, e, k = self.num_tokens, self.num_experts, self.top_k
        elem = 2 if self.logits_bf16 else 4
        read_b = m * e * elem + (e * 4 if self.has_bias else 0)
        # Write: topk_ids (4B) + topk_weights (4B) + counts (4B) + offsets (4B) + perm (4B) + unperm (4B)
        write_b = m * k * 16 + (2 * e + 1) * 4
        return read_b + write_b


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # DeepSeek-V4.1: E=256, K=8, noaux_tc (8 groups, top 4)
    BenchCase("ds41_m1_e256_k8", 1, 256, 8, "noaux_tc", 8, 4, True, 2.5, False),
    BenchCase("ds41_m4_e256_k8", 4, 256, 8, "noaux_tc", 8, 4, True, 2.5, False),
    BenchCase("ds41_m16_e256_k8", 16, 256, 8, "noaux_tc", 8, 4, True, 2.5, False),
    BenchCase("ds41_m64_e256_k8", 64, 256, 8, "noaux_tc", 8, 4, True, 2.5, False),
    BenchCase("ds41_m256_e256_k8", 256, 256, 8, "noaux_tc", 8, 4, True, 2.5, False),
    # Qwen4: E=128, K=8, softmax
    BenchCase("qwen4_m1_e128_k8", 1, 128, 8, "softmax", 1, 1, False, 1.0, True),
    BenchCase("qwen4_m16_e128_k8", 16, 128, 8, "softmax", 1, 1, False, 1.0, True),
    BenchCase("qwen4_m64_e128_k8", 64, 128, 8, "softmax", 1, 1, False, 1.0, True),
    # Kimi-3.1: E=384, K=8, sigmoid + bias
    BenchCase("kimi3_m1_e384_k8", 1, 384, 8, "sigmoid", 1, 1, True, 1.0, True),
    BenchCase("kimi3_m16_e384_k8", 16, 384, 8, "sigmoid", 1, 1, True, 1.0, True),
    BenchCase("kimi3_m64_e384_k8", 64, 384, 8, "sigmoid", 1, 1, True, 1.0, True),
    # MiniMax-M3: E=256, K=8, sigmoid + bias
    BenchCase("mm3_m1_e256_k8", 1, 256, 8, "sigmoid", 1, 1, True, 1.0, True),
    BenchCase("mm3_m16_e256_k8", 16, 256, 8, "sigmoid", 1, 1, True, 1.0, True),
    BenchCase("mm3_m64_e256_k8", 64, 256, 8, "sigmoid", 1, 1, True, 1.0, True),
)


def _verify_permute_bijection(
    *,
    num_tokens: int,
    top_k: int,
    topk_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    permuted_token_idx: torch.Tensor,
    unpermute_idx: torch.Tensor,
    case_name: str,
) -> None:
    """Verify exact permute/unpermute bijection and per-expert bucket bounds.

    Checks the bijection rather than bitwise equality with reference
    ``permuted_token_idx`` because intra-bucket slot order is atomic-assigned.
    """
    total = num_tokens * top_k
    device = topk_ids.device
    arange_mk = torch.arange(total, dtype=torch.int32, device=device)
    token_grid = (
        torch.arange(num_tokens, dtype=torch.int32, device=device)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    unp_flat = unpermute_idx.reshape(-1)
    assert torch.equal(torch.sort(unp_flat).values, arange_mk), (
        f"{case_name}: unpermute_idx is not a bijection over [0, {total})"
    )
    assert torch.equal(permuted_token_idx[unp_flat.to(torch.int64)], token_grid), (
        f"{case_name}: permuted_token_idx[unpermute_idx] != token_grid"
    )
    e_flat = topk_ids.reshape(-1).to(torch.int64)
    in_bucket = (unp_flat >= expert_offsets[e_flat]) & (
        unp_flat < expert_offsets[e_flat + 1]
    )
    assert bool(in_bucket.all().item()), (
        f"{case_name}: unpermute_idx outside assigned expert_offsets bucket"
    )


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
        with torch.cuda.stream(stream):
            g.replay()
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
    header = (
        f"{'case':<22} {'M':>4} {'E':>4} {'K':>3} {'mode':<10} "
        f"{'ep_lane':>7} {'fused_KB':>9}"
    )
    print(header)
    print("-" * len(header))
    for c in cases:
        k = FusedMoERouterPermuteKernel(
            num_experts=c.num_experts,
            top_k=c.top_k,
            routing_mode=c.routing_mode,
            n_group=c.n_group,
            topk_group=c.topk_group,
            has_bias=c.has_bias,
            logits_bf16=c.logits_bf16,
            bias_bf16=False,
            use_pdl=True,
        )
        print(
            f"{c.name:<22} {c.num_tokens:>4} {c.num_experts:>4} {c.top_k:>3} "
            f"{c.routing_mode:<10} {k.experts_per_lane:>7} "
            f"{c.fused_hbm_bytes() / 1024.0:>9.2f} [OK]"
        )
    # CPU smoke-check of bijection verifier against deterministic reference.
    ref_logits = torch.randn((4, 64), dtype=torch.float32)
    ref_ids, _, _, ref_off, ref_perm, ref_unp = fused_router_permute_reference(
        router_logits=ref_logits, top_k=4, routing_mode="softmax"
    )
    _verify_permute_bijection(
        num_tokens=4,
        top_k=4,
        topk_ids=ref_ids,
        expert_offsets=ref_off,
        permuted_token_idx=ref_perm,
        unpermute_idx=ref_unp,
        case_name="dry_run_cpu",
    )


def run_gpu_benchmark(
    cases: tuple[BenchCase, ...], *, warmup: int, iters: int, verify: bool
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    print(
        "Note: rt_only_us = b12x route_topk alone; rt_full_us = b12x route_topk + "
        "histogram/cumsum/scatter tail (softmax/sigmoid only; noaux_tc unsupported by route_topk); "
        "etopk_us = eager PyTorch baseline."
    )
    header = (
        f"{'case':<22} {'fused_us':>9} {'pdl_us':>8} {'rt_only':>8} {'rt_full':>8} "
        f"{'vs_rt':>7} {'etopk_us':>9} {'vs_etopk':>8} {'fused_GB/s':>10}"
    )
    print(header)
    print("-" * len(header))
    for c in cases:
        torch.manual_seed(303 + c.num_tokens + c.num_experts)
        ldtype = torch.bfloat16 if c.logits_bf16 else torch.float32
        logits = torch.randn(
            (c.num_tokens, c.num_experts), dtype=torch.float32, device=device
        ).to(ldtype)
        bias = (
            torch.randn((c.num_experts,), dtype=torch.float32, device=device) * 0.2
            if c.has_bias
            else None
        )
        topk_ids = torch.empty(
            (c.num_tokens, c.top_k), dtype=torch.int32, device=device
        )
        topk_weights = torch.empty(
            (c.num_tokens, c.top_k), dtype=torch.float32, device=device
        )
        expert_counts = torch.empty((c.num_experts,), dtype=torch.int32, device=device)
        expert_offsets = torch.empty(
            (c.num_experts + 1,), dtype=torch.int32, device=device
        )
        permuted_token_idx = torch.empty(
            (c.num_tokens * c.top_k,), dtype=torch.int32, device=device
        )
        unpermute_idx = torch.empty(
            (c.num_tokens, c.top_k), dtype=torch.int32, device=device
        )

        # Pre-allocate buffers for capture-safe eager PyTorch baseline.
        e_counts = torch.zeros((c.num_experts,), dtype=torch.int32, device=device)
        e_offsets = torch.zeros((c.num_experts + 1,), dtype=torch.int32, device=device)
        ones_i32 = torch.ones(
            (c.num_tokens * c.top_k,), dtype=torch.int32, device=device
        )
        arange_mk = torch.arange(
            c.num_tokens * c.top_k, dtype=torch.int32, device=device
        )
        unperm_buf = torch.empty(
            (c.num_tokens * c.top_k,), dtype=torch.int32, device=device
        )
        group_mask_buf = torch.zeros(
            (c.num_tokens, c.n_group), dtype=torch.bool, device=device
        )
        rt_topk_logits = torch.empty(
            (c.num_tokens, c.top_k), dtype=torch.float32, device=device
        )
        rt_topk_ids = torch.empty(
            (c.num_tokens, c.top_k), dtype=torch.int32, device=device
        )
        rt_topk_weights = torch.empty(
            (c.num_tokens, c.top_k), dtype=torch.float32, device=device
        )

        for pdl in (False, True):
            compile_fused_router_permute(
                num_experts=c.num_experts,
                top_k=c.top_k,
                routing_mode=c.routing_mode,
                n_group=c.n_group,
                topk_group=c.topk_group,
                renormalize=True,
                has_bias=c.has_bias,
                logits_bf16=c.logits_bf16,
                bias_bf16=False,
                use_pdl=pdl,
                device=device,
            )

        if verify:
            fused_router_permute(
                router_logits=logits,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_counts=expert_counts,
                expert_offsets=expert_offsets,
                permuted_token_idx=permuted_token_idx,
                unpermute_idx=unpermute_idx,
                top_k=c.top_k,
                routing_mode=c.routing_mode,
                n_group=c.n_group,
                topk_group=c.topk_group,
                renormalize=True,
                routed_scaling_factor=c.scaling,
                e_score_correction_bias=bias,
            )
            ref_ids, ref_w, ref_cnt, ref_off, _, _ = fused_router_permute_reference(
                router_logits=logits,
                top_k=c.top_k,
                routing_mode=c.routing_mode,
                n_group=c.n_group,
                topk_group=c.topk_group,
                renormalize=True,
                routed_scaling_factor=c.scaling,
                e_score_correction_bias=bias,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(topk_ids, ref_ids), f"{c.name}: topk_ids mismatch"
            assert torch.equal(expert_counts, ref_cnt), f"{c.name}: counts mismatch"
            assert torch.equal(expert_offsets, ref_off), f"{c.name}: offsets mismatch"
            torch.testing.assert_close(topk_weights, ref_w, atol=1e-5, rtol=1e-5)
            _verify_permute_bijection(
                num_tokens=c.num_tokens,
                top_k=c.top_k,
                topk_ids=topk_ids,
                expert_offsets=expert_offsets,
                permuted_token_idx=permuted_token_idx,
                unpermute_idx=unpermute_idx,
                case_name=c.name,
            )

        repeats = 10 if c.num_tokens <= 64 else 4

        def _run_fused(pdl: bool) -> None:
            fused_router_permute(
                router_logits=logits,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_counts=expert_counts,
                expert_offsets=expert_offsets,
                permuted_token_idx=permuted_token_idx,
                unpermute_idx=unpermute_idx,
                top_k=c.top_k,
                routing_mode=c.routing_mode,
                n_group=c.n_group,
                topk_group=c.topk_group,
                renormalize=True,
                routed_scaling_factor=c.scaling,
                e_score_correction_bias=bias,
                use_pdl=pdl,
            )

        def _run_eager() -> None:
            """Capture-safe unfused eager PyTorch baseline (torch.topk: non-equivalent tie-breaking upper bound)."""
            lf = logits.float()
            sc = (
                torch.softmax(lf, dim=-1)
                if c.routing_mode == "softmax"
                else torch.sigmoid(lf)
            )
            ch = sc + bias.unsqueeze(0) if bias is not None else sc
            if c.routing_mode == "noaux_tc":
                gs = c.num_experts // c.n_group
                grp = ch.view(c.num_tokens, c.n_group, gs)
                g_scores = torch.topk(grp, 2, dim=-1).values.sum(dim=-1)
                top_g = torch.topk(g_scores, c.topk_group, dim=-1).indices
                group_mask_buf.zero_()
                group_mask_buf.scatter_(1, top_g, True)
                emask = (
                    group_mask_buf.unsqueeze(-1)
                    .expand(c.num_tokens, c.n_group, gs)
                    .reshape(c.num_tokens, c.num_experts)
                )
                ch = ch.masked_fill(~emask, float("-inf"))
            idx = torch.topk(ch, c.top_k, dim=-1).indices
            w = sc.gather(1, idx)
            w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * c.scaling
            topk_ids.copy_(idx.to(torch.int32))
            topk_weights.copy_(w)
            flat = idx.reshape(-1)
            e_counts.zero_()
            e_counts.scatter_add_(0, flat, ones_i32)
            e_offsets[0].zero_()
            torch.cumsum(e_counts, dim=0, out=e_offsets[1:])
            order = torch.argsort(flat)
            permuted_token_idx.copy_(
                torch.div(order, c.top_k, rounding_mode="floor").to(torch.int32)
            )
            unperm_buf.scatter_(0, order, arange_mk)
            unpermute_idx.copy_(unperm_buf.view(c.num_tokens, c.top_k))

        has_route_topk = c.routing_mode in ("softmax", "sigmoid")

        def _run_route_topk_only() -> None:
            route_topk(
                logits,
                rt_topk_logits,
                rt_topk_ids,
                rt_topk_weights,
                renormalize=True,
                score_func=c.routing_mode,
                correction_bias=bias,
                routed_scaling_factor=c.scaling,
            )

        def _run_route_topk_full() -> None:
            _run_route_topk_only()
            flat_i64 = rt_topk_ids.reshape(-1).to(torch.int64)
            e_counts.zero_()
            e_counts.scatter_add_(0, flat_i64, ones_i32)
            e_offsets[0].zero_()
            torch.cumsum(e_counts, dim=0, out=e_offsets[1:])
            order = torch.argsort(flat_i64)
            permuted_token_idx.copy_(
                torch.div(order, c.top_k, rounding_mode="floor").to(torch.int32)
            )
            unperm_buf.scatter_(0, order, arange_mk)
            unpermute_idx.copy_(unperm_buf.view(c.num_tokens, c.top_k))

        if verify and has_route_topk:
            _run_route_topk_full()
            torch.cuda.synchronize(device)
            rt_w_sorted = torch.sort(rt_topk_weights, dim=-1, descending=True).values
            ref_w_sorted = torch.sort(ref_w, dim=-1, descending=True).values
            torch.testing.assert_close(rt_w_sorted, ref_w_sorted, atol=1e-4, rtol=1e-4)
            _verify_permute_bijection(
                num_tokens=c.num_tokens,
                top_k=c.top_k,
                topk_ids=rt_topk_ids,
                expert_offsets=e_offsets,
                permuted_token_idx=permuted_token_idx,
                unpermute_idx=unpermute_idx,
                case_name=f"{c.name}[route_topk]",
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
        if has_route_topk:
            rt_only_us = _time_cuda_graph(
                _run_route_topk_only,
                warmup=warmup,
                iters=iters,
                repeats_per_graph=repeats,
                device=device,
            )
            rt_full_us = _time_cuda_graph(
                _run_route_topk_full,
                warmup=warmup,
                iters=iters,
                repeats_per_graph=repeats,
                device=device,
            )
            rt_only_s = f"{rt_only_us:>8.2f}"
            rt_full_s = f"{rt_full_us:>8.2f}"
            vs_rt_s = f"{rt_full_us / fused_us:>6.2f}x"
        else:
            rt_only_s = f"{'n/a':>8}"
            rt_full_s = f"{'n/a':>8}"
            vs_rt_s = f"{'n/a':>7}"
        eager_us = _time_cuda_graph(
            _run_eager,
            warmup=warmup,
            iters=iters,
            repeats_per_graph=repeats,
            device=device,
        )
        eff_gb_s = (c.fused_hbm_bytes() / (fused_us * 1e-6)) / 1e9
        print(
            f"{c.name:<22} {fused_us:>9.2f} {pdl_us:>8.2f} {rt_only_s} {rt_full_s} "
            f"{vs_rt_s} {eager_us:>9.2f} {eager_us / fused_us:>7.2f}x {eff_gb_s:>10.1f}"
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
