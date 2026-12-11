#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Cold-L2 SM120 decode benchmark for SwiGLUOAI and ReLU2 in nvfp4_decode_tc.

Compares native SM120 ``nvfp4_decode_tc`` (expanded scales and inline CSF)
against the non-TC ``micro`` fallback across MiniMax-M3 / GPT-OSS
(``swigluoai_uninterleave``) and Nemotron-H (``relu2``) NVFP4 MoE shapes.

Example:
    python benchmarks/experimental/b12x/benchmark_nvfp4_decode_tc_acts.py --dry-run
    python benchmarks/experimental/b12x/benchmark_nvfp4_decode_tc_acts.py --iters 50
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from b12x.moe._shared.kernels.activations import (
    SWIGLUOAI_UNINTERLEAVE,
    moe_activation_w1_rows,
)
from b12x.moe._shared.kernels.nvfp4_decode_tc import nvfp4_decode_tc_supported


@dataclass(frozen=True)
class BenchCase:
    name: str
    activation: str
    w13_layout: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    tokens: int


DEFAULT_CASES: tuple[BenchCase, ...] = (
    # MiniMax-M3 / GPT-OSS style SwiGLUOAI decode shapes (TP4 slice)
    BenchCase(
        "oai_m1_h3072_i1536", SWIGLUOAI_UNINTERLEAVE, "w31", 32, 3072, 1536, 6, 1
    ),
    BenchCase(
        "oai_m4_h3072_i1536", SWIGLUOAI_UNINTERLEAVE, "w31", 32, 3072, 1536, 6, 4
    ),
    BenchCase(
        "oai_m8_h3072_i1536", SWIGLUOAI_UNINTERLEAVE, "w31", 32, 3072, 1536, 6, 8
    ),
    # Nemotron-H style ungated ReLU2 decode shapes (TP4 slice)
    BenchCase("relu2_m1_h4096_i2048", "relu2", "w13", 32, 4096, 2048, 6, 1),
    BenchCase("relu2_m4_h4096_i2048", "relu2", "w13", 32, 4096, 2048, 6, 4),
    BenchCase("relu2_m8_h4096_i2048", "relu2", "w13", 32, 4096, 2048, 6, 8),
)


def _expert_weight_bytes(case: BenchCase) -> int:
    w1_rows = moe_activation_w1_rows(case.activation, case.intermediate_size)
    w1_fp4 = w1_rows * (case.hidden_size // 2)
    w1_sf = w1_rows * (case.hidden_size // 16)
    w2_fp4 = case.hidden_size * (case.intermediate_size // 2)
    w2_sf = case.hidden_size * (case.intermediate_size // 16)
    return w1_fp4 + w1_sf + w2_fp4 + w2_sf


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate geometry and print theoretical byte footprint without CUDA.",
    )
    parser.add_argument(
        "--iters", type=int, default=40, help="Timed iterations per configuration."
    )
    parser.add_argument(
        "--warmup", type=int, default=10, help="Warmup iterations per configuration."
    )
    parser.add_argument(
        "--l2-flush-mb",
        type=int,
        default=256,
        help="L2 cache flush buffer size in MiB (SM120 has 128 MiB L2).",
    )
    parser.add_argument(
        "--csf-inline",
        action="store_true",
        help="Also benchmark nvfp4_decode_tc with inline CSF compressed block scales.",
    )
    return parser.parse_args()


def _run_dry(cases: tuple[BenchCase, ...]) -> None:
    print(
        f"{'case':<24} {'activation':<23} {'supported':<10} "
        f"{'w1_rows':>8} {'bytes/expert':>14}"
    )
    for case in cases:
        ok = nvfp4_decode_tc_supported(
            k=case.hidden_size,
            inter=case.intermediate_size,
            m=case.tokens,
            top_k=case.top_k,
            activation=case.activation,
            w13_layout=case.w13_layout,
        )
        w1_rows = moe_activation_w1_rows(case.activation, case.intermediate_size)
        bpe = _expert_weight_bytes(case)
        print(
            f"{case.name:<24} {case.activation:<23} {str(ok):<10} "
            f"{w1_rows:>8d} {bpe:>14,d}"
        )
        if not ok:
            raise RuntimeError(f"benchmark case not supported: {case}")


def _time_fn(
    fn, *, warmup: int, iters: int, l2_buf: torch.Tensor, device: torch.device
) -> float:
    # Warm up and capture into a CUDA graph so timed intervals measure pure
    # device execution without Python host dispatch gaps between kernels.
    for _ in range(2):
        fn()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize(device)
    for _ in range(warmup):
        l2_buf.add_(1)
        graph.replay()
    torch.cuda.synchronize(device)
    times_ms: list[float] = []
    for _ in range(iters):
        # Full read+write sweep over a non-uniform >L2 buffer evicts weights.
        l2_buf.add_(1)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize(device)
        times_ms.append(start.elapsed_time(end))
    del graph
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _run_gpu(args: argparse.Namespace) -> None:
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.preparation import (
        FrozenMapping,
        PreparationSession,
        PreparedCall,
        require_prepared,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    l2_buf = torch.randint(
        0, 256, (args.l2_flush_mb * 1024 * 1024,), dtype=torch.uint8, device=device
    )

    header = f"{'case':<24} {'ref_us':>9} {'tc_us':>9} {'speedup':>9} {'tc_GB/s':>9}"
    if args.csf_inline:
        header += f" {'csf_us':>9} {'csf_spd':>9}"
    print(header)

    for case in DEFAULT_CASES:
        gen = torch.Generator(device=device).manual_seed(1234)
        w1_rows = moe_activation_w1_rows(case.activation, case.intermediate_size)
        w1_fp4 = torch.randint(
            0,
            256,
            (case.num_experts, w1_rows, case.hidden_size // 2),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        )
        w2_fp4 = torch.randint(
            0,
            256,
            (case.num_experts, case.hidden_size, case.intermediate_size // 2),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        )
        w1_s = swizzle_block_scale(
            torch.empty(
                (case.num_experts, w1_rows, case.hidden_size // 16),
                dtype=torch.float32,
                device=device,
            )
            .uniform_(0.25, 1.5, generator=gen)
            .to(torch.float8_e4m3fn)
        )
        w2_s = swizzle_block_scale(
            torch.empty(
                (case.num_experts, case.hidden_size, case.intermediate_size // 16),
                dtype=torch.float32,
                device=device,
            )
            .uniform_(0.25, 1.5, generator=gen)
            .to(torch.float8_e4m3fn)
        )
        a1_gs = torch.ones((case.num_experts,), dtype=torch.float32, device=device)
        a2_gs = torch.ones((case.num_experts,), dtype=torch.float32, device=device)
        w1_alpha = torch.full(
            (case.num_experts,), 0.125, dtype=torch.float32, device=device
        )
        w2_alpha = torch.full(
            (case.num_experts,), 0.125, dtype=torch.float32, device=device
        )

        x = (
            torch.randn(
                (case.tokens, case.hidden_size), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )
        # Spread routes across unique experts to model cold decode weight streaming.
        topk_ids = (
            torch.arange(case.tokens * case.top_k, dtype=torch.int32, device=device)
            % case.num_experts
        ).view(case.tokens, case.top_k)
        unique_experts = int(torch.unique(topk_ids).numel())
        topk_weights = torch.softmax(
            torch.randn((case.tokens, case.top_k), dtype=torch.float32, device=device),
            dim=-1,
        ).contiguous()

        act_spec = fused_moe.ActivationSpec(
            mode="a4",
            nonlinearity=case.activation,
            io_dtype=torch.bfloat16,
            swiglu_limit=7.0 if case.activation == SWIGLUOAI_UNINTERLEAVE else None,
            swiglu_alpha=1.702 if case.activation == SWIGLUOAI_UNINTERLEAVE else None,
            swiglu_beta=1.0 if case.activation == SWIGLUOAI_UNINTERLEAVE else None,
        )
        wp = fused_moe.plan_weights(
            source=fused_moe.PackedSource(
                format="modelopt_nvfp4", w13_layout=case.w13_layout
            ),
            activation=act_spec,
            geometry=fused_moe.MoEGeometry(
                num_experts=case.num_experts,
                hidden_size=case.hidden_size,
                intermediate_size=case.intermediate_size,
            ),
        )

        def _make_packed():
            return fused_moe.PackedWeights(
                w13=w1_fp4.clone(),
                w2=w2_fp4.clone(),
                w13_block_scales=w1_s.clone(),
                w2_block_scales=w2_s.clone(),
                w13_global_scales=w1_alpha.clone(),
                w2_global_scales=w2_alpha.clone(),
                input_scale=a1_gs.clone(),
                intermediate_scale=a2_gs.clone(),
                immutable_input_scales=True,
            )

        exp_ref = fused_moe.prepare_weights(plan=wp, weights=_make_packed())
        exp_tc = fused_moe.prepare_weights(plan=wp, weights=_make_packed())

        configs: list[tuple[str, object, MoeDecodeConfig]] = [
            (
                "ref",
                exp_ref,
                MoeDecodeConfig(
                    backend="micro",
                    route_planner="internal",
                    max_active_clusters=None,
                    dynamic_tile_m=None,
                    dynamic_route_mode=None,
                    nvfp4_decode_tc=False,
                    csf_inline_scales=False,
                ),
            ),
            (
                "tc",
                exp_tc,
                MoeDecodeConfig(
                    backend="micro",
                    route_planner="internal",
                    max_active_clusters=None,
                    dynamic_tile_m=None,
                    dynamic_route_mode=None,
                    nvfp4_decode_tc=True,
                    csf_inline_scales=False,
                ),
            ),
        ]

        if args.csf_inline:
            wp_csf = fused_moe.plan_weights(
                source=fused_moe.PackedSource(
                    format="modelopt_nvfp4", w13_layout=case.w13_layout
                ),
                activation=act_spec,
                geometry=fused_moe.MoEGeometry(
                    num_experts=case.num_experts,
                    hidden_size=case.hidden_size,
                    intermediate_size=case.intermediate_size,
                ),
                constraints=fused_moe.WeightPlanConstraints(scale_compression="csf"),
            )
            exp_csf = fused_moe.prepare_weights(
                plan=wp_csf,
                weights=_make_packed(),
                scale_scratch=(torch.empty_like(w1_s), torch.empty_like(w2_s)),
            )
            configs.append(
                (
                    "csf",
                    exp_csf,
                    MoeDecodeConfig(
                        backend="micro",
                        route_planner="internal",
                        max_active_clusters=None,
                        dynamic_tile_m=None,
                        dynamic_route_mode=None,
                        nvfp4_decode_tc=True,
                        csf_inline_scales=True,
                    ),
                )
            )

        timings: dict[str, float] = {}
        out_buf = torch.empty(
            (case.tokens, case.hidden_size), dtype=torch.bfloat16, device=device
        )
        for label, exp, cfg in configs:
            plan = fused_moe.plan_execution(
                experts=exp,
                capacity=fused_moe.ExecutionCapacity(
                    max_tokens=case.tokens, top_k=case.top_k
                ),
                routing=fused_moe.RoutingSpec(
                    apply_router_weight_on_input=False, deterministic_output=False
                ),
                invocation=FrozenMapping({"fast_math": True}),
            )

            def _prep(state, *, _exp=exp):
                sc = tuple(
                    torch.empty(s.shape, dtype=s.dtype, device=s.device)
                    for s in state.scratch.scratch_specs()
                )
                b = state.bind(
                    scratch=sc,
                    a=x,
                    experts=_exp,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    output=out_buf,
                    fast_math=True,
                )
                return PreparedCall(
                    run=lambda: state.run(b), produce=lambda: None, owners=sc
                )

            req = plan.request(name=f"{case.name}_{label}", prepare_call=_prep)
            selected = {
                leaf: cfg for leaf in (getattr(plan, "children", None) or (plan,))
            }
            session = PreparationSession(
                device=device, autotune=False, compile_workers=2
            )
            result = session.prepare((req,), selected_configs=selected)
            try:
                st = require_prepared(req.plan, "moe.decode")
                sc = tuple(
                    torch.empty(s.shape, dtype=s.dtype, device=s.device)
                    for s in st.scratch.scratch_specs()
                )
                b = fused_moe.bind(
                    req.plan,
                    scratch=sc,
                    a=x,
                    experts=exp,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    output=out_buf,
                    fast_math=True,
                )
                timings[label] = _time_fn(
                    lambda: fused_moe.run(binding=b),
                    warmup=args.warmup,
                    iters=args.iters,
                    l2_buf=l2_buf,
                    device=device,
                )
            finally:
                torch.cuda.synchronize(device)
                result.close()
                session.close()

        ref_us = timings["ref"]
        tc_us = timings["tc"]
        bytes_moved = unique_experts * _expert_weight_bytes(case)
        tc_gbs = (bytes_moved / 1e9) / (tc_us / 1e6)
        line = (
            f"{case.name:<24} {ref_us:>9.1f} {tc_us:>9.1f} "
            f"{ref_us / tc_us:>8.2f}x {tc_gbs:>9.1f}"
        )
        if args.csf_inline:
            csf_us = timings["csf"]
            line += f" {csf_us:>9.1f} {ref_us / csf_us:>8.2f}x"
        print(line)


def main() -> None:
    args = _parse_args()
    if args.dry_run:
        _run_dry(DEFAULT_CASES)
        return
    _run_gpu(args)


if __name__ == "__main__":
    main()
