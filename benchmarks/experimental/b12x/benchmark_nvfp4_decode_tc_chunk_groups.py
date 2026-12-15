#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Paired cold-L2 SM120 NVFP4 decode MoE benchmark for the default selection.

For every token count this compares two untuned default selections on the
same prepared experts, routes, and inputs:

* ``base``: the default selection with ``nvfp4_decode_tc`` made ineligible,
  which is the selection SM120 made before ``nvfp4_decode_tc`` became an
  SM120 default (``micro`` or grouped ``dynamic``).
* ``default``: the current default selection.

Optional ``-g`` arms pin ``nvfp4_decode_tc`` to explicit ``chunk_groups``.
Each arm is captured into its own CUDA graph. Rounds replay the arms in
A-B-B-A order with a full L2 flush before every replay, and the median per
arm is reported. ``-c csf`` prepares compressed (CSF) block scales so the
scale-expansion versus inline-CSF default is measured end to end.

Examples:
    python benchmarks/experimental/b12x/benchmark_nvfp4_decode_tc_chunk_groups.py
    python benchmarks/experimental/b12x/benchmark_nvfp4_decode_tc_chunk_groups.py \
        -s e128_k4096_i768 -c csf -g 1 2 4
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Shape:
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int


SHAPES: dict[str, Shape] = {
    "e256_k2560_i640": Shape(256, 2560, 640, 8),
    # Qwen3-30B-A3B expert geometry, one rank.
    "e128_k2048_i768": Shape(128, 2048, 768, 8),
    # Qwen3-235B-A22B expert geometry, TP2 rank slice.
    "e128_k4096_i768": Shape(128, 4096, 768, 8),
    # Granite-3.0-3B-A800M expert geometry (hidden size below 2048), one rank.
    "e40_k1536_i512": Shape(40, 1536, 512, 8),
}

DEFAULT_TOKENS = (1, 4, 8, 16, 32, 64, 128, 192, 256, 320)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-s",
        dest="shapes",
        nargs="+",
        choices=sorted(SHAPES),
        default=sorted(SHAPES),
        help="Expert geometries to measure.",
    )
    parser.add_argument(
        "-m",
        dest="tokens",
        nargs="+",
        type=int,
        default=DEFAULT_TOKENS,
        help="Decode token counts per launch.",
    )
    parser.add_argument(
        "-c",
        dest="scales",
        choices=("native", "csf"),
        default="native",
        help="Prepared block-scale storage.",
    )
    parser.add_argument(
        "-g",
        dest="chunk_groups",
        nargs="*",
        type=int,
        choices=(1, 2, 4),
        default=(),
        help="Extra arms pinning nvfp4_decode_tc to these chunk_groups.",
    )
    parser.add_argument(
        "-n", dest="rounds", type=int, default=30, help="Paired A-B-B-A rounds."
    )
    parser.add_argument(
        "-w", dest="warmup", type=int, default=5, help="Warmup replays per arm."
    )
    parser.add_argument(
        "-l",
        dest="l2_flush_mib",
        type=int,
        default=256,
        help="L2 flush buffer size in MiB.",
    )
    return parser.parse_args()


@contextlib.contextmanager
def _decode_tc_ineligible():
    from b12x.moe.fused_moe import _tuning

    original = _tuning._nvfp4_decode_tc_query_supported
    _tuning._nvfp4_decode_tc_query_supported = lambda *_a, **_kw: False
    try:
        yield
    finally:
        _tuning._nvfp4_decode_tc_query_supported = original


def _make_experts(shape: Shape, scales: str, device: torch.device):
    from b12x._lib.intrinsics.reference import swizzle_block_scale
    from b12x.moe import fused_moe

    e, k, n = shape.num_experts, shape.hidden_size, shape.intermediate_size
    gen = torch.Generator(device=device).manual_seed(1234)
    w1 = torch.randint(
        0, 256, (e, 2 * n, k // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2 = torch.randint(
        0, 256, (e, k, n // 2), dtype=torch.uint8, device=device, generator=gen
    )

    def _scales(rows: int, cols: int) -> torch.Tensor:
        raw = torch.empty((e, rows, cols), dtype=torch.float32, device=device)
        return swizzle_block_scale(
            raw.uniform_(0.25, 1.5, generator=gen).to(torch.float8_e4m3fn)
        )

    w1_s = _scales(2 * n, k // 16)
    w2_s = _scales(k, n // 16)
    ones = torch.ones((e,), dtype=torch.float32, device=device)
    alpha = torch.full((e,), 0.125, dtype=torch.float32, device=device)
    constraints = (
        fused_moe.WeightPlanConstraints(scale_compression="csf")
        if scales == "csf"
        else None
    )
    plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=e, hidden_size=k, intermediate_size=n
        ),
        **({"constraints": constraints} if constraints is not None else {}),
    )
    weights = fused_moe.PackedWeights(
        w13=w1,
        w2=w2,
        w13_block_scales=w1_s,
        w2_block_scales=w2_s,
        w13_global_scales=alpha,
        w2_global_scales=alpha.clone(),
        input_scale=ones,
        intermediate_scale=ones.clone(),
        immutable_input_scales=True,
    )
    if scales == "csf":
        return fused_moe.prepare_weights(
            plan=plan,
            weights=weights,
            scale_scratch=(torch.empty_like(w1_s), torch.empty_like(w2_s)),
        )
    return fused_moe.prepare_weights(plan=plan, weights=weights)


class _Arm:
    def __init__(self, label, experts, inputs, config, device):
        from b12x.moe import fused_moe
        from b12x.preparation import (
            FrozenMapping,
            PreparationSession,
            PreparedCall,
            require_prepared,
        )

        x, topk_ids, topk_weights = inputs
        self.label = label
        self.output = torch.empty_like(x)
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=int(x.shape[0]), top_k=int(topk_ids.shape[1])
            ),
            routing=fused_moe.RoutingSpec(
                apply_router_weight_on_input=False, deterministic_output=False
            ),
            invocation=FrozenMapping({"fast_math": True}),
        )

        def _bind(state):
            scratch = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in state.scratch.scratch_specs()
            )
            binding = state.bind(
                scratch=scratch,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=self.output,
                fast_math=True,
            )
            return binding, scratch

        def _prepare_call(state):
            binding, scratch = _bind(state)
            return PreparedCall(
                run=lambda: state.run(binding), produce=lambda: None, owners=scratch
            )

        request = plan.request(name=label, prepare_call=_prepare_call)
        selected = None
        if isinstance(config, fused_moe.MoeDecodeConfig):
            leaves = getattr(plan, "children", None) or (plan,)
            selected = {leaf: config for leaf in leaves}
        self.session = PreparationSession(
            device=device, autotune=False, compile_workers=2
        )
        guard = (
            _decode_tc_ineligible() if config == "base" else contextlib.nullcontext()
        )
        with guard:
            self.result = self.session.prepare((request,), selected_configs=selected)
        state = require_prepared(request.plan, "moe.decode")
        self.config = state.config
        self.binding, self.scratch = _bind(state)
        self.run = lambda: state.run(self.binding)
        for _ in range(2):
            self.run()
        torch.cuda.synchronize(device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.run()
        torch.cuda.synchronize(device)
        self.times_us: list[float] = []

    def describe(self) -> str:
        c = self.config
        if c.nvfp4_decode_tc:
            kind = f"tc_cg{c.nvfp4_decode_tc_chunk_groups}"
        elif c.backend == "dynamic":
            kind = f"dynamic_m{c.dynamic_tile_m}"
        else:
            kind = c.backend
        return kind + ("_inline" if c.csf_inline_scales else "")

    def close(self) -> None:
        del self.graph
        self.result.close()
        self.session.close()


def _replay_us(arm: _Arm, l2_buf: torch.Tensor) -> float:
    l2_buf.add_(1)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    arm.graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(-1), b.float().reshape(-1), dim=0
        )
    )


def main() -> None:
    args = _parse_args()
    from b12x.moe.fused_moe import MoeDecodeConfig

    device = torch.device("cuda", torch.cuda.current_device())
    l2_buf = torch.randint(
        0, 256, (args.l2_flush_mib << 20,), dtype=torch.uint8, device=device
    )
    print(
        f"# {torch.cuda.get_device_name(device)} "
        f"sm_{''.join(map(str, torch.cuda.get_device_capability(device)))} "
        f"scales={args.scales} rounds={args.rounds} l2_flush={args.l2_flush_mib}MiB"
    )
    header = (
        f"{'shape':<16} {'M':>4} {'R':>5} {'base_cfg':<18} {'base_us':>8} "
        f"{'default_cfg':<18} {'default_us':>10} {'speedup':>8}"
    )
    for cg in args.chunk_groups:
        header += f" {f'cg{cg}_us':>8}"
    header += f" {'min_cos':>8}"
    print(header)
    for shape_name in args.shapes:
        shape = SHAPES[shape_name]
        experts = _make_experts(shape, args.scales, device)
        for m in args.tokens:
            gen = torch.Generator(device=device).manual_seed(4321 + m)
            x = (
                torch.randn(
                    (m, shape.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=gen,
                )
                * 0.25
            )
            topk_ids = (
                torch.rand((m, shape.num_experts), device=device, generator=gen)
                .topk(shape.top_k, dim=-1)
                .indices.to(torch.int32)
                .contiguous()
            )
            topk_weights = torch.softmax(
                torch.randn(
                    (m, shape.top_k), dtype=torch.float32, device=device, generator=gen
                ),
                dim=-1,
            ).contiguous()
            inputs = (x, topk_ids, topk_weights)
            arms = [
                _Arm("base", experts, inputs, "base", device),
                _Arm("default", experts, inputs, None, device),
            ]
            for cg in args.chunk_groups:
                arms.append(
                    _Arm(
                        f"cg{cg}",
                        experts,
                        inputs,
                        MoeDecodeConfig(
                            backend="micro",
                            route_planner="internal",
                            max_active_clusters=None,
                            nvfp4_decode_tc=True,
                            nvfp4_decode_tc_chunk_groups=cg,
                            csf_inline_scales=bool(
                                arms[1].config.csf_inline_scales
                                and arms[1].config.nvfp4_decode_tc
                            ),
                        ),
                        device,
                    )
                )
            try:
                for arm in arms:
                    for _ in range(args.warmup):
                        _replay_us(arm, l2_buf)
                order = arms + arms[::-1]
                for _ in range(args.rounds):
                    for arm in order:
                        arm.times_us.append(_replay_us(arm, l2_buf))
                torch.cuda.synchronize(device)
                base_us = _median(arms[0].times_us)
                default_us = _median(arms[1].times_us)
                line = (
                    f"{shape_name:<16} {m:>4} {m * shape.top_k:>5} "
                    f"{arms[0].describe():<18} {base_us:>8.1f} "
                    f"{arms[1].describe():<18} {default_us:>10.1f} "
                    f"{base_us / default_us:>7.3f}x"
                )
                for arm in arms[2:]:
                    line += f" {_median(arm.times_us):>8.1f}"
                min_cos = min(_cos(arm.output, arms[0].output) for arm in arms[1:])
                print(line + f" {min_cos:>8.5f}", flush=True)
            finally:
                for arm in arms:
                    arm.close()
        del experts
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
