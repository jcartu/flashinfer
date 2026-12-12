# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Contract, autotuner reachability, parity, and CUDA-graph tests for SM121 situ_moe."""

from __future__ import annotations

import pytest
import torch

from b12x.moe import situ_moe
from b12x.moe.situ_moe._tuning import (
    TUNING,
    SituMoeConfig,
    SituMoeQuery,
    default_config,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation._efficiency import AutotuneEffort, autotune_effort

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=188,
    product_name="NVIDIA RTX PRO 6000",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)


def _is_sm121_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 1)


_requires_sm121 = pytest.mark.skipif(
    not _is_sm121_cuda(),
    reason="SM121 (GB10) CUDA runtime required",
)


def _make_query(
    *,
    weight_format: str = "nvfp4",
    hidden: int = 2304,
    intermediate: int = 1152,
    num_experts: int = 128,
    top_k: int = 8,
    max_tokens: int = 8,
    has_csf: bool = False,
    deterministic_output: bool = False,
    sm_count: int = 48,
    autotune_effort: str = AutotuneEffort.DEFAULT,
) -> SituMoeQuery:
    return SituMoeQuery(
        weight_format=weight_format,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        top_k=top_k,
        max_tokens=max_tokens,
        has_csf=has_csf,
        deterministic_output=deterministic_output,
        sm_count=sm_count,
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize(
    "weight_format,has_csf,max_tokens,exp_sm121,exp_other",
    [
        # NVFP4 decode extension to M <= 16 on SM121 only (dense and CSF).
        ("nvfp4", False, 4, (True, 0, False), (True, 0, False)),
        ("nvfp4", False, 5, (True, 0, False), (False, 16, True)),
        ("nvfp4", False, 8, (True, 0, False), (False, 16, True)),
        ("nvfp4", False, 16, (True, 0, False), (False, 16, True)),
        ("nvfp4", True, 8, (True, 0, False), (False, 16, True)),
        ("nvfp4", True, 16, (True, 0, False), (False, 16, True)),
        ("nvfp4", False, 17, (False, 16, True), (False, 16, True)),
        ("nvfp4", False, 128, (False, 16, True), (False, 16, True)),
        # SM121 BM=32 prefill window for 192 <= M <= 256 (both NVFP4 and MXFP8).
        ("nvfp4", False, 192, (False, 32, True), (False, 16, True)),
        ("nvfp4", False, 256, (False, 32, True), (False, 16, True)),
        ("nvfp4", True, 256, (False, 32, True), (False, 16, True)),
        ("nvfp4", False, 512, (False, 64, True), (False, 64, True)),
        ("nvfp4", False, 2048, (False, 128, True), (False, 128, True)),
        # MXFP8 preserves M <= 4 decode boundary on SM121, adopts BM=32 in 192..256.
        ("mxfp8", False, 4, (True, 0, False), (True, 0, False)),
        ("mxfp8", False, 8, (False, 16, True), (False, 16, True)),
        ("mxfp8", False, 16, (False, 16, True), (False, 16, True)),
        ("mxfp8", False, 256, (False, 32, True), (False, 16, True)),
        ("mxfp8", False, 512, (False, 64, True), (False, 64, True)),
    ],
)
def test_sm121_defaults_and_non_sm121_invariance(
    weight_format: str,
    has_csf: bool,
    max_tokens: int,
    exp_sm121: tuple[bool, int, bool],
    exp_other: tuple[bool, int, bool],
) -> None:
    q = _make_query(
        weight_format=weight_format,
        has_csf=has_csf,
        max_tokens=max_tokens,
    )
    cfg_121 = TUNING.default_config(q, _SM121)
    assert (
        cfg_121.use_decode_kernel,
        cfg_121.prefill_tile_m,
        cfg_121.fused_route_sum,
    ) == exp_sm121
    TUNING.validate_config(q, cfg_121, _SM121)
    TUNING.validate_config(q, cfg_121, None)

    for dev in (_SM120, _SM103, None):
        cfg_o = TUNING.default_config(q, dev)
        assert (
            cfg_o.use_decode_kernel,
            cfg_o.prefill_tile_m,
            cfg_o.fused_route_sum,
        ) == exp_other
        TUNING.validate_config(q, cfg_o, dev)

    assert default_config(q) == TUNING.default_config(q, None)


@pytest.mark.parametrize("weight_format", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("max_tokens", [4, 8, 16, 256, 512, 2048])
@pytest.mark.parametrize("deterministic_output", [False, True])
@pytest.mark.parametrize("device", [_SM121, _SM120, _SM103, None])
def test_default_effort_races_decode_and_all_fitting_tiles(
    weight_format: str,
    max_tokens: int,
    deterministic_output: bool,
    device: DeviceIdentity | None,
) -> None:
    assert TUNING.candidate_contract_version == 4
    kwargs = dict(
        weight_format=weight_format,
        max_tokens=max_tokens,
        deterministic_output=deterministic_output,
        sm_count=48 if device is _SM121 else 188,
    )
    q_off = _make_query(**kwargs, autotune_effort=AutotuneEffort.OFF)
    q_def = _make_query(**kwargs, autotune_effort=AutotuneEffort.DEFAULT)
    q_aud = _make_query(**kwargs, autotune_effort=AutotuneEffort.AUDIT)

    base = TUNING.default_config(q_def, device)
    off_cfgs = [cfg for _, cfg in TUNING.eligible_plan(q_off, device).candidates]
    def_cfgs = [cfg for _, cfg in TUNING.eligible_plan(q_def, device).candidates]
    aud_cfgs = [cfg for _, cfg in TUNING.eligible_plan(q_aud, device).candidates]

    assert off_cfgs == [base]
    assert base in def_cfgs
    assert set(off_cfgs) <= set(def_cfgs) <= set(aud_cfgs)

    expected_def = 2 if max_tokens <= 16 else 4
    assert len(def_cfgs) == expected_def
    assert len(aud_cfgs) <= 9

    for cfg in aud_cfgs:
        TUNING.validate_config(q_aud, cfg, device)
        TUNING.validate_config(q_aud, cfg, None)
        if deterministic_output:
            assert cfg.fused_route_sum is False

    # DEFAULT races decode + BM=16 at M <= 16 (pruning padded BM=32/64/128) and
    # all fitting prefill tiles (16, 32, 64, 128) at M > 16; AUDIT exposes all 4 tiles at every M.
    prefill_tiles = {
        cfg.prefill_tile_m for cfg in def_cfgs if not cfg.use_decode_kernel
    }
    expected_tiles = {16} if max_tokens <= 16 else {16, 32, 64, 128}
    assert prefill_tiles == expected_tiles
    audit_prefill_tiles = {
        cfg.prefill_tile_m for cfg in aud_cfgs if not cfg.use_decode_kernel
    }
    assert audit_prefill_tiles == {16, 32, 64, 128}
    has_decode = any(cfg.use_decode_kernel for cfg in def_cfgs)
    assert has_decode is (max_tokens <= 16)
    for cfg in def_cfgs:
        if not cfg.use_decode_kernel:
            assert cfg.fused_route_sum is (not deterministic_output)


def _make_nvfp4_tensors(
    e: int, h: int, inter: int, m: int, k: int, dev: torch.device, seed: int
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randint(
        0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, generator=gen
    ).to(dev)
    w2 = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8, generator=gen).to(
        dev
    )
    s13 = (
        (0.25 + 0.15 * torch.rand((e, 2 * inter, h // 16), generator=gen))
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(dev)
        .contiguous()
    )
    s2 = (
        (0.25 + 0.15 * torch.rand((e, h, inter // 16), generator=gen))
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(dev)
        .contiguous()
    )
    g13 = torch.cat([torch.full((e,), 0.08), torch.full((e,), 1.0)]).to(dev)
    g2 = torch.cat([torch.full((e,), 0.08), torch.full((e,), 1.0)]).to(dev)
    x = (torch.randn((m, h), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    ids = (
        torch.randn((m, e), generator=gen)
        .topk(k, dim=-1)
        .indices.to(torch.int32)
        .to(dev)
        .contiguous()
    )
    wts = (
        torch.softmax(torch.randn((m, k), generator=gen), dim=-1)
        .to(torch.float32)
        .to(dev)
        .contiguous()
    )
    return dict(
        x=x, ids=ids, weights=wts, w13=w13, s13=s13, g13=g13, w2=w2, s2=s2, g2=g2
    )


@_requires_sm121
@pytest.mark.parametrize(
    "tokens,exp_decode,exp_bm",
    [(8, True, 0), (16, True, 0), (256, False, 32)],
)
def test_sm121_nvfp4_default_parity_and_legacy_override(
    tokens: int, exp_decode: bool, exp_bm: int
) -> None:
    dev = torch.device("cuda:0")
    e, h, inter, k = 32, 512, 256, 4
    t = _make_nvfp4_tensors(e, h, inter, tokens, k, dev, seed=700 + tokens)
    caps = situ_moe.Caps(
        device=dev,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=k,
        max_tokens=tokens,
        has_csf=False,
    )
    plan_def = situ_moe.plan(caps)
    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan_def.request(
                    name="situ_def",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert plan_def.selection.config.use_decode_kernel is exp_decode
        if exp_bm:
            assert plan_def.selection.config.prefill_tile_m == exp_bm
        sc_def = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_def.scratch_specs()
        ]
        out_def = torch.full(
            (tokens, h), float("nan"), dtype=torch.bfloat16, device=dev
        )
        situ_moe.run(situ_moe.bind(plan_def, scratch=sc_def, output=out_def, **t))
        torch.cuda.synchronize()
        assert torch.isfinite(out_def).all()

        # Compare against legacy BM=16 override on the exact same tensors.
        leg_cfg = SituMoeConfig(
            use_decode_kernel=False, prefill_tile_m=16, fused_route_sum=True
        )
        plan_leg = situ_moe.plan(caps, override=leg_cfg)
        session.prepare(
            (
                plan_leg.request(
                    name="situ_leg",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )
        sc_leg = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_leg.scratch_specs()
        ]
        out_leg = torch.full(
            (tokens, h), float("nan"), dtype=torch.bfloat16, device=dev
        )
        situ_moe.run(situ_moe.bind(plan_leg, scratch=sc_leg, output=out_leg, **t))
        torch.cuda.synchronize()
    cos = torch.nn.functional.cosine_similarity(
        out_def.float().reshape(-1), out_leg.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.9999
    torch.testing.assert_close(out_def, out_leg, atol=5e-2, rtol=5e-2)


@_requires_sm121
def test_sm121_cudagraph_replay_and_live_autotune(tmp_path) -> None:
    dev = torch.device("cuda:0")
    e, h, inter, k, tokens = 32, 512, 256, 4, 16
    t1 = _make_nvfp4_tensors(e, h, inter, tokens, k, dev, seed=801)
    t2 = _make_nvfp4_tensors(e, h, inter, tokens, k, dev, seed=802)
    caps = situ_moe.Caps(
        device=dev,
        weight_format="nvfp4",
        hidden=h,
        intermediate=inter,
        num_experts=e,
        top_k=k,
        max_tokens=tokens,
        has_csf=False,
    )
    # 1. CUDAGraph capture & live-mutated replay on SM121 default (M=16 decode kernel).
    plan = situ_moe.plan(caps)
    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan.request(
                    name="situ_graph",
                    prepare_call=lambda s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert plan.selection.config.use_decode_kernel is True
        sc = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan.scratch_specs()
        ]
        out_g = torch.full((tokens, h), float("nan"), dtype=torch.bfloat16, device=dev)
        b_g = situ_moe.bind(plan, scratch=sc, output=out_g, **t1)
        situ_moe.run(b_g)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                situ_moe.run(b_g)
            t1["x"].copy_(t2["x"])
            t1["ids"].copy_(t2["ids"])
            t1["weights"].copy_(t2["weights"])
            out_g.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()

        out_e = torch.full((tokens, h), float("nan"), dtype=torch.bfloat16, device=dev)
        situ_moe.run(
            situ_moe.bind(
                plan,
                scratch=sc,
                output=out_e,
                x=t2["x"],
                ids=t2["ids"],
                weights=t2["weights"],
                w13=t1["w13"],
                s13=t1["s13"],
                g13=t1["g13"],
                w2=t1["w2"],
                s2=t1["s2"],
                g2=t1["g2"],
            )
        )
        torch.cuda.synchronize()
        assert torch.equal(out_g, out_e)

    # 2. Live fresh-cache PreparationSession(autotune=True) races DEFAULT candidates.
    with autotune_effort(AutotuneEffort.DEFAULT):
        plan_tune = situ_moe.plan(caps)

        def _bench_call(state):
            sc_t = [
                torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in state.scratch_specs()
            ]
            xt = t1["x"].clone()
            ot = torch.empty((tokens, h), dtype=torch.bfloat16, device=dev)
            bd = state.bind(
                plan=plan_tune,
                scratch=sc_t,
                output=ot,
                x=xt,
                ids=t1["ids"],
                weights=t1["weights"],
                w13=t1["w13"],
                s13=t1["s13"],
                g13=t1["g13"],
                w2=t1["w2"],
                s2=t1["s2"],
                g2=t1["g2"],
            )
            return PreparedCall(
                run=lambda b=bd: state.run(b),
                output=ot,
                produce=lambda: xt.copy_(t1["x"]),
                owners=(xt, ot, *sc_t),
            )

        with PreparationSession(
            device=dev, autotune=True, cache_dir=tmp_path
        ) as session:
            session.prepare(
                (
                    plan_tune.request(
                        name="situ_autotune",
                        prepare_call=_bench_call,
                        benchmark_call=_bench_call,
                    ),
                )
            )
            assert plan_tune.selection.source == "tuned"
            assert plan_tune.selection.config in [
                cfg
                for _, cfg in TUNING.eligible_plan(plan_tune.query, _SM121).candidates
            ]
