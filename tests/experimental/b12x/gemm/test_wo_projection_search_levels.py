"""Host-only WO projection search policy and lowering contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm import wo_projection as wo
from b12x.gemm.wo_projection._preparation import _compile_query_payload
from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120")


def query(**changes):
    return replace(
        WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=1,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            autotune_effort="default",
        ),
        **changes,
    )


def choices(q):
    return {config for _, config in TUNING.choices(q, DEVICE)}


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 2, 8, 9])
@pytest.mark.parametrize("dynamic", [False, True])
def test_nested_efforts_and_natural_heuristic_membership(groups, tokens, dynamic):
    q = query(groups=groups, max_tokens=tokens, dynamic_tokens=dynamic)
    default = TUNING.default_config(q, DEVICE)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, DEVICE)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in tuple(space.configurations())
        selected = choices(active)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        previous = selected


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 8])
def test_default_search_races_tp_decode_tiles_and_lowering(groups, tokens):
    q = query(groups=groups, max_tokens=tokens)
    assert {config.decode_tile_n for config in choices(q)} == {0, 64, 128}
    assert choices(q) == choices(replace(q, autotune_effort="audit"))
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=tokens,
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    declaration = wo.plan(caps)
    device = SimpleNamespace(identity=DEVICE, ordinal=0)
    for tile in (64, 128):
        config = WoProjectionConfig(decode_tile_n=tile)
        TUNING.validate_config(q, config, DEVICE)
        pinned = TUNING.configure(
            replace(q, autotune_effort="off"), device=DEVICE, override=config
        )
        assert pinned.pinned == pinned.default == config
        jobs = declaration._compile_jobs(config, device)
        fused = next(
            job.args[0]
            for job in jobs
            if job.factory.endswith(":_compile_dense_fused_quant_lowering")
        )
        assert fused["mma_tiler_mn"] == (16, tile)
        assert (fused["m"], fused["n"], fused["k"]) == (tokens, 5120, groups * 1024)


@pytest.mark.parametrize("tile", [64, 128])
def test_packed_weights_preserve_layout_and_selected_tile(tile):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=1,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "sfb_k_replicated": True,
            "wo_a_tiled": True,
            "wo_b_tiled": True,
        },
    )
    config = WoProjectionConfig(decode_tile_n=tile)
    TUNING.validate_config(declaration.query, config, DEVICE)
    jobs = declaration._compile_jobs(
        config, SimpleNamespace(identity=DEVICE, ordinal=0)
    )
    fused = next(
        job.args[0]
        for job in jobs
        if job.factory.endswith(":_compile_dense_fused_quant_lowering")
    )
    assert fused["b_tile_major"] and fused["sfb_k_replicated"]
    assert fused["mma_tiler_mn"] == (16, tile)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_tokens": 9},
        {"dynamic_tokens": True},
        {"dtype": "float16"},
        {"groups": 1, "rank": 96},
        {"groups": 8, "rank": 48},
    ],
)
def test_audit_preserves_fused_quantization_legality(changes):
    q = query(autotune_effort="audit", **changes)
    assert choices(q) == {WoProjectionConfig()}
    with pytest.raises(ValueError, match="static BF16"):
        TUNING.validate_config(q, WoProjectionConfig(decode_tile_n=64), DEVICE)


@pytest.mark.parametrize(
    "changes",
    [
        {"wo_a_tiled": True},
        {"wo_b_tiled": True},
    ],
)
def test_audit_preserves_packed_weight_geometry(changes):
    with pytest.raises(ValueError, match="tiled WO"):
        TUNING.validate_query(query(autotune_effort="audit", **changes), DEVICE)


@pytest.mark.parametrize("tile", [64, 128])
def test_captured_tile_override_preserves_heuristic_and_conflict_checks(tile):
    q = query(codegen=FrozenMapping({"wo_b_fused_tile": f"16x{tile}"}))
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        default = TUNING.default_config(active, DEVICE)
        assert default in choices(active)
        TUNING.parameter_space(active, DEVICE).validate(TUNING.config_payload(default))
    assert {config.decode_tile_n for config in choices(q)} == {0, tile}
    with pytest.raises(ValueError, match="conflicts"):
        TUNING.validate_config(q, WoProjectionConfig(decode_tile_n=192 - tile), DEVICE)


def test_effort_selection_identity_excludes_compilation_payload(monkeypatch):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=1,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low_plan = wo.plan(caps)
    low = low_plan.query
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    maximum_plan = wo.plan(caps)
    maximum = maximum_plan.query
    assert low.autotune_effort == "default"
    assert maximum.autotune_effort == "audit"
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    assert _compile_query_payload(low) == _compile_query_payload(maximum)
    assert "autotune_effort" not in _compile_query_payload(low)
    device = SimpleNamespace(identity=DEVICE, ordinal=0)
    config = WoProjectionConfig(decode_tile_n=64)
    assert low_plan._compile_jobs(config, device) == maximum_plan._compile_jobs(
        config, device
    )


def test_unset_effort_defaults_and_invalid_effort_is_rejected(monkeypatch):
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)
    q = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=1,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    assert q.autotune_effort == "default"
    assert {config.decode_tile_n for config in choices(q)} == {0, 64, 128}
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError, match="B12X_AUTOTUNE_EFFORT"):
        wo.plan(
            wo.Caps(
                device="cpu",
                max_tokens=1,
                groups=4,
                group_width=4096,
                rank=1024,
                hidden=5120,
            )
        )


@pytest.mark.parametrize("method", ["run", "run_inv_rope"])
def test_a16_split_k_flags_zeroed_on_current_stream_when_stream_none(
    monkeypatch, method
):
    import torch

    from b12x.gemm.wo_projection._preparation import _PreparedWO

    def fail_external_stream(*_args, **_kwargs):
        raise AssertionError("ExternalStream must not be constructed when stream=None")

    monkeypatch.setattr(torch.cuda, "ExternalStream", fail_external_stream)

    zero_calls = []

    def fake_zero_u32_async(tensor, stream=None):
        zero_calls.append((tensor, stream))
        tensor.zero_()

    monkeypatch.setattr("b12x._lib.utils.device.zero_u32_async", fake_zero_u32_async)

    calls = []
    flags = torch.full((4,), 0xFFFFFFFF, dtype=torch.uint32)
    binding = SimpleNamespace(
        source_tgd=torch.empty((2, 1, 16), dtype=torch.bfloat16),
        o=torch.empty((2, 1, 16), dtype=torch.bfloat16),
        positions=torch.zeros((2,), dtype=torch.int64),
        cos_sin_cache=torch.zeros((4, 16), dtype=torch.float32),
        weights=SimpleNamespace(
            wo_a=SimpleNamespace(values=object(), scale_mma=object()),
            wo_b=SimpleNamespace(values=object(), scale_mma=object()),
        ),
        tmp=torch.empty((2, 16), dtype=torch.bfloat16),
        x_q=object(),
        tmp_q=flags,
        output=torch.empty((2, 16, 1), dtype=torch.bfloat16),
        return_3d=False,
    )
    state = _PreparedWO(
        None,
        None,
        None,
        None,
        None,
        None,
        a16_wo_a=lambda *args: calls.append(("a", flags.clone(), args[-1])),
        a16_wo_b=lambda *args: calls.append(("b", args[-1])),
        a16_split_k=2,
    )
    getattr(state, method)(binding)
    assert zero_calls == [(flags, None)]
    assert calls[0][0] == "a" and calls[0][2] is None
    assert torch.equal(calls[0][1], torch.zeros_like(flags))
    assert calls[1] == ("b", None)


def test_sm121_a16_tc_gemv_defaults_and_sm120_preservation():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")

    def inv_q(groups, rank, hidden, max_tokens, group_width=4096):
        return WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=max_tokens,
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            operation="inv_rope",
            heads_per_group=group_width // 512,
            nope_dim=448,
            rope_dim=64,
            cos_sin_dtype="float32",
            autotune_effort="default",
        )

    # M <= 8 stays (16, 1, 8, 8) on both SM121 and SM120.
    q8 = inv_q(2, 1024, 5120, 8)
    assert TUNING.default_config(q8, gb10) == WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_a_warps=8,
        wo_b_warps=8,
    )

    # M = 9..24 keeps wo_a_warps=8 and wo_b_warps=4 on SM121; SM120 uses (4, 4).
    for tokens in (9, 12, 16, 20, 24):
        q_mid = inv_q(2, 1024, 5120, tokens)
        assert TUNING.default_config(q_mid, gb10) == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_a_warps=8,
            wo_b_warps=4,
        )
        for sm120 in (DEVICE, rtx_5080):
            assert TUNING.default_config(q_mid, sm120) == WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=16,
                wo_a_split_k=2 if tokens == 24 else 1,
                wo_a_warps=4,
                wo_b_warps=8 if tokens == 24 else 4,
            )

    # M = 25..32 keeps decode_tile_n=16 on SM121 (SM120 switches to 32).
    # Low-CTA WO-A (groups * (rank // 16) <= 64) retains wo_a_warps=8; larger grids use 4.
    for tokens in (25, 28, 32):
        q_g1 = inv_q(1, 1024, 5120, tokens)
        assert TUNING.default_config(q_g1, gb10) == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_a_warps=8,
            wo_b_warps=4,
        )
        q_g2 = inv_q(2, 1024, 5120, tokens)
        assert TUNING.default_config(q_g2, gb10) == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_a_warps=4,
            wo_b_warps=4,
        )
        for sm120 in (DEVICE, rtx_5080):
            assert TUNING.default_config(q_g2, sm120) == WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=32,
                wo_a_split_k=2,
                wo_a_warps=4,
                wo_b_warps=8,
            )

    # Full boundary sweep: SM121 default is valid and nested in off/default/audit choices.
    for groups, rank, hidden, width in (
        (1, 512, 2560, 2048),
        (1, 1024, 5120, 4096),
        (2, 1024, 5120, 4096),
        (4, 1024, 4096, 4096),
    ):
        for tokens in (1, 8, 9, 16, 24, 25, 32):
            q_b = inv_q(groups, rank, hidden, tokens, group_width=width)
            default = TUNING.default_config(q_b, gb10)
            TUNING.validate_config(q_b, default, gb10)
            off_set = {
                c for _, c in TUNING.choices(replace(q_b, autotune_effort="off"), gb10)
            }
            def_set = {c for _, c in TUNING.choices(q_b, gb10)}
            audit_set = {
                c
                for _, c in TUNING.choices(replace(q_b, autotune_effort="audit"), gb10)
            }
            assert off_set == {default}
            assert default in def_set
            assert def_set <= audit_set


def test_sm121_dense_prefill_tuning_defaults_reachability_and_non_sm121_invariance():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")

    def prefill_q(
        *,
        groups: int,
        rank: int,
        hidden: int,
        max_tokens: int,
        group_width: int = 4096,
        operation: str = "prequantized",
        dynamic_tokens: bool = False,
    ) -> WoProjectionQuery:
        inv_kw = (
            dict(
                heads_per_group=group_width // 512,
                nope_dim=448,
                rope_dim=64,
                cos_sin_dtype="float32",
            )
            if operation == "inv_rope"
            else {}
        )
        return WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=max_tokens,
            dynamic_tokens=dynamic_tokens,
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            operation=operation,
            autotune_effort="default",
            **inv_kw,
        )

    # Streaming regime (64 <= M < 1024): SM121 enables evict_first + PDL on
    # default tile_k=128 plans across plain, inv_rope, and prequantized ops,
    # while keeping the non-evict/non-PDL baseline reachable in default search.
    for operation in ("plain", "inv_rope", "prequantized"):
        for tokens in (64, 128, 256, 512):
            q = prefill_q(
                groups=2,
                rank=1024,
                hidden=5120,
                max_tokens=tokens,
                operation=operation,
            )
            cfg = TUNING.default_config(q, gb10)
            assert cfg.backend == "mxfp8"
            assert cfg.wo_a_mma_tiler_mn is not None
            assert cfg.wo_b_mma_tiler_mn is not None
            assert cfg.wo_a_tile_k == 128
            assert cfg.wo_b_tile_k == 128
            assert cfg.wo_a_evict_first is True
            assert cfg.wo_b_evict_first is True
            assert cfg.programmatic_serialization is True
            TUNING.validate_config(q, cfg, gb10)

            off_set = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="off"), gb10)
            }
            def_set = {c for _, c in TUNING.choices(q, gb10)}
            audit_set = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), gb10)
            }
            assert off_set == {cfg}
            assert len(def_set) > 1
            assert cfg in def_set
            assert def_set <= audit_set
            baseline = replace(
                cfg,
                wo_a_evict_first=False,
                wo_b_evict_first=False,
                programmatic_serialization=False,
            )
            assert baseline in def_set

    # Low-CTA M=1024 (groups=1, rank=1024 -> 64 < 96 CTAs) and M=2048
    # (groups=1, rank=512 -> 64 < 96 CTAs) stay off (128, 128)/k64, while
    # keeping (128, 128)/k64 reachable for autotuning.
    q_tp4_1024 = prefill_q(groups=1, rank=1024, hidden=5120, max_tokens=1024)
    cfg_tp4_1024 = TUNING.default_config(q_tp4_1024, gb10)
    assert cfg_tp4_1024.wo_a_mma_tiler_mn == (64, 128)
    assert cfg_tp4_1024.wo_a_evict_first is True
    assert cfg_tp4_1024.wo_b_evict_first is True
    assert cfg_tp4_1024.programmatic_serialization is True
    def_tp4_1024 = {c for _, c in TUNING.choices(q_tp4_1024, gb10)}
    assert cfg_tp4_1024 in def_tp4_1024
    assert any(
        c.wo_a_mma_tiler_mn == (128, 128)
        and c.wo_b_mma_tiler_mn == (128, 128)
        and c.wo_a_tile_k == 64
        and c.wo_b_tile_k == 64
        for c in def_tp4_1024
    )

    q_small_2048 = prefill_q(
        groups=1,
        rank=512,
        hidden=2560,
        group_width=2048,
        max_tokens=2048,
        operation="plain",
    )
    cfg_small_2048 = TUNING.default_config(q_small_2048, gb10)
    assert cfg_small_2048.wo_a_mma_tiler_mn != (128, 128)
    assert cfg_small_2048.wo_a_evict_first is False
    assert cfg_small_2048.wo_b_evict_first is False
    assert cfg_small_2048.programmatic_serialization is True

    # Compute-bound regime (M >= 1024 with >= 2 waves of 128x128 CTAs on both
    # WO-A and WO-B): SM121 selects (128, 128)/k64 + unroll + preserve_raster.
    for groups, rank, hidden, width, tokens in (
        (2, 1024, 5120, 4096, 1024),
        (2, 1024, 5120, 4096, 2048),
        (2, 1024, 5120, 4096, 4096),
        (1, 1024, 5120, 4096, 2048),
        (1, 512, 2560, 2048, 4096),
    ):
        q_big = prefill_q(
            groups=groups,
            rank=rank,
            hidden=hidden,
            group_width=width,
            max_tokens=tokens,
        )
        cfg_big = TUNING.default_config(q_big, gb10)
        assert cfg_big.wo_a_mma_tiler_mn == (128, 128)
        assert cfg_big.wo_b_mma_tiler_mn == (128, 128)
        assert cfg_big.wo_a_tile_k == 64
        assert cfg_big.wo_b_tile_k == 64
        assert cfg_big.wo_a_evict_first is False
        assert cfg_big.wo_b_evict_first is False
        assert cfg_big.wo_a_large_m_unroll is True
        assert cfg_big.wo_b_large_m_unroll is True
        assert cfg_big.wo_a_preserve_raster is True
        assert cfg_big.wo_b_preserve_raster is True
        assert cfg_big.programmatic_serialization is False
        TUNING.validate_config(q_big, cfg_big, gb10)
        def_big = {c for _, c in TUNING.choices(q_big, gb10)}
        assert cfg_big in def_big
        assert any(c.wo_a_mma_tiler_mn == (64, 128) for c in def_big)

    # Non-SM121 invariance: SM120 keeps evict_first=False, PDL=False defaults;
    # SM103 and device=None stay on the unmodified singleton default.
    for tokens in (64, 256, 1024, 2048):
        q_inv = prefill_q(groups=2, rank=1024, hidden=5120, max_tokens=tokens)
        for sm120 in (DEVICE, rtx_5080):
            cfg_120 = TUNING.default_config(q_inv, sm120)
            assert cfg_120.wo_a_evict_first is False
            assert cfg_120.wo_b_evict_first is False
            assert cfg_120.programmatic_serialization is False
        for non_sm12x in (sm103, None):
            assert TUNING.default_config(q_inv, non_sm12x) == WoProjectionConfig()
            assert {c for _, c in TUNING.choices(q_inv, non_sm12x)} == {
                WoProjectionConfig()
            }
