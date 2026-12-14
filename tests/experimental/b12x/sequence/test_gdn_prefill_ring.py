"""Tests for SM121 L2 window budget and ring-indexed GDN prefill hooks."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.sequence import gdn_prefill
from b12x.sequence._shared.delta_prefill import _cute_kernels
from b12x.sequence._shared.delta_prefill.workspace import (
    CHUNK_TOKENS,
    SM121_WINDOW_BYTES_BUDGET,
    WINDOW_BYTES_BUDGET,
    WORKSPACE_RECORD_BYTES,
    default_window_tiles,
)
from b12x.sequence.gdn_prefill._impl import _materialize_layout
from b12x.sequence.gdn_prefill._tuning import (
    _SM121_LARGE_WINDOW_BYTES_BUDGET,
    TUNING,
    GdnPrefillConfig,
    GdnPrefillQuery,
)
from b12x.testing.delta_prefill_cases import PrefillCase, make_inputs

from tests.experimental.b12x.conftest import require_b12x


@pytest.mark.parametrize(
    ("key_heads", "value_heads", "max_seqs", "expect_sm121_small"),
    [
        # Active FP32 recurrent state <= 4 MiB fits alongside two 9 MiB windows in SM121 L2.
        (16, 32, 1, True),
        (16, 32, 2, True),
        (8, 16, 4, True),
        (16, 48, 1, True),
        # Active FP32 recurrent state > 4 MiB overflows SM121 L2; amortize with 112 MiB.
        (16, 32, 3, False),
        (16, 32, 4, False),
        (16, 32, 16, False),
        (8, 16, 5, False),
        (16, 48, 2, False),
    ],
)
def test_sm121_window_budget_tracks_recurrent_state_l2_fit_and_preserves_other_targets(
    key_heads: int,
    value_heads: int,
    max_seqs: int,
    expect_sm121_small: bool,
):
    query = GdnPrefillQuery(
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="bfloat16",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=8192,
        max_seqs=max_seqs,
        max_state_slots=64,
        null_state_index=0,
    )
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "synthetic SM103")
    sm120 = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")

    expected_36m = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=WINDOW_BYTES_BUDGET,
    )
    expected_9m = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=SM121_WINDOW_BYTES_BUDGET,
    )
    expected_112m = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=_SM121_LARGE_WINDOW_BYTES_BUDGET,
    )
    expected_sm121 = expected_9m if expect_sm121_small else expected_112m

    for target in (None, sm103, sm120):
        cfg = TUNING.default_config(query, target)
        assert cfg.window_tiles == expected_36m
        assert (cfg.v_split, cfg.k_split, cfg.stages) == (64, 1, 3)
        TUNING.validate_config(query, cfg, target)

    cfg_121 = TUNING.default_config(query, sm121)
    assert cfg_121.window_tiles == expected_sm121
    TUNING.validate_config(query, cfg_121, sm121)


@pytest.mark.parametrize(
    ("key_heads", "value_heads", "max_seqs", "max_tokens", "expected_v", "expected_st"),
    [
        # 4 * max_seqs * value_heads <= 48 (<= 1 CTA/SM at v_split=32):
        # stages=4 once max_tokens >= 2048 * max_seqs, stages=3 at 1024..2047, default below 1024.
        (4, 8, 1, 512, 64, 3),
        (4, 8, 1, 1024, 32, 3),
        (4, 8, 1, 2048, 32, 4),
        (4, 12, 1, 512, 64, 3),
        (4, 12, 1, 1024, 32, 3),
        (4, 12, 1, 2048, 32, 4),
        (4, 12, 1, 8192, 32, 4),
        # 48 < 4 * max_seqs * value_heads <= 96 (2 CTAs/SM at v_split=32, stages=3):
        (4, 8, 2, 1024, 64, 3),
        (4, 8, 2, 2048, 32, 3),
        (4, 12, 2, 1024, 64, 3),
        (4, 12, 2, 2048, 32, 3),
        (8, 16, 1, 512, 64, 3),
        (8, 16, 1, 1024, 32, 3),
        (8, 16, 1, 4096, 32, 3),
        (8, 24, 1, 512, 64, 3),
        (8, 24, 1, 1024, 32, 3),
        (8, 24, 1, 4096, 32, 3),
        # 2 * max_seqs * value_heads > 48: already > 1 CTA/SM at v_split=64, keep (64, 3).
        (8, 16, 2, 4096, 64, 3),
        (8, 24, 2, 4096, 64, 3),
        (16, 32, 1, 4096, 64, 3),
        (16, 48, 1, 4096, 64, 3),
        (16, 48, 4, 4096, 64, 3),
    ],
)
def test_sm121_low_occupancy_v_split_and_stages_defaults(
    key_heads: int,
    value_heads: int,
    max_seqs: int,
    max_tokens: int,
    expected_v: int,
    expected_st: int,
):
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "synthetic SM103")
    sm120 = DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")

    for policy in ("auto", "sequential_k1"):
        query = GdnPrefillQuery(
            key_heads=key_heads,
            value_heads=value_heads,
            head_dim=128,
            model_dtype="bfloat16",
            state_dtype="float32",
            intermediate_dtype="bfloat16",
            recurrence_policy=policy,
            qk_l2norm=True,
            checkpoint_export=True,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_state_slots=64,
            null_state_index=0,
        )
        cfg_121 = TUNING.default_config(query, sm121)
        assert (cfg_121.v_split, cfg_121.k_split, cfg_121.stages) == (
            expected_v,
            1,
            expected_st,
        )
        TUNING.validate_config(query, cfg_121, sm121)

        for target in (None, sm103, sm120):
            cfg = TUNING.default_config(query, target)
            assert (cfg.v_split, cfg.k_split, cfg.stages) == (64, 1, 3)

    fp32_query = GdnPrefillQuery(
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=64,
        null_state_index=0,
    )
    for target in (sm121, DeviceIdentity("nvidia", (12, 0), 188, "SM120")):
        cfg_fp32 = TUNING.default_config(fp32_query, target)
        assert (cfg_fp32.v_split, cfg_fp32.k_split, cfg_fp32.stages) == (64, 1, 3)
        TUNING.validate_config(fp32_query, cfg_fp32, target)


def test_sm121_fp32_intermediate_preserves_large_state_window_budget() -> None:
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")

    query = GdnPrefillQuery(
        key_heads=16,
        value_heads=32,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="float32",
        max_tokens=2048,
        max_seqs=4,
        max_state_slots=4,
        qk_l2norm=True,
        checkpoint_export=False,
        autotune_effort="off",
    )
    cfg_121 = TUNING.default_config(query, sm121)
    cfg_120 = TUNING.default_config(query, sm120)
    assert cfg_121 == cfg_120
    assert cfg_121.window_tiles == 83
    TUNING.validate_config(query, cfg_121, sm121)
    assert [cfg for _, cfg in TUNING.choices(query, sm121)] == [cfg_121]


@pytest.mark.parametrize("max_seqs", [1, 16])
@pytest.mark.parametrize("autotune_effort", ["off", "default", "audit"])
def test_sm121_parameter_space_keeps_both_l2_and_amortized_windows_reachable(
    max_seqs: int,
    autotune_effort: str,
):
    query = GdnPrefillQuery(
        key_heads=16,
        value_heads=32,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="bfloat16",
        qk_l2norm=True,
        checkpoint_export=True,
        max_tokens=8192,
        max_seqs=max_seqs,
        max_state_slots=64,
        null_state_index=0,
        autotune_effort=autotune_effort,
    )
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "synthetic SM120")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")

    wt_9m = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=SM121_WINDOW_BYTES_BUDGET,
    )
    wt_36m = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=WINDOW_BYTES_BUDGET,
    )
    wt_112m = default_window_tiles(
        query.heads,
        query.max_tokens,
        query.max_seqs,
        window_bytes_budget=_SM121_LARGE_WINDOW_BYTES_BUDGET,
    )

    default_121 = TUNING.default_config(query, sm121)
    TUNING.validate_config(query, default_121, sm121)
    choices_121 = {cfg for _, cfg in TUNING.choices(query, sm121)}
    assert default_121 in choices_121

    space_121 = TUNING.parameter_space(query, sm121)
    if autotune_effort != "off":
        seq_121 = [
            cfg
            for cfg in space_121.configurations()
            if cfg["algorithm"] == "sequential"
        ]
        windows_121 = {cfg["window_tiles"] for cfg in seq_121}
        assert wt_9m in windows_121
        assert wt_36m in windows_121
        assert wt_112m in windows_121
        assert default_121.window_tiles in windows_121
        assert {32, 64}.issubset({cfg["v_split"] for cfg in seq_121})
        assert {2, 3, 4}.issubset({cfg["stages"] for cfg in seq_121})

    space_120 = TUNING.parameter_space(query, sm120)
    if autotune_effort == "default":
        windows_120 = {
            cfg["window_tiles"]
            for cfg in space_120.configurations()
            if cfg["algorithm"] == "sequential"
        }
        assert wt_36m in windows_120
        assert wt_9m not in windows_120
        assert wt_112m not in windows_120


def test_sm121_workspace_windows_single_vs_multi_window_and_zero_modes():
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121")

    # Single-window plans created by the 112 MiB budget allocate one workspace
    # ring slot instead of two, avoiding 56.7-111.7 MiB of unused scratch per
    # plan; multi-window plans retain double-buffered workspace windows.
    for key_heads, value_heads, max_seqs, max_tokens, expected_ws_windows in (
        (8, 24, 8, 4096, 1),
        (16, 32, 4, 2048, 1),
        (16, 32, 4, 4096, 1),
        (16, 48, 4, 2048, 1),
        (16, 32, 4, 8192, 2),
        (16, 48, 4, 4096, 2),
        (16, 32, 1, 4096, 2),
    ):
        caps = gdn_prefill.Caps(
            device="cuda:0",
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_state_slots=2 * max_seqs + 1,
            key_heads=key_heads,
            value_heads=value_heads,
            checkpoint_export=False,
            null_state_index=0,
        )
        query = GdnPrefillQuery(
            key_heads=key_heads,
            value_heads=value_heads,
            head_dim=128,
            model_dtype="bfloat16",
            state_dtype="float32",
            intermediate_dtype="bfloat16",
            qk_l2norm=True,
            checkpoint_export=False,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_state_slots=2 * max_seqs + 1,
            null_state_index=0,
        )
        cfg = TUNING.default_config(query, sm121)
        layout = _materialize_layout(caps, cfg)
        assert layout.workspace_windows == expected_ws_windows
        assert (layout.max_windows == 1) == (expected_ws_windows == 1)
        (spec,) = layout.scratch_specs()
        one_window_bytes = layout.window_tiles * value_heads * WORKSPACE_RECORD_BYTES
        if expected_ws_windows == 1:
            assert one_window_bytes <= spec.nbytes < 2 * one_window_bytes
        else:
            assert spec.nbytes >= 2 * one_window_bytes

    # FP32-intermediate and chunk-parallel layouts keep workspace_windows=0.
    caps_fp32 = gdn_prefill.Caps(
        device="cuda:0",
        max_tokens=2048,
        max_seqs=4,
        max_state_slots=9,
        key_heads=16,
        value_heads=32,
        intermediate_dtype=torch.float32,
        checkpoint_export=False,
        null_state_index=0,
    )
    query_fp32 = GdnPrefillQuery(
        key_heads=16,
        value_heads=32,
        head_dim=128,
        model_dtype="bfloat16",
        state_dtype="float32",
        intermediate_dtype="float32",
        qk_l2norm=True,
        checkpoint_export=False,
        max_tokens=2048,
        max_seqs=4,
        max_state_slots=9,
        null_state_index=0,
    )
    assert (
        _materialize_layout(
            caps_fp32, TUNING.default_config(query_fp32, sm121)
        ).workspace_windows
        == 0
    )

    caps_cp = gdn_prefill.Caps(
        device="cuda:0",
        max_tokens=2048,
        max_seqs=4,
        max_state_slots=9,
        key_heads=16,
        value_heads=32,
        checkpoint_export=False,
        null_state_index=0,
    )
    cp_cfg = GdnPrefillConfig(
        backend="cutedsl",
        v_split=64,
        k_split=1,
        stages=3,
        window_tiles=caps_cp.tiles_capacity,
        algorithm="chunk_parallel",
        segment_tokens=256,
    )
    assert _materialize_layout(caps_cp, cp_cfg).workspace_windows == 0


def test_sm121_default_config_valid_and_reachable_across_geometries():
    targets = (
        None,
        DeviceIdentity("nvidia", (10, 3), 148, "synthetic SM103"),
        DeviceIdentity("nvidia", (12, 0), 148, "synthetic SM120"),
        DeviceIdentity("nvidia", (12, 1), 48, "synthetic SM121"),
    )
    for kh, vh in ((1, 2), (2, 4), (4, 12), (8, 16), (8, 24), (16, 32), (16, 48)):
        for max_seqs in (1, 2, 4, 16, 4096):
            for max_tokens in (16, 512, 1024, 2048, 8192, 65536):
                for intermediate_dtype in ("bfloat16", "float32"):
                    for policy in ("auto", "sequential_k1"):
                        is_extreme = max_seqs == 4096 or max_tokens == 65536
                        validate_space = not is_extreme or (
                            (kh, vh) in ((4, 12), (16, 32), (16, 48))
                            and (max_seqs, max_tokens)
                            in ((4096, 16), (1, 65536), (4096, 65536))
                        )
                        efforts = ("off", "default") if validate_space else ("default",)
                        for effort in efforts:
                            query = GdnPrefillQuery(
                                key_heads=kh,
                                value_heads=vh,
                                head_dim=128,
                                model_dtype="bfloat16",
                                state_dtype="float32",
                                intermediate_dtype=intermediate_dtype,
                                recurrence_policy=policy,
                                qk_l2norm=True,
                                checkpoint_export=False,
                                max_tokens=max_tokens,
                                max_seqs=max_seqs,
                                max_state_slots=max_seqs + 1,
                                null_state_index=0,
                                autotune_effort=effort,
                            )
                            for target in targets:
                                cfg = TUNING.default_config(query, target)
                                TUNING.validate_config(query, cfg, target)
                                if validate_space:
                                    TUNING.parameter_space(query, target).validate(
                                        TUNING.encode_config(cfg)
                                    )

    # Exhaustively enumerate TUNING.choices under autotune_effort="off" on
    # representative boundary geometries spanning v_split=32/stages=4,
    # v_split=32/stages=3, v_split=64/stages=3, 9 MiB, 36 MiB (non-SM121),
    # 112 MiB (single- and multi-window), and FP32 intermediates.
    representative_geometries = (
        (4, 12, 1, 2048, "bfloat16", "auto"),
        (8, 16, 1, 1024, "bfloat16", "auto"),
        (4, 12, 2, 2048, "bfloat16", "sequential_k1"),
        (16, 32, 2, 2048, "bfloat16", "auto"),
        (16, 32, 4, 4096, "bfloat16", "auto"),
        (8, 24, 8, 4096, "bfloat16", "auto"),
        (16, 48, 4, 4096, "bfloat16", "auto"),
        (4, 12, 1, 2048, "float32", "auto"),
        (16, 32, 4, 2048, "float32", "auto"),
    )
    for (
        kh,
        vh,
        max_seqs,
        max_tokens,
        intermediate_dtype,
        policy,
    ) in representative_geometries:
        query = GdnPrefillQuery(
            key_heads=kh,
            value_heads=vh,
            head_dim=128,
            model_dtype="bfloat16",
            state_dtype="float32",
            intermediate_dtype=intermediate_dtype,
            recurrence_policy=policy,
            qk_l2norm=True,
            checkpoint_export=False,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_state_slots=max_seqs + 1,
            null_state_index=0,
            autotune_effort="off",
        )
        for target in targets:
            cfg = TUNING.default_config(query, target)
            choices = [c for _, c in TUNING.choices(query, target)]
            assert choices == [cfg]


def test_side_resources_canonicalizes_cuda_device_and_isolates_ordinals(monkeypatch):
    side_backup = dict(_cute_kernels._SIDE)
    _cute_kernels._SIDE.clear()
    try:
        current_dev = [0]
        capturing = [False]

        class _FakeStream:
            def __init__(self, *, device):
                self.device = device

        class _FakeEvent:
            def record(self, _stream):
                pass

        monkeypatch.setattr(torch.cuda, "current_device", lambda: current_dev[0])
        monkeypatch.setattr(
            torch.cuda, "is_current_stream_capturing", lambda: capturing[0]
        )
        monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
        monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda dev: _FakeStream(device=dev)
        )

        res_explicit = _cute_kernels._side_resources(torch.device("cuda:0"), 3)
        assert None not in _cute_kernels._SIDE
        assert 0 in _cute_kernels._SIDE

        # Capture with unindexed torch.device("cuda") must hit the warmed ordinal 0 pool.
        capturing[0] = True
        res_implicit = _cute_kernels._side_resources(torch.device("cuda"), 3)
        assert res_implicit is res_explicit

        # Switching to device 1 must not reuse device 0's handles and must fail during capture.
        current_dev[0] = 1
        with pytest.raises(RuntimeError, match="must be created by a warm run"):
            _cute_kernels._side_resources(torch.device("cuda"), 3)

        capturing[0] = False
        res_dev1 = _cute_kernels._side_resources(torch.device("cuda"), 3)
        assert res_dev1 is not res_explicit
        assert set(_cute_kernels._SIDE.keys()) == {0, 1}
        assert res_dev1.stream.device == torch.device("cuda:1")
    finally:
        _cute_kernels._SIDE.clear()
        _cute_kernels._SIDE.update(side_backup)


def test_ring_vs_linear_launch_row_capacity_guards(monkeypatch):
    prep_backup = dict(_cute_kernels._PREPARE_CACHE)
    rec_backup = dict(_cute_kernels._RECURRENCE_CACHE)
    _cute_kernels._PREPARE_CACHE.clear()
    _cute_kernels._RECURRENCE_CACHE.clear()
    try:
        monkeypatch.setattr(
            _cute_kernels, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
        )
        monkeypatch.setattr(_cute_kernels, "_PrepareKernel", lambda **kw: object())
        monkeypatch.setattr(_cute_kernels, "_RecurrenceKernel", lambda **kw: object())
        monkeypatch.setattr(
            _cute_kernels, "b12x_compile", lambda *a, **kw: lambda *x: None
        )
        monkeypatch.setattr(_cute_kernels, "attach_programs", lambda *a, **kw: None)
        monkeypatch.setattr(_cute_kernels, "current_cuda_stream", lambda: None)
        monkeypatch.setattr(_cute_kernels, "_fake_pointer", lambda *a, **kw: None)
        monkeypatch.setattr(_cute_kernels, "_pointer", lambda *a, **kw: None)

        caps = SimpleNamespace(
            is_gdn=True,
            heads=4,
            key_heads=4,
            qk_l2norm=True,
            tiles_capacity=16,
            checkpoint_export=False,
            null_state_index=0,
        )
        state = SimpleNamespace(
            caps=caps,
            window_tiles=2,
            max_windows=4,
            recurrence_rows=4,
            v_split=1,
            k_split=1,
            stages=2,
            max_sequence_tiles=16,
        )

        def _make_binding(
            *,
            token_capacity: int = 128,
            q_rows: int = 128,
            v_rows: int = 128,
            g_rows: int = 128,
            out_rows: int = 128,
        ):
            t_i32 = torch.zeros((4,), dtype=torch.int32)
            t_f32 = torch.zeros((4,), dtype=torch.float32)
            return SimpleNamespace(
                _state=state,
                token_capacity=token_capacity,
                q=torch.zeros((q_rows, 4, 128), dtype=torch.bfloat16),
                k=torch.zeros((q_rows, 4, 128), dtype=torch.bfloat16),
                v=torch.zeros((v_rows, 4, 128), dtype=torch.bfloat16),
                raw_g=torch.zeros((g_rows, 4), dtype=torch.bfloat16),
                raw_beta=torch.zeros((g_rows, 4), dtype=torch.bfloat16),
                A_log=t_f32,
                dt_bias=t_f32,
                cu_seqlens=t_i32,
                band_base=t_i32,
                sorted_seq=t_i32,
                window_table=t_i32,
                pos_seq=t_i32,
                pos_local=t_i32,
                initial_state_indices=t_i32,
                final_state_indices=torch.zeros((4, 1), dtype=torch.int32),
                checkpoint_state_indices=t_i32,
                checkpoint_offsets=t_i32,
                num_seqs=t_i32,
                ready_flags=t_i32,
                ws=torch.zeros((64,), dtype=torch.uint8),
                recurrent_state=torch.zeros((4, 4, 128, 128), dtype=torch.float32),
                output=torch.zeros((out_rows, 4, 128), dtype=torch.bfloat16),
            )

        base = _make_binding()
        _, prep_lin = _cute_kernels._compile_prepare(base, ring_qkv=False)
        _, prep_ring = _cute_kernels._compile_prepare(base, ring_qkv=True)
        _, rec_lin = _cute_kernels._compile_recurrence(
            base, ring_qkv=False, ring_out=False
        )
        _, rec_ring = _cute_kernels._compile_recurrence(
            base, ring_qkv=True, ring_out=True
        )

        # Ring-sized binding (2 * 2 * 16 = 64 < 128) must be rejected by linear programs.
        ring_binding = _make_binding(q_rows=64, v_rows=64, g_rows=128, out_rows=64)
        with pytest.raises(ValueError, match="prepare requires q/k rows >= 128"):
            prep_lin(ring_binding, 1.0, 1.0, 1e-6, 0)
        with pytest.raises(ValueError, match="recurrence requires v rows >= 128"):
            rec_lin(ring_binding, 0)

        # Ring-sized raw_g/raw_beta (64 < 128) must be rejected even with ring_qkv=True.
        bad_g_binding = _make_binding(q_rows=64, v_rows=64, g_rows=64, out_rows=64)
        with pytest.raises(ValueError, match="linear raw_g/raw_beta rows >= 128"):
            prep_ring(bad_g_binding, 1.0, 1.0, 1e-6, 0)

        # Undersized 1-slot ring buffers (32 < 64) must fail immediately on window 0
        # before any GPU state mutation or window-1 callback can run.
        undersized = _make_binding(q_rows=32, v_rows=32, g_rows=128, out_rows=32)
        with pytest.raises(ValueError, match="prepare requires q/k rows >= 64"):
            prep_ring(undersized, 1.0, 1.0, 1e-6, 0)
        with pytest.raises(ValueError, match="recurrence requires v rows >= 64"):
            rec_ring(undersized, 0)

        # Valid ring binding passes on both even and odd windows.
        prep_ring(ring_binding, 1.0, 1.0, 1e-6, 0)
        prep_ring(ring_binding, 1.0, 1.0, 1e-6, 1)
        rec_ring(ring_binding, 0)
        rec_ring(ring_binding, 1)
    finally:
        _cute_kernels._PREPARE_CACHE.clear()
        _cute_kernels._PREPARE_CACHE.update(prep_backup)
        _cute_kernels._RECURRENCE_CACHE.clear()
        _cute_kernels._RECURRENCE_CACHE.update(rec_backup)


def test_run_prefill_resolves_resources_inside_target_cuda_device(monkeypatch):
    from contextlib import contextmanager

    order = []
    active_device = [None]
    target = torch.device("cuda:1")

    @contextmanager
    def fake_cuda_device(dev):
        order.append(("enter", dev))
        prev = active_device[0]
        active_device[0] = dev
        try:
            yield
        finally:
            active_device[0] = prev
            order.append(("exit", dev))

    def fake_side_resources(dev, windows):
        order.append(("side_resources", dev, active_device[0], windows))
        # Return insufficient events to exit cleanly right after verifying device scoping.
        return _cute_kernels._SideResources(
            stream=None, events=[], out_stream=None, out_events=[]
        )

    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(_cute_kernels, "_side_resources", fake_side_resources)

    binding = SimpleNamespace(
        _state=SimpleNamespace(max_windows=2),
        output=SimpleNamespace(device=target),
    )
    with pytest.raises(ValueError, match="prepared prefill event capacity"):
        _cute_kernels.run_prefill(
            binding,
            programs=(lambda _b: None, lambda *_a: None, lambda *_a: None),
            resources=None,
            lower_bound=-1e9,
            scale=1.0,
            eps=1e-6,
        )
    assert order == [
        ("enter", target),
        ("side_resources", target, target, 2),
        ("exit", target),
    ]


def test_ring_qkv_rejects_kda_and_run_prefill_validates_out_events():
    kda_binding = SimpleNamespace(
        _state=SimpleNamespace(caps=SimpleNamespace(is_gdn=False), max_windows=2),
        output=SimpleNamespace(device=torch.device("cpu")),
    )
    with pytest.raises(ValueError, match="ring_qkv is only supported for GDN prefill"):
        _cute_kernels._compile_prepare(kda_binding, ring_qkv=True)
    with pytest.raises(ValueError, match="ring_qkv is only supported for GDN prefill"):
        _cute_kernels._compile_recurrence(kda_binding, ring_qkv=True)

    resources = SimpleNamespace(events=[None] * 5, out_events=[None])
    with pytest.raises(ValueError, match="output event capacity is insufficient"):
        _cute_kernels.run_prefill(
            kda_binding,
            programs=(None, None, None),
            resources=resources,
            lower_bound=-1e9,
            scale=1.0,
            eps=1e-6,
            on_window_output=lambda _b, _w: None,
        )


def test_ring_qkv_and_ring_out_match_linear_prefill_bit_exact():
    device = require_b12x()

    torch.manual_seed(7)
    # Ragged multi-sequence lengths with partial tails (<16 tokens) and >=3
    # windows on both SM120 (36 MiB -> 83 tiles/window) and SM121 (112 MiB -> 260).
    case = PrefillCase(
        recipe="gdn",
        lengths=(2907, 3341, 1525, 1419),
        key_heads=16,
        value_heads=32,
    )
    values = make_inputs(case, device=device)
    args = dict(values)
    args["a"], args["b"] = args.pop("raw_g"), args.pop("raw_beta")

    tokens = int(args["q"].shape[0])
    key_heads = int(args["q"].shape[1])
    value_heads = int(args["v"].shape[1])
    head_dim = int(args["q"].shape[2])

    caps = gdn_prefill.Caps(
        device=device,
        max_tokens=tokens,
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=head_dim,
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )

    state_lin = args["recurrent_state"].clone()
    out_lin = torch.zeros_like(args["output"])
    lin_args = dict(args, recurrent_state=state_lin, output=out_lin)

    plan = gdn_prefill.plan(
        caps, invocation=gdn_prefill.invocation_from_tensors(**lin_args)
    )
    saved = {}

    def prepare(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(scratch=scratch, **lin_args)
        saved["binding"] = binding
        saved["scratch"] = scratch
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch, binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((plan.request(name="linear", prepare_call=prepare),))
        state = plan.prepared.state
        assert state.layout.max_windows >= 3
        state.run(saved["binding"])
        torch.cuda.synchronize(device)

        window_tiles = int(state.layout.window_tiles)
        ring_tokens = 2 * window_tiles * CHUNK_TOKENS
        q_ring = torch.empty(
            (ring_tokens, key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        k_ring = torch.empty(
            (ring_tokens, key_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        v_ring = torch.empty(
            (ring_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_ring = torch.empty(
            (ring_tokens, value_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_reconstructed = torch.zeros_like(out_lin)
        state_ring = args["recurrent_state"].clone()

        binding_ring = replace(
            saved["binding"],
            q=q_ring,
            k=k_ring,
            v=v_ring,
            output=out_ring,
            recurrent_state=state_ring,
        )
        resources = _cute_kernels.prewarm_binding(
            binding_ring, ring_qkv=True, ring_out=True
        )
        prologue, prepare_ring, recurrence_ring = _cute_kernels.compile_binding(
            binding_ring, ring_qkv=True, ring_out=True
        )

        cu = args["cu_seqlens"]
        chunk_offsets = torch.arange(CHUNK_TOKENS, device=device, dtype=torch.int64)

        def _window_token_map(b, window: int):
            t0 = window * window_tiles
            t1 = min(t0 + window_tiles, int(b.pos_seq.numel()))
            tile_count = t1 - t0
            ring_base = (window & 1) * window_tiles
            seqs = b.pos_seq[t0:t1].to(torch.int64)
            locals_ = b.pos_local[t0:t1].to(torch.int64)
            valid_tile = seqs >= 0
            safe_seqs = seqs.clamp_min(0)
            seq_start = cu[safe_seqs].to(torch.int64)
            seq_end = cu[safe_seqs + 1].to(torch.int64)
            src_tok = (
                seq_start[:, None]
                + locals_[:, None] * CHUNK_TOKENS
                + chunk_offsets[None, :]
            )
            dst_tok = (
                ring_base + torch.arange(tile_count, device=device, dtype=torch.int64)
            )[:, None] * CHUNK_TOKENS + chunk_offsets[None, :]
            valid = valid_tile[:, None] & (src_tok < seq_end[:, None])
            return src_tok[valid], dst_tok[valid]

        def on_window_prepare(b, window: int) -> None:
            src_idx, dst_idx = _window_token_map(b, window)
            if src_idx.numel() > 0:
                q_ring[dst_idx] = args["q"][src_idx]
                k_ring[dst_idx] = args["k"][src_idx]
                v_ring[dst_idx] = args["v"][src_idx]

        def on_window_output(b, window: int) -> None:
            src_idx, dst_idx = _window_token_map(b, window)
            if src_idx.numel() > 0:
                out_reconstructed[src_idx] = out_ring[dst_idx]

        _cute_kernels.run_prefill(
            binding_ring,
            programs=(prologue, prepare_ring, recurrence_ring),
            resources=resources,
            lower_bound=-1e9,
            scale=1.0 / math.sqrt(head_dim),
            eps=1e-6,
            on_window_prepare=on_window_prepare,
            on_window_output=on_window_output,
        )
        torch.cuda.synchronize(device)

        torch.testing.assert_close(out_reconstructed, out_lin, atol=0.0, rtol=0.0)
        torch.testing.assert_close(state_ring, state_lin, atol=0.0, rtol=0.0)

        # Verify CUDA-graph capture and replay of the 3-stream ring pipeline using
        # static-shape callbacks and automatic prewarmed resource resolution (resources=None).
        window_maps = [
            _window_token_map(binding_ring, w) for w in range(state.layout.max_windows)
        ]
        out_graph = torch.zeros_like(out_lin)
        state_graph = args["recurrent_state"].clone()
        binding_graph = replace(binding_ring, recurrent_state=state_graph)

        def on_window_prepare_graph(_b, window: int) -> None:
            src_idx, dst_idx = window_maps[window]
            if src_idx.numel() > 0:
                q_ring.index_copy_(0, dst_idx, args["q"].index_select(0, src_idx))
                k_ring.index_copy_(0, dst_idx, args["k"].index_select(0, src_idx))
                v_ring.index_copy_(0, dst_idx, args["v"].index_select(0, src_idx))

        def on_window_output_graph(_b, window: int) -> None:
            src_idx, dst_idx = window_maps[window]
            if src_idx.numel() > 0:
                out_graph.index_copy_(0, src_idx, out_ring.index_select(0, dst_idx))

        def _run_graph_pipeline() -> None:
            _cute_kernels.run_prefill(
                binding_graph,
                programs=(prologue, prepare_ring, recurrence_ring),
                resources=None,
                lower_bound=-1e9,
                scale=1.0 / math.sqrt(head_dim),
                eps=1e-6,
                on_window_prepare=on_window_prepare_graph,
                on_window_output=on_window_output_graph,
            )

        # Warm-run the static-shape callbacks eagerly before CUDA-graph capture.
        _run_graph_pipeline()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_graph, out_lin, atol=0.0, rtol=0.0)
        torch.testing.assert_close(state_graph, state_lin, atol=0.0, rtol=0.0)

        graph = torch.cuda.CUDAGraph()
        try:
            state_graph.copy_(args["recurrent_state"])
            out_graph.zero_()
            with torch.cuda.graph(graph):
                _run_graph_pipeline()
            for _ in range(2):
                state_graph.copy_(args["recurrent_state"])
                out_graph.zero_()
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_graph, out_lin, atol=0.0, rtol=0.0)
                torch.testing.assert_close(state_graph, state_lin, atol=0.0, rtol=0.0)
        finally:
            graph.reset()


@pytest.mark.parametrize(
    ("key_heads", "value_heads", "lengths"),
    [
        (16, 32, (512, 512, 512, 512)),
        (16, 32, (1024, 1024, 1024, 1024)),
        (8, 24, (512,) * 8),
    ],
)
def test_multiseq_default_window_matches_small_window_bit_exact(
    key_heads: int,
    value_heads: int,
    lengths: tuple[int, ...],
):
    device = require_b12x()

    torch.manual_seed(11 + value_heads + len(lengths))
    case = PrefillCase(
        recipe="gdn",
        lengths=lengths,
        key_heads=key_heads,
        value_heads=value_heads,
    )
    values = make_inputs(case, device=device)
    args = dict(values)
    args["a"], args["b"] = args.pop("raw_g"), args.pop("raw_beta")

    caps = gdn_prefill.Caps(
        device=device,
        max_tokens=int(args["q"].shape[0]),
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=int(args["q"].shape[1]),
        value_heads=int(args["v"].shape[1]),
        head_dim=int(args["q"].shape[2]),
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )

    props = torch.cuda.get_device_properties(device)
    is_sm121 = (props.major, props.minor) == (12, 1)
    expected_budget = (
        _SM121_LARGE_WINDOW_BYTES_BUDGET if is_sm121 else WINDOW_BYTES_BUDGET
    )
    expected_default_wt = default_window_tiles(
        caps.value_heads,
        caps.max_tokens,
        caps.max_seqs,
        window_bytes_budget=expected_budget,
    )
    wt_9m = default_window_tiles(
        caps.value_heads,
        caps.max_tokens,
        caps.max_seqs,
        window_bytes_budget=SM121_WINDOW_BYTES_BUDGET,
    )
    small_cfg = GdnPrefillConfig(
        backend="cutedsl",
        v_split=64,
        k_split=1,
        stages=3,
        window_tiles=wt_9m,
    )

    args_default = dict(
        args,
        recurrent_state=args["recurrent_state"].clone(),
        output=torch.full_like(args["output"], float("nan")),
    )
    args_small = dict(
        args,
        recurrent_state=args["recurrent_state"].clone(),
        output=torch.full_like(args["output"], float("nan")),
    )
    plan_default = gdn_prefill.plan(
        caps, invocation=gdn_prefill.invocation_from_tensors(**args_default)
    )
    plan_small = gdn_prefill.plan(
        caps,
        invocation=gdn_prefill.invocation_from_tensors(**args_small),
        override=small_cfg,
    )
    saved = {}

    def make_prepare(tag, call_args):
        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = state.bind(scratch=scratch, **call_args)
            saved[tag] = (state, binding, scratch)
            return PreparedCall(
                run=lambda: state.run(binding), owners=(scratch, binding)
            )

        return prepare

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan_default.request(
                    name="default", prepare_call=make_prepare("default", args_default)
                ),
                plan_small.request(
                    name="small", prepare_call=make_prepare("small", args_small)
                ),
            )
        )
        expected_default_ws_windows = (
            1 if expected_default_wt >= caps.tiles_capacity else 2
        )
        expected_small_ws_windows = 1 if wt_9m >= caps.tiles_capacity else 2
        if is_sm121:
            assert expected_default_ws_windows == 1
        assert (
            int(plan_default.prepared.state.layout.window_tiles) == expected_default_wt
        )
        assert (
            int(plan_default.prepared.state.layout.workspace_windows)
            == expected_default_ws_windows
        )
        assert int(plan_small.prepared.state.layout.window_tiles) == wt_9m
        assert (
            int(plan_small.prepared.state.layout.workspace_windows)
            == expected_small_ws_windows
        )
        for tag in ("default", "small"):
            state, binding, _ = saved[tag]
            state.run(binding)
        torch.cuda.synchronize(device)

    assert torch.isfinite(args_default["output"]).all()
    torch.testing.assert_close(
        args_default["output"], args_small["output"], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        args_default["recurrent_state"],
        args_small["recurrent_state"],
        atol=0.0,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    ("key_heads", "value_heads", "lengths", "sm170", "sm188"),
    [
        (4, 12, (2048,), (64, 3), (64, 3)),
        (8, 16, (2048,), (64, 3), (64, 3)),
        (8, 16, (4096,), (16, 4), (16, 4)),
        (16, 32, (4096,), (64, 3), (16, 3)),
    ],
)
def test_low_occupancy_default_matches_v64_s3_bit_exact(
    key_heads: int,
    value_heads: int,
    lengths: tuple[int, ...],
    sm170: tuple[int, int],
    sm188: tuple[int, int],
):
    device = require_b12x()
    props = torch.cuda.get_device_properties(device)
    is_sm121 = (props.major, props.minor) == (12, 1)

    torch.manual_seed(17 + value_heads)
    case = PrefillCase(
        recipe="gdn",
        lengths=lengths,
        key_heads=key_heads,
        value_heads=value_heads,
    )
    values = make_inputs(case, device=device)
    args = dict(values)
    args["a"], args["b"] = args.pop("raw_g"), args.pop("raw_beta")

    caps = gdn_prefill.Caps(
        device=device,
        max_tokens=int(args["q"].shape[0]),
        max_seqs=int(args["cu_seqlens"].numel() - 1),
        max_state_slots=int(args["recurrent_state"].shape[0]),
        key_heads=key_heads,
        value_heads=value_heads,
        head_dim=int(args["q"].shape[2]),
        model_dtype=torch.bfloat16,
        state_dtype=args["recurrent_state"].dtype,
        intermediate_dtype=torch.bfloat16,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
    )

    wt_ref = default_window_tiles(
        caps.value_heads,
        caps.max_tokens,
        caps.max_seqs,
        window_bytes_budget=(
            SM121_WINDOW_BYTES_BUDGET if is_sm121 else WINDOW_BYTES_BUDGET
        ),
    )
    ref_cfg = GdnPrefillConfig(
        backend="cutedsl",
        v_split=64,
        k_split=1,
        stages=3,
        window_tiles=wt_ref,
    )

    args_default = dict(
        args,
        recurrent_state=args["recurrent_state"].clone(),
        output=torch.full_like(args["output"], float("nan")),
    )
    args_ref = dict(
        args,
        recurrent_state=args["recurrent_state"].clone(),
        output=torch.full_like(args["output"], float("nan")),
    )
    plan_default = gdn_prefill.plan(
        caps, invocation=gdn_prefill.invocation_from_tensors(**args_default)
    )
    plan_ref = gdn_prefill.plan(
        caps,
        invocation=gdn_prefill.invocation_from_tensors(**args_ref),
        override=ref_cfg,
    )
    saved = {}

    def make_prepare(tag, call_args):
        def prepare(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = state.bind(scratch=scratch, **call_args)
            saved[tag] = (state, binding, scratch)
            return PreparedCall(
                run=lambda: state.run(binding), owners=(scratch, binding)
            )

        return prepare

    if is_sm121:
        expected_v = 32 if 2 * value_heads <= props.multi_processor_count else 64
        expected_st = 4 if 4 * value_heads <= props.multi_processor_count else 3
    else:
        expected_v, expected_st = {170: sm170, 188: sm188}.get(
            props.multi_processor_count, (64, 3)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan_default.request(
                    name="default", prepare_call=make_prepare("default", args_default)
                ),
                plan_ref.request(
                    name="ref", prepare_call=make_prepare("ref", args_ref)
                ),
            )
        )
        layout = plan_default.prepared.state.layout
        assert (layout.v_split, layout.k_split, layout.stages) == (
            expected_v,
            1,
            expected_st,
        )
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            for tag in ("default", "ref"):
                state, binding, _ = saved[tag]
                state.run(binding)
        session.freeze()
        args_default["output"].fill_(float("nan"))
        args_ref["output"].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        graph.reset()

    assert torch.isfinite(args_default["output"]).all()
    torch.testing.assert_close(
        args_default["output"], args_ref["output"], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        args_default["recurrent_state"],
        args_ref["recurrent_state"],
        atol=0.0,
        rtol=0.0,
    )
