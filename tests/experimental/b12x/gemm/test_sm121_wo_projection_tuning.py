"""Host-only contract tests for SM121 WO projection decode and prefill tuning."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_PRO = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM120_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
SM120_LOW_SM = DeviceIdentity("nvidia", (12, 0), 48, "SM120 Green Context 48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")


def _query(
    *,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    max_tokens: int,
    operation: str = "plain",
    dynamic_tokens: bool = False,
    dtype: str = "bfloat16",
    codegen: FrozenMapping = FrozenMapping(),
    autotune_effort: str = "default",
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
        dtype=dtype,
        max_tokens=max_tokens,
        dynamic_tokens=dynamic_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        operation=operation,
        codegen=codegen,
        autotune_effort=autotune_effort,
        **inv_kw,
    )


def test_candidate_contract_version():
    assert TUNING.candidate_contract_version == 18


@pytest.mark.parametrize(
    (
        "groups",
        "group_width",
        "rank",
        "hidden",
        "max_tokens",
        "expected_wa",
        "expected_wb",
    ),
    [
        (8, 4096, 1024, 4096, 1, 8, 8),
        (8, 4096, 1024, 5120, 8, 8, 8),
        (4, 4096, 1024, 4096, 9, 8, 4),
        (4, 4096, 1024, 5120, 16, 8, 4),
        (2, 4096, 1024, 5120, 24, 8, 4),
        (2, 4096, 1024, 4096, 25, 4, 4),
        (4, 4096, 1024, 4096, 32, 4, 4),
        (1, 4096, 1024, 4096, 32, 8, 4),
        (2, 2048, 512, 2048, 1, 8, 8),
        (1, 2048, 1024, 2048, 16, 8, 4),
    ],
)
def test_sm121_plain_decode_admits_a16_tc_gemv_default_and_keeps_mxfp8_reachable(
    groups, group_width, rank, hidden, max_tokens, expected_wa, expected_wb
):
    q = _query(
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        max_tokens=max_tokens,
        operation="plain",
    )
    expected = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_a_warps=expected_wa,
        wo_b_warps=expected_wb,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg == expected
    TUNING.validate_config(q, cfg, GB10)

    off_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    aud_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)}
    assert off_set == {expected}
    assert expected in def_set
    assert any(c.backend == "mxfp8" for c in def_set)
    assert def_set <= aud_set


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=2, group_width=1024, rank=512, hidden=2048, max_tokens=16),
        dict(groups=2, group_width=2048, rank=512, hidden=1024, max_tokens=16),
        dict(groups=1, group_width=2048, rank=512, hidden=2560, max_tokens=16),
        dict(groups=2, group_width=512, rank=256, hidden=512, max_tokens=16),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=16,
            dynamic_tokens=True,
        ),
        dict(
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=1,
            codegen=FrozenMapping({"wo_b_fused_tile": "16x64"}),
        ),
        dict(groups=4, group_width=4096, rank=1024, hidden=4096, max_tokens=33),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            dtype="float16",
        ),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            operation="prequantized",
        ),
    ],
)
def test_sm121_plain_decode_boundaries_retain_mxfp8_default(kwargs):
    q = _query(**kwargs)
    cfg = TUNING.default_config(q, GB10)
    assert cfg.backend == "mxfp8"
    TUNING.validate_config(q, cfg, GB10)
    off_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    assert off_set == {cfg}
    assert cfg in def_set
    assert all(c.backend != "a16_tc_gemv" for c in def_set)
    if q.codegen.get("wo_b_fused_tile", ""):
        audit_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)
        }
        assert all(c.backend != "a16_tc_gemv" for c in audit_set)
        with pytest.raises(ValueError, match="wo_b_fused_tile"):
            TUNING.validate_config(
                q,
                WoProjectionConfig(
                    backend="a16_tc_gemv",
                    decode_tile_n=16,
                    wo_a_split_k=1,
                    wo_a_warps=8,
                    wo_b_warps=8,
                ),
                GB10,
            )


@pytest.mark.parametrize(
    ("operation", "groups", "hidden", "max_tokens"),
    [
        ("prequantized", 8, 5120, 3072),
        ("prequantized", 8, 5120, 4096),
        ("prequantized", 4, 5120, 3072),
        ("prequantized", 4, 5120, 4096),
        ("prequantized", 8, 4096, 3072),
        ("prequantized", 8, 4096, 4096),
        ("prequantized", 4, 4096, 3072),
        ("prequantized", 4, 4096, 4096),
        ("prequantized", 4, 7168, 4096),
        ("prequantized", 4, 3712, 3072),
        ("prequantized", 4, 3712, 4096),
        ("plain", 4, 5120, 3072),
        ("plain", 8, 4096, 4096),
        ("inv_rope", 4, 5120, 3072),
        ("inv_rope", 8, 4096, 4096),
    ],
)
def test_sm121_prefill_128x256_default_and_reachability(
    operation, groups, hidden, max_tokens
):
    q = _query(
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=hidden,
        max_tokens=max_tokens,
        operation=operation,
    )
    expected = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_b_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=False,
        wo_b_evict_first=False,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
        wo_a_prefill_variant="v15_241_dp",
        wo_b_prefill_variant="v15_241_dp",
        programmatic_serialization=False,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg == expected
    TUNING.validate_config(q, cfg, GB10)

    space = TUNING.parameter_space(q, GB10)
    space.validate(TUNING.config_payload(expected))
    if (groups, hidden, max_tokens) in (
        (4, 5120, 3072),
        (8, 4096, 4096),
    ) and operation == "prequantized":
        off_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)
        }
        assert off_set == {expected}
        def_set = {c for _, c in TUNING.choices(q, GB10)}
        assert expected in def_set
        assert any(
            c.wo_a_mma_tiler_mn == (128, 128)
            and c.wo_b_mma_tiler_mn == (128, 128)
            and c.wo_a_tile_k == 64
            and c.wo_b_tile_k == 64
            for c in def_set
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=8, group_width=4096, rank=1024, hidden=5120, max_tokens=2048),
        dict(groups=4, group_width=4096, rank=1024, hidden=4096, max_tokens=2048),
        dict(groups=2, group_width=4096, rank=1024, hidden=5120, max_tokens=4096),
        dict(groups=2, group_width=4096, rank=1024, hidden=3712, max_tokens=4096),
        dict(groups=4, group_width=2048, rank=1024, hidden=5120, max_tokens=4096),
        dict(groups=8, group_width=4096, rank=512, hidden=5120, max_tokens=4096),
        dict(groups=4, group_width=4096, rank=1024, hidden=3704, max_tokens=4096),
        dict(groups=8, group_width=4096, rank=1040, hidden=5120, max_tokens=4096),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            dynamic_tokens=True,
        ),
    ],
)
def test_sm121_prefill_128x256_boundaries_stay_on_128x128(kwargs):
    q = _query(operation="prequantized", **kwargs)
    cfg = TUNING.default_config(q, GB10)
    assert cfg.wo_a_mma_tiler_mn == (128, 128)
    assert cfg.wo_b_mma_tiler_mn == (128, 128)
    assert cfg.wo_a_tile_k == 64
    assert cfg.wo_b_tile_k == 64
    assert cfg.wo_a_prefill_variant is None
    assert cfg.wo_b_prefill_variant is None
    TUNING.validate_config(q, cfg, GB10)
    TUNING.parameter_space(q, GB10).validate(TUNING.config_payload(cfg))
    if kwargs.get("max_tokens") == 2048 or kwargs.get("dynamic_tokens"):
        assert {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)
        } == {cfg}


def test_sm121_prefill_128x256_default_vs_audit_effort_gating():
    for m_low in (512, 1024):
        q = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=m_low,
            operation="prequantized",
        )
        def_set = {c for _, c in TUNING.choices(q, GB10)}
        assert not any(
            c.wo_a_mma_tiler_mn == (128, 256) or c.wo_b_mma_tiler_mn == (128, 256)
            for c in def_set
        )
        cand_256 = WoProjectionConfig(
            wo_a_mma_tiler_mn=(128, 256),
            wo_b_mma_tiler_mn=(128, 256),
            wo_a_tile_k=64,
            wo_b_tile_k=64,
            wo_a_large_m_unroll=True,
            wo_b_large_m_unroll=True,
            wo_a_preserve_raster=True,
            wo_b_preserve_raster=True,
            wo_a_prefill_variant="v15_241_dp",
            wo_b_prefill_variant="v15_241_dp",
        )
        TUNING.validate_config(q, cand_256, GB10)
        audit_space = TUNING.parameter_space(replace(q, autotune_effort="audit"), GB10)
        audit_space.validate(TUNING.config_payload(cand_256))

    q_2048 = _query(
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=2048,
        operation="prequantized",
    )
    def_2048 = {c for _, c in TUNING.choices(q_2048, GB10)}
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for c in def_2048
    )


def test_sm121_defensive_missing_or_zero_sm_count():
    for bad_dev in (
        SimpleNamespace(compute_capability=(12, 1)),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
    ):
        q_pf = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        )
        assert TUNING.default_config(q_pf, bad_dev) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, bad_dev)} == {WoProjectionConfig()}

        q_dec = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            operation="plain",
        )
        cfg = TUNING.default_config(q_dec, bad_dev)
        assert cfg.backend == "a16_tc_gemv"
        TUNING.validate_config(q_dec, cfg, bad_dev)


def test_non_sm121_devices_unchanged():
    q_plain = _query(
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
        max_tokens=8,
        operation="plain",
    )
    for dev in (SM120_PRO, SM120_5080, SM120_LOW_SM, SM103, SM89, None):
        assert TUNING.default_config(q_plain, dev) == WoProjectionConfig()
        assert all(c.backend == "mxfp8" for _, c in TUNING.choices(q_plain, dev))

    q_pf = _query(
        groups=8,
        group_width=5120,
        rank=1024,
        hidden=4096,
        max_tokens=4096,
        operation="prequantized",
    )
    for dev in (SM120_PRO, SM120_5080):
        cfg = TUNING.default_config(q_pf, dev)
        if dev.sm_count >= 128:
            assert (cfg.wo_a_mma_tiler_mn, cfg.wo_a_tile_k) == ((128, 256), 64)
            assert (cfg.wo_b_mma_tiler_mn, cfg.wo_b_tile_k) == ((128, 256), 64)
            assert cfg.wo_a_prefill_variant in ("v15_241_dp", "v15_241_sk")
            assert cfg.wo_b_prefill_variant in ("v15_241_dp", "v15_241_sk")
        else:
            assert cfg.wo_a_prefill_variant is None
            assert cfg.wo_b_prefill_variant is None
    # Low-SM SM120 (green-context 48 SMs) must NOT unblock (128, 256).
    cfg_low120 = TUNING.default_config(q_pf, SM120_LOW_SM)
    assert cfg_low120.wo_a_mma_tiler_mn != (128, 256)
    assert cfg_low120.wo_b_mma_tiler_mn != (128, 256)
    assert not any(
        c.wo_a_mma_tiler_mn == (128, 256) or c.wo_b_mma_tiler_mn == (128, 256)
        for _, c in TUNING.choices(q_pf, SM120_LOW_SM)
    )
    for dev in (SM103, SM89, None):
        assert TUNING.default_config(q_pf, dev) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, dev)} == {WoProjectionConfig()}


@pytest.mark.parametrize(
    ("hidden", "max_tokens", "operation"),
    [
        (3716, 64, "plain"),
        (3716, 4096, "prequantized"),
        (4098, 64, "plain"),
        (5121, 64, "plain"),
    ],
)
@pytest.mark.parametrize("dev", [GB10, SM120_PRO])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_dense_prefill_unaligned_hidden_leaves_wob_geometry_automatic(
    hidden, max_tokens, operation, dev, effort
):
    """When hidden * 2 % 16 != 0, dense autotuning leaves WO-B geometry automatic."""
    q = _query(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=hidden,
        max_tokens=max_tokens,
        operation=operation,
        autotune_effort=effort,
    )
    cfg = TUNING.default_config(q, dev)
    assert cfg == WoProjectionConfig()
    TUNING.validate_config(q, cfg, dev)
    choices = [c for _, c in TUNING.choices(q, dev)]
    assert choices == [WoProjectionConfig()]


@pytest.mark.parametrize("dev", [GB10, SM120_PRO, SM103, None])
def test_grouped_wo_a_unaligned_rank_rejected_at_query_and_caps(dev):
    """Grouped WO-A with rank * 2 % 16 != 0 (e.g. groups=32, rank=68) is rejected cleanly."""
    from b12x.gemm import wo_projection as wo

    q = _query(
        groups=32,
        group_width=4096,
        rank=68,
        hidden=5120,
        max_tokens=64,
        operation="plain",
        autotune_effort="default",
    )
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        TUNING.validate_query(q, dev)
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        TUNING.validate_config(q, WoProjectionConfig(), dev)
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        TUNING.default_config(q, dev)
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        list(TUNING.choices(q, dev))
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        wo.Caps(
            device="cpu",
            max_tokens=64,
            groups=32,
            group_width=4096,
            rank=68,
            hidden=5120,
        )


def test_validate_a16_tc_gemv_source_strides_plain_and_inv_rope_cpu():
    """Host-side stride/shape contract covers plain, grouped inv_rope, and head-major inv_rope."""
    import torch

    from b12x.gemm.wo_projection._tc_gemv import validate_a16_tc_gemv_source_strides

    # Plain mode: contiguous and 16B-aligned padded views pass; narrow width [2, 2, 4088] fails.
    plain = torch.empty((2, 2, 4096), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        plain, groups=2, group_width=4096, max_tokens=2
    ) == (2 * 4096 * 2, 4096 * 2)
    padded = torch.empty((2, 2, 4224), dtype=torch.bfloat16)[..., :4096]
    assert validate_a16_tc_gemv_source_strides(
        padded, groups=2, group_width=4096, max_tokens=2
    ) == (2 * 4224 * 2, 4224 * 2)
    # tokens == 1 and groups == 1 boundaries ignore unused outer strides.
    single_tok = torch.empty((1, 1, 512), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        single_tok, groups=1, group_width=512, max_tokens=1
    ) == (512 * 2, 512 * 2)
    # Contiguous narrower width [2, 2, 4088] must be rejected against group_width=4096.
    narrow = torch.empty((2, 2, 4088), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prepared geometry"):
        validate_a16_tc_gemv_source_strides(
            narrow, groups=2, group_width=4096, max_tokens=2
        )
    # Exceeding max_tokens must be rejected.
    with pytest.raises(ValueError, match="out of range"):
        validate_a16_tc_gemv_source_strides(
            plain, groups=2, group_width=4096, max_tokens=1
        )
    # Non-unit inner stride and unaligned group/token strides fail.
    bad_inner = plain.transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(ValueError, match="unit innermost stride"):
        validate_a16_tc_gemv_source_strides(bad_inner, groups=2, group_width=4096)
    bad_align = torch.empty((2, 2, 4097), dtype=torch.bfloat16)[..., :4096]
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_a16_tc_gemv_source_strides(bad_align, groups=2, group_width=4096)

    # fuse_inv_rope=True: grouped [m, groups, group_width] passes (direct kernel callers).
    grouped_inv = torch.empty((8, 2, 4096), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        grouped_inv, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
    ) == (2 * 4096 * 2, 4096 * 2)

    # fuse_inv_rope=True: head-major [m, heads, head_dim] contiguous and row-padded pass.
    head_major = torch.empty((2, 16, 512), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        head_major, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
    ) == (16 * 512 * 2, 4096 * 2)
    row_padded = torch.empty((2, 18, 512), dtype=torch.bfloat16)[:, :16, :]
    assert validate_a16_tc_gemv_source_strides(
        row_padded, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
    ) == (18 * 512 * 2, 4096 * 2)

    # fuse_inv_rope=True with heads_per_group == 1 (group_width == head_dim) allows 16B-padded stride(1).
    hpg1_padded = torch.empty((2, 2, 576), dtype=torch.bfloat16)[..., :512]
    assert validate_a16_tc_gemv_source_strides(
        hpg1_padded, groups=2, group_width=512, fuse_inv_rope=True, head_dim=512
    ) == (2 * 576 * 2, 576 * 2)

    # fuse_inv_rope=True rejects head-strided views when heads_per_group > 1 and wrong shapes.
    head_strided = torch.empty((2, 16, 520), dtype=torch.bfloat16)[..., :512]
    with pytest.raises(ValueError, match="contiguous across heads"):
        validate_a16_tc_gemv_source_strides(
            head_strided, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
        )
    bad_head_shape = torch.empty((2, 16, 504), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="inverse-RoPE source shape"):
        validate_a16_tc_gemv_source_strides(
            bad_head_shape, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
        )


def test_run_inv_rope_wo_a_rejects_invalid_positions_and_cos_sin_cache_cpu(monkeypatch):
    """bind_inv_rope and split run_inv_rope_wo_a validate positions and cos_sin_cache."""
    from types import SimpleNamespace

    import torch

    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm.wo_projection._preparation import _A16WOScratchState, _PreparedWO

    class _DummyScratchState:
        def scratch_specs(self):
            return (SimpleNamespace(device=torch.device("cpu")),)

    query = WoProjectionQuery(
        max_tokens=2,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        dtype="bfloat16",
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    wo_a = SimpleNamespace(
        values=torch.empty((2, 1024, 4096), dtype=torch.uint8),
        scale_mma=torch.empty((1,), dtype=torch.uint8),
    )

    def _never_called(*_args, **_kwargs):
        raise AssertionError(
            "kernel launcher must not be called on invalid aux tensors"
        )

    st_a16 = _PreparedWO(
        _scratch_state=_DummyScratchState(),
        query=query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=_never_called,
        a16_wo_b=None,
        a16_split_k=1,
    )
    st_ordinary = _PreparedWO(
        _scratch_state=_DummyScratchState(),
        query=query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=SimpleNamespace(quantize_a_inv_rope=_never_called),
        a16_wo_a=None,
        a16_wo_b=None,
        a16_split_k=1,
    )
    o = torch.empty((2, 16, 512), dtype=torch.bfloat16)
    good_pos = torch.arange(2, dtype=torch.int64)
    good_cs = torch.empty((8, 64), dtype=torch.float32)

    short_pos = torch.arange(1, dtype=torch.int64)
    strided_pos = torch.arange(4, dtype=torch.int64)[::2]
    zero_row_cs = torch.empty((0, 64), dtype=torch.float32)
    short_cs = torch.empty((8, 32), dtype=torch.float32)
    non_unit_cs = torch.empty((8, 128), dtype=torch.float32)[:, ::2]
    unaligned_row_cs = torch.empty((8, 66), dtype=torch.float32)[:, :64]

    for st in (st_a16, st_ordinary):
        for bad_pos in (short_pos, strided_pos):
            with pytest.raises(ValueError, match="WO inverse-RoPE positions"):
                st.run_inv_rope_wo_a(
                    o=o,
                    positions=bad_pos,
                    cos_sin_cache=good_cs,
                    wo_a=wo_a,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    scratch=(),
                )
        for bad_cs in (zero_row_cs, short_cs, non_unit_cs):
            with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
                st.run_inv_rope_wo_a(
                    o=o,
                    positions=good_pos,
                    cos_sin_cache=bad_cs,
                    wo_a=wo_a,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    scratch=(),
                )

    with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
        st_a16.run_inv_rope_wo_a(
            o=o,
            positions=good_pos,
            cos_sin_cache=unaligned_row_cs,
            wo_a=wo_a,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            scratch=(),
        )

    caps = wo_mxfp8.WOProjectionScratchCaps(
        device=torch.device("cpu"),
        max_tokens=2,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    a16_scratch_state = _A16WOScratchState(caps, SimpleNamespace(wo_a_split_k=1))
    a16_scratch = torch.empty(
        a16_scratch_state.scratch_specs()[0].shape, dtype=torch.uint8
    )
    weights = SimpleNamespace(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        sfb_k_replicated=False,
        wo_a=wo_a,
        wo_b=None,
    )
    st_a16_bind = _PreparedWO(
        _scratch_state=a16_scratch_state,
        query=query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=_never_called,
        a16_wo_b=None,
        a16_split_k=1,
    )
    monkeypatch.setattr(
        wo_mxfp8,
        "_validate_wo_projection_inv_rope_inputs",
        lambda *, o, **_kwargs: int(o.shape[0]),
    )
    binding = st_a16_bind.bind_inv_rope(
        scratch=a16_scratch,
        o=o,
        positions=good_pos,
        cos_sin_cache=good_cs,
        weights=weights,
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
    )
    assert binding.cos_sin_cache is good_cs
    for bad_cs in (zero_row_cs, short_cs, non_unit_cs, unaligned_row_cs):
        with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
            st_a16_bind.bind_inv_rope(
                scratch=a16_scratch,
                o=o,
                positions=good_pos,
                cos_sin_cache=bad_cs,
                weights=weights,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
            )


def test_a16_tc_gemv_plain_strided_source_gpu_parity_and_rejection():
    """Plain A16 TC-GEMV honors 16B-aligned source strides and rejects unaligned ones."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip(
            "SM121 A16 TC-GEMV default GPU test requires compute capability 12.1"
        )

    caps = wo.Caps(
        device=device, max_tokens=2, groups=2, group_width=4096, rank=1024, hidden=5120
    )
    plan = wo.plan(caps)
    assert TUNING.default_config(plan.query, identity).backend == "a16_tc_gemv"

    torch.manual_seed(20261213)
    w_a = (torch.randn((2, 1024, 4096), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((5120, 2048), device=device) * 0.02).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="a16-strided",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        # Fill padding columns with NaN to ensure the kernel never reads beyond group_width.
        backing = torch.full(
            (2, 2, 4224), float("nan"), dtype=torch.bfloat16, device=device
        )
        backing[..., :4096].normal_(0, 0.1)
        src_strided = backing[..., :4096]
        src_contig = src_strided.contiguous()
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out_strided = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )
        out_contig = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )
        b_s = st.bind(
            scratch=sc, source_tgd=src_strided, weights=weights, out=out_strided
        )
        st.run(b_s)
        b_c = st.bind(
            scratch=sc, source_tgd=src_contig, weights=weights, out=out_contig
        )
        st.run(b_c)
        torch.cuda.synchronize()

        assert torch.isfinite(out_strided).all()
        torch.testing.assert_close(out_strided, out_contig, rtol=0, atol=0)
        ref_mid = torch.einsum("tgd,grd->tgr", src_contig.float(), w_a.float()).reshape(
            2, 2048
        )
        ref = ref_mid @ w_b.float().T
        cos = torch.nn.functional.cosine_similarity(
            out_strided.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995

        # Unaligned row/group strides and non-unit inner stride fail fast at bind time.
        bad_stride = torch.empty((2, 2, 4097), dtype=torch.bfloat16, device=device)[
            ..., :4096
        ]
        with pytest.raises(ValueError, match="16-byte aligned"):
            st.bind(scratch=sc, source_tgd=bad_stride, weights=weights, out=out_strided)
        bad_inner = src_contig.transpose(1, 2).contiguous().transpose(1, 2)
        with pytest.raises(ValueError, match="unit innermost stride"):
            st.bind(scratch=sc, source_tgd=bad_inner, weights=weights, out=out_strided)

        # Split run_wo_a must enforce exact prepared shape (reject [2, 2, 4088] against group_width=4096).
        narrow_src = torch.empty((2, 2, 4088), dtype=torch.bfloat16, device=device)
        with pytest.raises(ValueError, match="prepared geometry"):
            st.run_wo_a(source_tgd=narrow_src, wo_a=weights.wo_a, scratch=sc)
        with pytest.raises(ValueError, match="dtype differs"):
            st.run_wo_a(source_tgd=src_contig.float(), wo_a=weights.wo_a, scratch=sc)
        with pytest.raises(ValueError, match="device differs"):
            st.run_wo_a(source_tgd=src_contig.cpu(), wo_a=weights.wo_a, scratch=sc)


def test_a16_tc_gemv_inv_rope_bind_and_run_wo_a_gpu():
    """inv_rope A16 TC-GEMV accepts contiguous/row-padded heads and rejects head-strided/wrong shapes."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability not in ((12, 0), (12, 1)):
        pytest.skip("A16 TC-GEMV inv_rope test requires SM120/SM121")

    caps = wo.Caps(
        device=device, max_tokens=2, groups=2, group_width=4096, rank=1024, hidden=5120
    )
    plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": 8,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int32",
            "cos_sin_dtype": "float32",
        },
    )
    assert TUNING.default_config(plan.query, identity).backend == "a16_tc_gemv"

    torch.manual_seed(20261214)
    w_a = (torch.randn((2, 1024, 4096), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((5120, 2048), device=device) * 0.02).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="a16-inv-rope",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        positions = torch.tensor([0, 3], dtype=torch.int32, device=device)
        cos_sin = torch.randn((16, 64), dtype=torch.float32, device=device)
        backing = torch.full(
            (2, 18, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        backing[:, :16, :].normal_(0, 0.1)
        o_padded = backing[:, :16, :]
        o_contig = o_padded.contiguous()
        out_padded = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )
        out_contig = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )

        b_p = st.bind_inv_rope(
            scratch=sc,
            o=o_padded,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            out=out_padded,
        )
        st.run_inv_rope(b_p)
        b_c = st.bind_inv_rope(
            scratch=sc,
            o=o_contig,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            out=out_contig,
        )
        st.run_inv_rope(b_c)
        torch.cuda.synchronize()
        assert torch.isfinite(out_padded).all()
        torch.testing.assert_close(out_padded, out_contig, rtol=0, atol=0)

        head_strided = torch.empty((2, 16, 520), dtype=torch.bfloat16, device=device)[
            ..., :512
        ]
        with pytest.raises(ValueError, match="contiguous across heads"):
            st.bind_inv_rope(
                scratch=sc,
                o=head_strided,
                positions=positions,
                cos_sin_cache=cos_sin,
                weights=weights,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                out=out_padded,
            )
        wrong_shape = torch.empty((2, 16, 504), dtype=torch.bfloat16, device=device)
        with pytest.raises(ValueError, match="prepared geometry"):
            st.run_inv_rope_wo_a(
                o=wrong_shape,
                positions=positions,
                cos_sin_cache=cos_sin,
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE positions"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=positions[:1],
                cos_sin_cache=cos_sin,
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE positions"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=torch.arange(4, device=device, dtype=torch.int32)[::2],
                cos_sin_cache=cos_sin,
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=positions,
                cos_sin_cache=cos_sin[:, :32].contiguous(),
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=positions,
                cos_sin_cache=torch.empty((8, 66), dtype=torch.float32, device=device)[
                    :, :64
                ],
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )


def test_sm121_wob_unaligned_hidden_5121_prepares_and_runs():
    """hidden=5121 (10242B C-row stride) prepares with automatic swapped WO-B on SM121."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    caps = wo.Caps(
        device=device, max_tokens=64, groups=2, group_width=4096, rank=1024, hidden=5121
    )
    plan = wo.plan(caps)
    assert TUNING.default_config(plan.query, identity) == WoProjectionConfig()

    torch.manual_seed(20261214)
    w_a = (torch.randn((2, 1024, 4096), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((5121, 2048), device=device) * 0.02).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="wob-h5121",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        src = (torch.randn((64, 2, 4096), device=device) * 0.1).bfloat16()
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out = torch.full((64, 5121), float("nan"), dtype=torch.bfloat16, device=device)
        b = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
        st.run(b)
        torch.cuda.synchronize()

        assert torch.isfinite(out).all()
        ref_mid = torch.einsum("tgd,grd->tgr", src.float(), w_a.float()).reshape(
            64, 2048
        )
        ref = ref_mid @ w_b.float().T
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995
