"""CPU contract and GB10 CUDA-graph parity tests for SM121 Prefill128x256 tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x import gemm
from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes
from b12x._lib.dense_gemm.preparation import resolve_prefill_128x256_flags
from b12x.gemm._tuning import DenseGemmConfig, DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm.blockscaled._linear import pack_mxfp8_linear_weight
from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
    plan_memory_requirements,
)

from ..conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


def _query(
    m: int,
    n: int,
    k: int,
    *,
    expected_m: int | None = None,
    entry_point: str = "gemm.mm",
    recipe: str = "mxfp8",
    output_dtype: str = "bfloat16",
    output_mode: str = "provided",
    alpha_mode: str = "unit",
    batch: int = 1,
    sfb_k_replicated: bool = False,
    strided_a: bool = False,
    workspace_form: str = "provided",
    workspace_nbytes: int | None = 32 * 1024 * 1024,
    overrides: dict | None = None,
    autotune_effort: str = "off",
) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe=recipe,
        entry_point=entry_point,
        weight_storage="native",
        output_dtype=output_dtype,
        batch=batch,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode=output_mode,
        alpha_mode=alpha_mode,
        expected_m=expected_m,
        sfb_k_replicated=sfb_k_replicated,
        strided_a=strided_a,
        workspace_form=workspace_form,
        workspace_nbytes=workspace_nbytes,
        overrides=FrozenMapping(overrides or {}),
        autotune_effort=autotune_effort,
    )


def _prefill_256_cfg(
    *,
    preserve_raster: bool = True,
    large_m_unroll: bool = True,
    prefill_variant: str | None = "v15_241_dp",
) -> DenseGemmConfig:
    return DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=large_m_unroll,
        target_occupancy=None,
        programmatic_serialization=False,
        evict_first=False,
        preserve_raster=preserve_raster,
        prefill_variant=prefill_variant,
    )


def test_dense_candidate_contract_version_bumped() -> None:
    assert DENSE_TUNING.candidate_contract_version == 53


@pytest.mark.parametrize(
    ("m", "n", "k", "want_raster"),
    [
        # 2048 <= expected_m < 3072: unswizzled M-fast raster (preserve_raster=False).
        (2048, 1280, 4096, False),
        (2048, 1536, 2048, False),
        (2048, 2048, 2048, False),
        (2048, 4096, 1536, False),
        (2048, 4096, 4096, False),
        (2048, 6208, 2048, False),
        (2048, 8192, 4096, False),
        (2048, 8256, 2560, False),
        (2048, 12288, 4096, False),
        (2048, 12352, 2048, False),
        (2048, 4096, 20480, False),
        (2560, 4096, 4096, False),
        (2560, 8256, 2560, False),
        (2049, 8256, 2560, False),
        # expected_m >= 3072: non-pow2 strip swizzle (preserve_raster=True).
        (3072, 2048, 2048, True),
        (3072, 4096, 4096, True),
        (3072, 8256, 2560, True),
        (3072, 12352, 2048, True),
        (3073, 4096, 4096, True),
        (4096, 1280, 4096, True),
        (4096, 1536, 4096, True),
        (4096, 1664, 4096, True),
        (4096, 2048, 6144, True),
        (4096, 2048, 8192, True),
        (4096, 3328, 4096, True),
        (4096, 3792, 8192, True),
        (4096, 4096, 1536, True),
        (4096, 4096, 4096, True),
        (4096, 4096, 16384, True),
        (4096, 4096, 24576, True),
        (4096, 5120, 17408, True),
        (4096, 6208, 2048, True),
        (4096, 8192, 4096, True),
        (4096, 8256, 2560, True),
        (4096, 24576, 4096, True),
        (8192, 2048, 4096, True),
        (8192, 8256, 2560, True),
        (16384, 8256, 2560, True),
    ],
)
@pytest.mark.parametrize("entry_point", ("gemm.mm", "gemm.blockscaled.mm"))
def test_sm121_default_selects_prefill_128x256_in_qualified_region(
    m: int,
    n: int,
    k: int,
    want_raster: bool,
    entry_point: str,
) -> None:
    q = _query(m, n, k, expected_m=m, entry_point=entry_point)
    cfg = DENSE_TUNING.default_config(q, GB10)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 256, 64)
    assert cfg.load_path == "tma"
    assert cfg.swap_ab is False
    assert cfg.split_k_slices == 1
    assert cfg.large_m_unroll is True
    assert cfg.preserve_raster is want_raster
    assert cfg.prefill_variant == ("v15_241_dp" if entry_point == "gemm.mm" else None)
    DENSE_TUNING.validate_config(q, cfg, GB10)
    DENSE_TUNING.parameter_space(q, GB10).validate(DENSE_TUNING.config_payload(cfg))


@pytest.mark.parametrize(
    ("m", "expected_m", "n", "k", "kwargs"),
    [
        # Below M/expected_m=2048 lower bound.
        (512, 512, 4096, 4096, {}),
        (1024, 1024, 8192, 4096, {}),
        (1536, 1536, 12288, 4096, {}),
        (1024, 4096, 4096, 4096, {}),
        (4096, 1024, 4096, 4096, {}),
        # expected_m=None preserves M-independent frozen-resolution reuse.
        (4096, None, 4096, 4096, {}),
        (8192, None, 8256, 2560, {}),
        # Below N=1280 lower bound.
        (2048, 2048, 1024, 4096, {}),
        (4096, 4096, 1024, 4096, {}),
        # Below K=1536 or non-128-aligned K.
        (2048, 2048, 4096, 1024, {}),
        (4096, 4096, 8192, 1024, {}),
        (4096, 4096, 4096, 1280, {}),
        (4096, 4096, 4096, 2112, {}),
        # 48-SM wave-tail guard: M=4096, N=2048 (5.33 vs 10.67 waves) with M*K <= 16 MiB.
        (4096, 4096, 2048, 2048, {}),
        (4096, 4096, 2048, 2560, {}),
        (4096, 4096, 2048, 3072, {}),
        (4096, 4096, 2048, 4096, {}),
        # Non-qualified query modes / flags.
        (4096, 4096, 4096, 4096, {"batch": 2}),
        (4096, 4096, 4096, 4096, {"output_dtype": "float16"}),
        (4096, 4096, 4096, 4096, {"recipe": "tensor_fp8", "alpha_mode": "tensor"}),
        (4096, 4096, 4096, 4096, {"recipe": "block_fp8"}),
        (4096, 4096, 4096, 4096, {"recipe": "nvfp4"}),
        (4096, 4096, 4096, 4096, {"sfb_k_replicated": True}),
        (4096, 4096, 4096, 4096, {"strided_a": True}),
        (4096, 4096, 4096, 4096, {"overrides": {"mma_tiler_mn": (128, 128)}}),
    ],
)
def test_sm121_default_excludes_boundaries_and_wave_tail_counterexamples(
    m: int,
    expected_m: int | None,
    n: int,
    k: int,
    kwargs: dict,
) -> None:
    q = _query(m, n, k, expected_m=expected_m, **kwargs)
    cfg = DENSE_TUNING.default_config(q, GB10)
    assert cfg.tile_n != 256
    DENSE_TUNING.validate_config(q, cfg, GB10)
    DENSE_TUNING.parameter_space(q, GB10).validate(DENSE_TUNING.config_payload(cfg))


def test_architecture_isolation_sm120_sm103_none_and_simplenamespace() -> None:
    q = _query(4096, 8256, 2560, expected_m=4096, autotune_effort="default")
    cfg_256 = _prefill_256_cfg()

    # SM121 allows tile_n=256 and selects it by default.
    DENSE_TUNING.validate_config(q, cfg_256, GB10)
    assert DENSE_TUNING.default_config(q, GB10).tile_n == 256

    # Low-SM non-SM121 (e.g. SM120 green-context or SimpleNamespace without cc)
    # retains the existing low-SM block on tile_n=256 and (128, 128, 64) default.
    for low_sm_other in (SM120_LOW, SimpleNamespace(sm_count=48)):
        with pytest.raises(ValueError, match="128x256x64"):
            DENSE_TUNING.validate_config(q, cfg_256, low_sm_other)
        other_def = DENSE_TUNING.default_config(q, low_sm_other)
        assert other_def.tile_n == 128
        other_choices = [c for _, c in DENSE_TUNING.choices(q, low_sm_other)]
        assert all(c.tile_n != 256 for c in other_choices)

    # High-SM SM120 and SM103 keep their existing non-256 defaults and valid choices.
    for dev in (SM120_170, SM120_188, SM103):
        dev_def = DENSE_TUNING.default_config(q, dev)
        assert dev_def.tile_n != 256
        DENSE_TUNING.validate_config(q, cfg_256, dev)

    # device=None keeps tile_n=256 parameter-space validation unchanged.
    DENSE_TUNING.parameter_space(q, None).validate(DENSE_TUNING.config_payload(cfg_256))


def test_sm121_candidate_reachability_zero_pruning_and_compile_efficiency() -> None:
    # Qualified prefill shape: (128, 256, 64) variants are reachable without pruning (128, 128) or (64, 128).
    q_sk = _query(4096, 8192, 4096, expected_m=4096, autotune_effort="default")
    choices_def = [c for _, c in DENSE_TUNING.choices(q_sk, GB10)]
    tiles = {(c.tile_m, c.tile_n, c.tile_k) for c in choices_def}
    assert (128, 256, 64) in tiles
    assert (128, 128, 64) in tiles
    assert (64, 128, 128) in tiles
    c256 = [c for c in choices_def if c.tile_n == 256]
    # Both raster modes, all 3 variants (including Stream-K), no duplicate None or large_m_unroll=False.
    assert {c.preserve_raster for c in c256} == {False, True}
    assert {c.prefill_variant for c in c256} == {
        "v15_421_dp",
        "v15_241_dp",
        "v15_241_sk",
    }
    assert all(c.large_m_unroll is True for c in c256)
    assert len(c256) == 6

    # Non-winning SM121 shapes (M<1536, N<1280, K<1536): zero extra candidates at default effort,
    # still reachable at audit effort.
    for m, n, k in (
        (512, 4096, 4096),
        (1024, 8192, 4096),
        (4096, 1024, 4096),
        (4096, 4096, 1024),
    ):
        q_def = _query(m, n, k, expected_m=m, autotune_effort="default")
        assert all(c.tile_n != 256 for _, c in DENSE_TUNING.choices(q_def, GB10))
        q_aud = replace(q_def, autotune_effort="audit")
        assert any(c.tile_n == 256 for _, c in DENSE_TUNING.choices(q_aud, GB10))


def test_sm121_matrix_parameter_space_validation_and_off_singletons() -> None:
    # Fast full-matrix ParameterSpace.validate across (max_rows, expected_m, N, K, entry_point, ws).
    for max_rows, expected_m in (
        (1024, 1024),
        (1536, 1536),
        (2048, 2048),
        (2048, None),
        (3072, 3072),
        (4096, 2048),
        (4096, 4096),
        (8192, 8192),
    ):
        for n in (1024, 1280, 1536, 2048, 3792, 4096, 8256):
            for k in (1024, 1536, 2560, 4096, 12288):
                for entry_point in ("gemm.mm", "gemm.blockscaled.mm"):
                    for ws_form, ws_bytes in (
                        ("owned", None),
                        ("provided", 0),
                        ("provided", 32 * 1024 * 1024),
                    ):
                        q = _query(
                            max_rows,
                            n,
                            k,
                            expected_m=expected_m,
                            entry_point=entry_point,
                            workspace_form=ws_form,
                            workspace_nbytes=ws_bytes,
                            autotune_effort="default",
                        )
                        cfg = DENSE_TUNING.default_config(q, GB10)
                        DENSE_TUNING.validate_config(q, cfg, GB10)
                        DENSE_TUNING.parameter_space(q, GB10).validate(
                            DENSE_TUNING.config_payload(cfg)
                        )

    # Singleton TUNING.choices under autotune_effort='off' + BlockscaledQuery contract on boundaries.
    for m, n, k in (
        (1024, 4096, 4096),
        (2048, 2048, 2048),
        (2048, 8256, 2560),
        (4096, 2048, 2048),
        (4096, 2048, 6144),
        (4096, 8256, 2560),
        (4096, 4096, 16384),
    ):
        for entry_point in ("gemm.mm", "gemm.blockscaled.mm"):
            q = _query(
                m, n, k, expected_m=m, entry_point=entry_point, autotune_effort="off"
            )
            cfg = DENSE_TUNING.default_config(q, GB10)
            choices = [c for _, c in DENSE_TUNING.choices(q, GB10)]
            assert choices == [cfg]

        for effort in ("off", "default", "audit"):
            bq = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=m,
                in_features=k,
                padded_in_features=k,
                out_features=n,
                expected_m=m,
                workspace_form="provided",
                workspace_nbytes=128 * 1024 * 1024,
                autotune_effort=effort,
            )
            bcfg = BS_TUNING.default_config(bq, GB10)
            BS_TUNING.validate_config(bq, bcfg, GB10)
            bchoices = {c for _, c in BS_TUNING.choices(bq, GB10)}
            assert bcfg in bchoices
            if effort == "off":
                assert bchoices == {bcfg}


def test_sm121_unaligned_n_falls_back_to_swapped_default() -> None:
    for m, n, k in ((2048, 1284, 2048), (4096, 1284, 4096)):
        for entry_point in ("gemm.mm", "gemm.blockscaled.mm"):
            q = _query(
                m,
                n,
                k,
                expected_m=m,
                entry_point=entry_point,
                autotune_effort="default",
            )
            configured = DENSE_TUNING.configure(q, device=GB10)
            cfg = configured.default
            assert cfg.swap_ab is True
            assert cfg.tile_n != 256
            DENSE_TUNING.validate_config(q, cfg, GB10)
            for effort in ("off", "default", "audit"):
                active = replace(q, autotune_effort=effort)
                choices = [c for _, c in DENSE_TUNING.choices(active, GB10)]
                assert cfg in choices
                if effort == "off":
                    assert choices == [cfg]

        from b12x.gemm.blockscaled._preparation import _dense_lowering

        bq = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            expected_m=m,
            output_mode="functional",
            workspace_form="owned",
            workspace_nbytes=None,
            autotune_effort="default",
        )
        bcfg = BS_TUNING.configure(bq, device=GB10).default
        BS_TUNING.validate_config(bq, bcfg, GB10)
        lowering = _dense_lowering(bq, bcfg, SimpleNamespace(identity=GB10))
        assert lowering.swap_ab is True
        assert lowering.mma_tiler_mn != (128, 256)


def test_sm121_prefill_default_helper_handles_missing_or_nonpositive_sm_count() -> None:
    from b12x.gemm._tuning import _use_sm121_prefill_128x256_default

    q = _query(4096, 8256, 2560, expected_m=4096)
    assert (
        _use_sm121_prefill_128x256_default(
            q, SimpleNamespace(compute_capability=(12, 1))
        )
        is False
    )
    assert (
        _use_sm121_prefill_128x256_default(
            q, SimpleNamespace(compute_capability=(12, 1), sm_count=None)
        )
        is False
    )
    assert (
        _use_sm121_prefill_128x256_default(
            q, SimpleNamespace(compute_capability=(12, 1), sm_count=0)
        )
        is False
    )


@pytest.mark.parametrize(
    "ident,m,n,k",
    [
        (SM120_170, 2048, 4096, 8192),
        (SM120_170, 2048, 8192, 8192),
        (SM120_188, 4096, 4096, 16384),
    ],
)
def test_sm120_blockscaled_streamk_default_and_workspace_boundary(ident, m, n, k):
    from b12x.gemm.blockscaled._a16 import _layout
    from b12x.gemm.blockscaled._preparation import (
        _dense_lowering,
        _streamk_workspace_bytes,
    )
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig, quantized_query

    device = DetectedDevice(ordinal=0, identity=ident)
    sk = streamk_required_bytes(m, n, 1, k, ident.sm_count)
    assert sk > 0
    # Stream-K shares the partials region, after the packed inputs and alpha.
    _, _, offset, base = _layout(m, n, k, False, split_k=1)
    q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        expected_m=m,
        output_mode="provided",
        workspace_form="provided",
        workspace_nbytes=offset + sk,
        autotune_effort="default",
    )
    cfg = BS_TUNING.configure(q, device=ident).default
    assert cfg == BlockscaledConfig(mode="quantized")
    inner = quantized_query(q, expected_m=m)
    dense = DENSE_TUNING.config_payload(DENSE_TUNING.default_config(inner, ident))
    explicit = replace(cfg, dense_config=dense, prefill_variant="v15_241_sk")
    BS_TUNING.parameter_space(q, ident).validate(BS_TUNING.config_payload(explicit))
    BS_TUNING.validate_config(q, explicit, ident)
    key = BS_TUNING.equivalence_key(q, ident, explicit)
    assert key["prefill_variant"] == "v15_241_sk"
    winners = [
        c
        for _, c in BS_TUNING.choices(q, ident)
        if BS_TUNING.equivalence_key(q, ident, c) == key
    ]
    assert winners == [cfg]
    for candidate in (winners[0], explicit):
        lowering = _dense_lowering(q, candidate, device)
        assert resolve_prefill_128x256_flags(lowering) == (True, True)
        assert _streamk_workspace_bytes(q, candidate, ident) == sk
        assert _streamk_workspace_bytes(q, candidate, device) == sk
        memory = plan_memory_requirements(gemm.blockscaled.plan(q), candidate, device)
        assert memory.scratch_nbytes == offset + sk

    tight = replace(q, workspace_nbytes=offset + sk - 1)
    with pytest.raises(ValueError, match="workspace"):
        BS_TUNING.validate_config(tight, explicit, ident)
    for limited in (tight, replace(q, workspace_form="owned", workspace_nbytes=None)):
        BS_TUNING.validate_config(limited, cfg, ident)
        lowering = _dense_lowering(limited, cfg, device)
        assert lowering.prefill_streamk is False
        assert resolve_prefill_128x256_flags(lowering) == (False, False)
        assert _streamk_workspace_bytes(limited, cfg, device) == 0
        dp = replace(explicit, prefill_variant="v15_421_dp")
        assert BS_TUNING.equivalence_key(limited, ident, cfg) == (
            BS_TUNING.equivalence_key(limited, ident, dp)
        )
    memory = plan_memory_requirements(gemm.blockscaled.plan(tight), cfg, device)
    assert memory.scratch_nbytes == base
    assert not any(
        c.prefill_variant == "v15_241_sk" for _, c in BS_TUNING.choices(tight, ident)
    )
    with pytest.raises(ValueError, match="workspace"):
        BS_TUNING.validate_config(replace(q, workspace_nbytes=base - 1), cfg, ident)

    # Unfused SwiGLU reserves a BF16 activation before the packed layout.
    gated = replace(
        tight,
        source_activation="swiglu_bf16",
        workspace_nbytes=tight.workspace_nbytes + 2 * m * k,
    )
    BS_TUNING.validate_config(gated, cfg, ident)
    assert _streamk_workspace_bytes(gated, cfg, ident) == 0
    assert _streamk_workspace_bytes(gated, replace(cfg, fuse_swiglu=True), ident) == sk


def test_sm121_blockscaled_default_pins_v15_241_dp_and_preserves_streamk_choice() -> (
    None
):
    from b12x.gemm.blockscaled._preparation import (
        _dense_lowering,
        _streamk_workspace_bytes,
    )
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        _equivalence,
        quantized_expected_m,
        quantized_query,
    )

    detected_gb10 = SimpleNamespace(identity=GB10)

    # SK-eligible shape (4096x4096x16384) and non-SK shape (4096x8256x2560).
    for m, n, k, sk_eligible in (
        (4096, 4096, 16384, True),
        (4096, 8256, 2560, False),
    ):
        bq = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            expected_m=m,
            workspace_form="provided",
            workspace_nbytes=128 * 1024 * 1024,
            autotune_effort="default",
        )
        bcfg = BS_TUNING.default_config(bq, GB10)
        assert bcfg.mode == "quantized"
        assert bcfg.dense_config is None
        assert bcfg.prefill_variant is None

        lowering = _dense_lowering(bq, bcfg, detected_gb10)
        assert lowering.mma_tiler_mn == (128, 256)
        assert lowering.tile_k == 64
        assert resolve_prefill_128x256_flags(lowering) == (False, True)
        assert _streamk_workspace_bytes(bq, bcfg, detected_gb10) == 0

        inner = quantized_query(bq, expected_m=quantized_expected_m(bq))
        dense_default = DENSE_TUNING.config_payload(
            DENSE_TUNING.default_config(inner, GB10)
        )
        assert _equivalence(bq, GB10, bcfg)["prefill_variant"] == "v15_241_dp"

        for effort in ("default", "audit"):
            active = replace(bq, autotune_effort=effort)
            choices = [c for _, c in BS_TUNING.choices(active, GB10)]
            assert bcfg in choices
            explicit_default_pvs = {
                c.prefill_variant
                for c in choices
                if c.mode == "quantized" and c.dense_config == dense_default
            }
            # C_default deduplicates explicit (D_default, v15_241_dp) while
            # retaining v15_421_dp and (on SK-eligible shapes) v15_241_sk.
            assert "v15_241_dp" not in explicit_default_pvs
            assert "v15_421_dp" in explicit_default_pvs
            assert ("v15_241_sk" in explicit_default_pvs) is sk_eligible

    # SM103 (148 SMs) meets the same 128-SM threshold as high-SM SM120.
    # Both select (128, 256, 64) with automatic variant selection here.
    bq_sk = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4096,
        in_features=16384,
        padded_in_features=16384,
        out_features=4096,
        expected_m=4096,
        workspace_form="provided",
        workspace_nbytes=128 * 1024 * 1024,
        autotune_effort="default",
    )
    explicit_256_none = BlockscaledConfig(
        mode="quantized",
        dense_config=DENSE_TUNING.config_payload(
            _prefill_256_cfg(preserve_raster=True, prefill_variant=None)
        ),
        prefill_variant=None,
    )
    for dev in (SM120_170, SM120_188, SM103):
        bcfg_dev = BS_TUNING.default_config(bq_sk, dev)
        lowering_dev = _dense_lowering(bq_sk, bcfg_dev, SimpleNamespace(identity=dev))
        assert (*lowering_dev.mma_tiler_mn, lowering_dev.tile_k) == (128, 256, 64)
        assert lowering_dev.prefill_atom_241 is None
        assert lowering_dev.prefill_streamk is None
        assert bcfg_dev.prefill_variant is None
        eq_dev = _equivalence(bq_sk, dev, explicit_256_none)
        assert eq_dev["prefill_variant"] == "v15_241_sk"
    eq_none = _equivalence(bq_sk, None, explicit_256_none)
    assert eq_none["prefill_variant"] in ("v15_241_sk", "v15_421_dp")
    assert eq_none["prefill_variant"] != "v15_241_dp"


def test_sm120_dense_plan_streamk_fits_declared_workspace() -> None:
    from b12x.gemm._preparation import _configured_lowering

    device = DetectedDevice(ordinal=0, identity=SM120_170)
    q = _query(2048, 4096, 8192, expected_m=2048)
    sk = streamk_required_bytes(2048, 4096, 1, 8192, SM120_170.sm_count)
    assert sk > 0
    for form, limit, use_sk in (
        ("provided", None, True),
        ("provided", sk, True),
        ("provided", sk - 4, False),
        ("provided", 0, False),
        ("owned", None, False),
    ):
        active = replace(q, workspace_form=form, workspace_nbytes=limit)
        cfg = DENSE_TUNING.configure(active, device=SM120_170, search=False).default
        assert cfg.prefill_variant is None
        lowering = _configured_lowering(active, cfg, SM120_170)
        assert resolve_prefill_128x256_flags(lowering) == (use_sk, use_sk)
        memory = plan_memory_requirements(gemm.plan(active), cfg, device)
        assert memory.scratch_nbytes == (sk if use_sk else 0)
        key = DENSE_TUNING.equivalence_key(active, SM120_170, cfg)
        assert key["prefill_variant"] == ("v15_241_sk" if use_sk else "v15_421_dp")
        pinned = replace(cfg, prefill_variant="v15_241_sk")
        if use_sk:
            DENSE_TUNING.validate_config(active, pinned, SM120_170)
        else:
            assert lowering.prefill_streamk is False
            with pytest.raises(ValueError, match="workspace"):
                DENSE_TUNING.validate_config(active, pinned, SM120_170)


@pytest.mark.parametrize("output_mode", ["provided", "functional", "owned"])
def test_sm120_block_fp8_linear_streamk_workspace(output_mode):
    from b12x.gemm import block_fp8_linear as linear
    from b12x.gemm.block_fp8_linear._preparation import (
        _dense_lowering,
        _workspace_nbytes,
    )

    device = DetectedDevice(ordinal=0, identity=SM120_170)
    plan = linear.plan(
        linear.Caps(
            device="cpu",
            max_tokens=2048,
            out_features=4096,
            in_features=8192,
            block_size=(32, 32),
            output_mode=output_mode,
        )
    )
    q = plan.query
    cfg = plan.contract.configure(q, device=SM120_170).default
    lowering = _dense_lowering(q, cfg, SM120_170)
    memory = plan_memory_requirements(plan, cfg, device)
    if output_mode == "provided":
        assert resolve_prefill_128x256_flags(lowering) == (True, True)
        sk = streamk_required_bytes(2048, 4096, 1, 8192, SM120_170.sm_count)
        assert _workspace_nbytes(q, lowering) == sk > 0
        dp = replace(cfg, prefill_variant="v15_421_dp")
        base = plan_memory_requirements(plan, dp, device).scratch_nbytes
        assert memory.scratch_nbytes == base + sk
    else:
        assert lowering.prefill_streamk is False
        assert resolve_prefill_128x256_flags(lowering) == (False, False)
        assert _workspace_nbytes(q, lowering) == memory.scratch_nbytes == 0
        with pytest.raises(ValueError, match="workspace"):
            plan.contract.validate_config(
                q, replace(cfg, prefill_variant="v15_241_sk"), SM120_170
            )


def test_sm121_block_fp8_linear_contract_weight_block_sizes_and_alignment() -> None:
    from b12x.gemm.block_fp8_linear._tuning import (
        BlockFp8LinearQuery,
        TUNING as BLOCK_FP8_TUNING,
    )

    q_w32_aligned = BlockFp8LinearQuery(
        max_tokens=4096,
        in_features=4096,
        out_features=4096,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="provided",
        weight_block_size=32,
        autotune_effort="default",
    )
    cfg_w32_aligned = BLOCK_FP8_TUNING.configure(q_w32_aligned, device=GB10).default
    assert (
        cfg_w32_aligned.tile_m,
        cfg_w32_aligned.tile_n,
        cfg_w32_aligned.tile_k,
    ) == (128, 256, 64)
    assert cfg_w32_aligned.swap_ab is False
    assert cfg_w32_aligned.preserve_raster is True
    assert cfg_w32_aligned.prefill_variant == "v15_241_dp"

    q_w32_unaligned = BlockFp8LinearQuery(
        max_tokens=2048,
        in_features=2048,
        out_features=1284,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="provided",
        weight_block_size=32,
        autotune_effort="default",
    )
    cfg_w32_unaligned = BLOCK_FP8_TUNING.configure(q_w32_unaligned, device=GB10).default
    assert cfg_w32_unaligned.swap_ab is True
    assert cfg_w32_unaligned.tile_n != 256

    q_w128 = BlockFp8LinearQuery(
        max_tokens=4096,
        in_features=4096,
        out_features=4096,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="provided",
        weight_block_size=128,
        autotune_effort="default",
    )
    cfg_w128 = BLOCK_FP8_TUNING.configure(q_w128, device=GB10).default
    assert cfg_w128.tile_n != 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sm120_dense_zero_scratch_and_blockscaled_streamk_execution() -> None:
    from b12x._lib.dense_gemm._prefill_128x256 import STREAMK_LOCKS_BYTES
    from b12x.gemm.blockscaled._a16 import _layout
    from ._blockscaled import prepared

    device = require_b12x()
    ident = detect_device(device).identity
    if ident.compute_capability != (12, 0) or ident.sm_count < 128:
        pytest.skip("Requires high-SM SM120")
    m, n, k = 2048, 4096, 8192
    sk = streamk_required_bytes(m, n, 1, k, ident.sm_count)
    if not sk:
        pytest.skip("No Stream-K tail on this SM count")

    # Small integers are exact through both MXFP8 activation paths.
    def operand(rows):
        values = torch.randint(-1, 2, (rows, k), dtype=torch.int8, device=device)
        scales = torch.full((rows, k // 32), 127, dtype=torch.uint8, device=device)
        return pack_mxfp8_linear_weight(values.to(torch.float8_e4m3fn), scales)

    a = operand(m).weight
    weight = operand(n)
    b = weight.weight
    x = a.values.to(torch.bfloat16)
    ref = (x.float() @ b.values.float().T).to(torch.bfloat16)
    lhs = (a.values.view(m, k, 1), a.scale_mma)
    rhs = (b.values.view(n, k, 1), b.scale_mma)
    out = torch.empty_like(ref)
    empty = torch.empty(0, dtype=torch.float32, device=device)
    plan = gemm.plan(_query(m, n, k, expected_m=m, workspace_nbytes=0))

    def prepare_dense(state):
        return PreparedCall(
            run=lambda: state.run(
                *lhs, *rhs, None, out.unsqueeze(-1), empty, torch.bfloat16, None
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.configure_scratch_limit(0)
        session.prepare((plan.request(name="dense_dp", prepare_call=prepare_dense),))
        assert plan.prepared.state.core.lowering.prefill_streamk is False
        out.fill_(float("nan"))
        gemm.mm(lhs, rhs, out=out.unsqueeze(-1), workspace=empty, plan=plan)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    offset = _layout(m, n, k, False, split_k=1)[2]
    ws = torch.empty(offset + sk, dtype=torch.uint8, device=device)
    with prepared(x, weight, out=out, workspace=ws, expected_m=m) as packed:
        state = packed.prepared.state
        assert state.config.dense_config is None
        assert resolve_prefill_128x256_flags(state.dense.lowering) == (True, True)
        assert state.required_workspace == ws.numel()
        out.fill_(float("nan"))
        ws.fill_(255)
        gemm.blockscaled.mm(x, weight, out=out, workspace=ws, plan=packed)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        # A silent DP fallback would leave the poisoned partials untouched.
        assert (ws[offset:-STREAMK_LOCKS_BYTES] != 255).any()


def _mxfp8_fp32_ref(a_vals, a_scales, b_vals, b_scales, alpha=1.0):
    a_deq = a_vals.float() * torch.ldexp(
        torch.ones_like(a_scales, dtype=torch.float32), a_scales.int() - 127
    ).repeat_interleave(32, dim=-1)
    b_deq = b_vals.float() * torch.ldexp(
        torch.ones_like(b_scales, dtype=torch.float32), b_scales.int() - 127
    ).repeat_interleave(32, dim=-1)
    return (a_deq @ b_deq.T * alpha).to(torch.bfloat16)


@pytest.mark.parametrize(
    ("m", "n", "k", "want_raster", "alpha_mode", "output_mode"),
    [
        (2049, 8256, 2560, False, "unit", "provided"),
        (3073, 3792, 4096, True, "unit", "provided"),
        (4096, 6208, 2048, True, "tensor", "provided"),
        (4096, 4096, 12288, True, "unit", "functional"),
    ],
)
def test_sm121_prefill_128x256_default_cudagraph_nan_and_fp32_parity(
    m: int,
    n: int,
    k: int,
    want_raster: bool,
    alpha_mode: str,
    output_mode: str,
) -> None:
    device = require_b12x()
    ident = detect_device(device).identity
    if ident.compute_capability != (12, 1):
        pytest.skip("SM121 Prefill128x256 default GPU parity test requires SM121")

    q = _query(
        m,
        n,
        k,
        expected_m=m,
        entry_point="gemm.mm",
        alpha_mode=alpha_mode,
        output_mode=output_mode,
        workspace_form="provided",
        workspace_nbytes=0,
        autotune_effort="off",
    )
    cfg = DENSE_TUNING.default_config(q, ident)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 256, 64)
    assert cfg.preserve_raster is want_raster
    assert cfg.prefill_variant == "v15_241_dp"

    gen = torch.Generator(device=device).manual_seed(20261213 + m + n + k)
    a_vals = (torch.randn((m, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    b_vals = (torch.randn((n, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    a_scales = torch.randint(
        125, 130, (m, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    b_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    a = pack_mxfp8_linear_weight(a_vals, a_scales).weight
    b = pack_mxfp8_linear_weight(b_vals, b_scales).weight
    alpha_val = 0.75 if alpha_mode == "tensor" else 1.0
    alpha = (
        torch.tensor([alpha_val], dtype=torch.float32, device=device)
        if alpha_mode == "tensor"
        else None
    )
    ref = _mxfp8_fp32_ref(a_vals, a_scales, b_vals, b_scales, alpha=alpha_val)
    ws = torch.empty((0,), dtype=torch.float32, device=device)

    plan = gemm.plan(q)
    out_eager = (
        torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16, device=device)
        if output_mode == "provided"
        else None
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=12
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="sm121_default_p256",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            a.values.view(m, k, 1),
                            a.scale_mma,
                            b.values.view(n, k, 1),
                            b.scale_mma,
                            alpha,
                            out_eager,
                            ws,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(a.values, a.scale_mma, b.values, b.scale_mma, ws)
                        + (() if out_eager is None else (out_eager,))
                        + (() if alpha is None else (alpha,)),
                    ),
                ),
            )
        )
        res_eager = gemm.mm(
            (a.values.view(m, k, 1), a.scale_mma),
            (b.values.view(n, k, 1), b.scale_mma),
            out=out_eager,
            alpha=alpha,
            workspace=ws,
            plan=plan,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(res_eager).all()
        torch.testing.assert_close(res_eager[:, :, 0], ref, atol=0.25, rtol=2e-2)

        if output_mode == "provided":
            out_graph = torch.full(
                (m, n, 1), float("nan"), dtype=torch.bfloat16, device=device
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gemm.mm(
                    (a.values.view(m, k, 1), a.scale_mma),
                    (b.values.view(n, k, 1), b.scale_mma),
                    out=out_graph,
                    alpha=alpha,
                    workspace=ws,
                    plan=plan,
                )
            out_graph.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out_graph).all()
            torch.testing.assert_close(out_graph[:, :, 0], ref, atol=0.25, rtol=2e-2)
            assert torch.equal(out_graph, res_eager)


def test_sm121_prefill_128x256_blockscaled_default_and_partial_live_m_parity() -> None:
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._preparation import (
        _dense_lowering,
        _streamk_workspace_bytes,
    )

    device = require_b12x()
    detected = detect_device(device)
    ident = detected.identity
    if ident.compute_capability != (12, 1):
        pytest.skip("SM121 blockscaled default GPU parity test requires SM121")

    max_m, live_m, n, k = 4096, 2048, 8256, 2560
    gen = torch.Generator(device=device).manual_seed(999)
    x_bf16 = (torch.randn((max_m, k), device=device, generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w_vals = (torch.randn((n, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    w_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    weight = blockscaled.pack_weight(w_vals, w_scales, recipe="mxfp8")
    w_deq = w_vals.float() * torch.ldexp(
        torch.ones_like(w_scales, dtype=torch.float32), w_scales.int() - 127
    ).repeat_interleave(32, dim=-1)

    out_full = torch.full((max_m, n), float("nan"), dtype=torch.bfloat16, device=device)
    out_part = torch.full(
        (live_m, n), float("nan"), dtype=torch.bfloat16, device=device
    )
    ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    bq = blockscaled.query_from_call(
        x_bf16,
        weight,
        out=out_full,
        workspace=ws,
    )
    bcfg = BS_TUNING.default_config(bq, ident)
    lowering = _dense_lowering(bq, bcfg, detected)
    assert lowering.mma_tiler_mn == (128, 256)
    assert lowering.tile_k == 64
    assert lowering.policy.preserve_raster is True
    assert resolve_prefill_128x256_flags(lowering) == (False, True)
    assert _streamk_workspace_bytes(bq, bcfg, detected) == 0

    pl = blockscaled.plan(bq)
    with PreparationSession(
        device=device, autotune=False, compile_workers=12
    ) as session:
        session.prepare(
            (
                pl.request(
                    name="sm121_bs_default_p256",
                    prepare_call=lambda _st: PreparedCall(
                        run=lambda: blockscaled.mm(
                            x_bf16, weight, out=out_full, workspace=ws, plan=pl
                        ),
                        owners=(x_bf16, out_full, ws),
                    ),
                ),
            )
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            blockscaled.mm(x_bf16, weight, out=out_full, workspace=ws, plan=pl)
        out_full.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_full).all()
        ref_full = (x_bf16.float() @ w_deq.T).to(torch.bfloat16)
        cos_full = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), ref_full.float().flatten(), dim=0
        ).item()
        assert cos_full > 0.999

        # Partial live M (2048 out of 4096 capacity) on the same prepared plan.
        blockscaled.mm(x_bf16[:live_m], weight, out=out_part, workspace=ws, plan=pl)
        torch.cuda.synchronize()
        assert torch.isfinite(out_part).all()
        cos_part = torch.nn.functional.cosine_similarity(
            out_part.float().flatten(), ref_full[:live_m].float().flatten(), dim=0
        ).item()
        assert cos_part > 0.999
