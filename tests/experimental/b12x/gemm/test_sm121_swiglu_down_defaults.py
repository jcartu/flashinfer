"""SM121 default-configuration tests for fused SwiGLU+MXFP8 down projection."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from b12x.gemm import blockscaled
from b12x.gemm.blockscaled._epilogues import (
    SWIGLU_DOWN_COMPONENT,
    SWIGLU_DOWN_CONTRACT,
    SwiGLUDownQuery,
    SwiGLUDownState,
    _is_exact_inplace_alias,
    _resolve_swiglu_down_policy,
    _swiglu_down_uses_128x256,
    _tensors_overlap,
    swiglu_down_streamk_bytes,
)
from b12x.preparation import (
    BackendConfig,
    DetectedDevice,
    DeviceIdentity,
    plan_memory_requirements,
)
from b12x.testing.reference.helpers import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="NVIDIA RTX 5090",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=148,
    product_name="NVIDIA B300",
)
_SM89 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(8, 9),
    sm_count=128,
    product_name="NVIDIA RTX 4090",
)


def _query(
    *,
    rows: int = 2048,
    width: int | None = None,
    padded_k: int = 12288,
    out_features: int = 4096,
    residual_capable: bool = False,
    write_scale_rows: bool = False,
) -> SwiGLUDownQuery:
    return SwiGLUDownQuery(
        rows=rows,
        width=padded_k if width is None else width,
        padded_k=padded_k,
        out_features=out_features,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=residual_capable,
        write_scale_rows=write_scale_rows,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        # Exact lower corner (rows=1536, K=12288, N=2048).
        {
            "rows": 1536,
            "padded_k": 12288,
            "out_features": 2048,
        },
        # High-remainder 48-SM tile grid (143 tiles, mod 48 == 47).
        {
            "rows": 1664,
            "padded_k": 12288,
            "out_features": 2816,
        },
        # Production dense MLP geometries.
        {
            "rows": 2048,
            "padded_k": 12288,
            "out_features": 4096,
        },
        {
            "rows": 4096,
            "padded_k": 14336,
            "out_features": 4096,
        },
        {
            "rows": 2048,
            "padded_k": 16384,
            "out_features": 5120,
        },
        {
            "rows": 2048,
            "padded_k": 18432,
            "out_features": 7168,
        },
        {
            "rows": 8192,
            "padded_k": 18432,
            "out_features": 7168,
        },
        {
            "rows": 2048,
            "padded_k": 24576,
            "out_features": 6144,
        },
        # Exact upper corners.
        {
            "rows": 8192,
            "padded_k": 12288,
            "out_features": 8192,
            "write_scale_rows": True,
        },
        {
            "rows": 8192,
            "padded_k": 24576,
            "out_features": 8192,
        },
    ],
)
def test_sm121_admitted_swiglu_down_defaults(kwargs) -> None:
    query = _query(residual_capable=False, **kwargs)
    cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert cfg == BackendConfig(backend="cutedsl_128x256_k64_raster_dp")
    SWIGLU_DOWN_CONTRACT.validate_config(query, cfg, _SM121)
    assert cfg in tuple(
        c for _, c in SWIGLU_DOWN_CONTRACT.eligible_plan(query, _SM121).candidates
    )
    assert (
        swiglu_down_streamk_bytes(
            query.rows,
            query.out_features,
            query.padded_k,
            _SM121.sm_count,
            cfg.backend,
        )
        == 0
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": 1536, "padded_k": 12288, "out_features": 2048},
        {"rows": 2048, "padded_k": 12288, "out_features": 4096},
        {"rows": 4096, "padded_k": 14336, "out_features": 4096},
        {"rows": 2048, "padded_k": 16384, "out_features": 5120},
        {"rows": 2048, "padded_k": 18432, "out_features": 7168},
        {"rows": 8192, "padded_k": 18432, "out_features": 7168},
        {"rows": 2048, "padded_k": 24576, "out_features": 6144},
        {"rows": 8192, "padded_k": 24576, "out_features": 8192},
    ],
)
def test_sm121_residual_capable_stays_on_cutedsl(kwargs) -> None:
    query = _query(residual_capable=True, **kwargs)
    cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert cfg == BackendConfig(backend="cutedsl")
    SWIGLU_DOWN_CONTRACT.validate_config(query, cfg, _SM121)


@pytest.mark.parametrize(
    "kwargs",
    [
        # Rows outside [1536, 8192].
        {"rows": 128, "padded_k": 12288, "out_features": 4096},
        {"rows": 1024, "padded_k": 12288, "out_features": 4096},
        {"rows": 1535, "padded_k": 12288, "out_features": 4096},
        {"rows": 8193, "padded_k": 12288, "out_features": 4096},
        # padded_k outside [12288, 24576] or not divisible by 128.
        {"rows": 2048, "padded_k": 8192, "out_features": 4096},
        {"rows": 2048, "padded_k": 9216, "out_features": 7168},
        {"rows": 2048, "padded_k": 12160, "out_features": 4096},
        {"rows": 2048, "padded_k": 24704, "out_features": 4096},
        {"rows": 2048, "width": 12352, "padded_k": 12352, "out_features": 4096},
        # out_features outside [2048, 8192].
        {"rows": 2048, "padded_k": 12288, "out_features": 1920},
        {"rows": 2048, "padded_k": 12288, "out_features": 8320},
        # Small shared-expert geometry.
        {"rows": 2048, "padded_k": 2048, "out_features": 7168},
    ],
)
def test_sm121_boundary_exclusions_keep_cutedsl_default(kwargs) -> None:
    query = _query(residual_capable=False, **kwargs)
    cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert cfg == BackendConfig(backend="cutedsl")
    SWIGLU_DOWN_CONTRACT.validate_config(query, cfg, _SM121)


@pytest.mark.parametrize(
    ("device", "promoted"),
    [
        (_SM121, True),
        (SimpleNamespace(identity=_SM121), True),
        (_SM120, False),
        (_SM103, False),
        (_SM89, False),
        (None, False),
        (SimpleNamespace(), False),
        (SimpleNamespace(compute_capability=None, identity=None), False),
    ],
)
def test_architecture_isolation_and_defensive_device_handling(device, promoted) -> None:
    query = _query(rows=2048, padded_k=18432, out_features=7168, residual_capable=False)
    expected = (
        BackendConfig(backend="cutedsl_128x256_k64_raster_dp")
        if promoted
        else BackendConfig(backend="cutedsl")
    )
    assert SWIGLU_DOWN_CONTRACT.default_config(query, device) == expected


@pytest.mark.parametrize(
    ("rows", "padded_k", "out_features", "residual_capable"),
    [
        (1536, 12288, 2048, False),
        (2048, 18432, 7168, False),
        (2048, 18432, 7168, True),
        (2048, 8192, 4096, False),
    ],
)
def test_sm121_choices_and_eligible_plan_unpruned(
    rows, padded_k, out_features, residual_capable
) -> None:
    query = _query(
        rows=rows,
        padded_k=padded_k,
        out_features=out_features,
        residual_capable=residual_capable,
    )
    assert SWIGLU_DOWN_CONTRACT.candidate_contract_version == 3
    assert tuple(SWIGLU_DOWN_CONTRACT.choices(query, _SM121)) == tuple(
        SWIGLU_DOWN_CONTRACT.choices(query, _SM120)
    )

    sm121_cfgs = tuple(
        cfg for _, cfg in SWIGLU_DOWN_CONTRACT.eligible_plan(query, _SM121).candidates
    )
    sm120_cfgs = tuple(
        cfg for _, cfg in SWIGLU_DOWN_CONTRACT.eligible_plan(query, _SM120).candidates
    )
    assert sm121_cfgs == sm120_cfgs
    assert BackendConfig(backend="cutedsl_128x256_k64_raster") in sm121_cfgs
    assert BackendConfig(backend="cutedsl_128x256_k64_raster_dp") in sm121_cfgs

    default_cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM121)
    assert default_cfg in sm121_cfgs
    SWIGLU_DOWN_CONTRACT.validate_config(query, default_cfg, _SM121)


def test_sm120_swiglu_down_default_needs_no_streamk_scratch() -> None:
    query = _query(rows=2048, out_features=4096, padded_k=12288)
    device = DetectedDevice(ordinal=0, identity=_SM120)
    plan = blockscaled.plan_swiglu_down(query, device=torch.device("cpu"))
    cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM120)
    assert cfg == BackendConfig(backend="cutedsl")
    shape = (query.rows, query.out_features, query.padded_k, _SM120.sm_count)
    dense, _, policy = _resolve_swiglu_down_policy(*shape, tactic=cfg.backend)
    assert dense.mma_tiler_mn != (128, 256)
    assert not dense.swap_ab and policy.split_k_slices == 1
    assert _swiglu_down_uses_128x256(*shape, tactic=cfg.backend) is False
    assert plan_memory_requirements(plan, cfg, device).scratch_nbytes == 0

    for tactic in (
        "cutedsl_128x256_k64",
        "cutedsl_128x256_k64_raster",
        "cutedsl_128x256_k64_raster_dp",
    ):
        explicit = BackendConfig(backend=tactic)
        SWIGLU_DOWN_CONTRACT.validate_config(query, explicit, _SM120)
        dense, tile_k, _ = _resolve_swiglu_down_policy(*shape, tactic=tactic)
        assert (*dense.mma_tiler_mn, tile_k) == (128, 256, 64)
        assert _swiglu_down_uses_128x256(*shape, tactic=tactic) is True
        scratch = plan_memory_requirements(plan, explicit, device).scratch_nbytes
        if tactic == "cutedsl_128x256_k64_raster_dp":
            assert scratch == 0
        else:
            assert scratch > 0


def test_sm120_blockscaled_mm_and_wo_keep_128x256_prefill() -> None:
    from b12x.gemm.blockscaled._preparation import _dense_lowering
    from b12x.gemm.blockscaled._tuning import TUNING as BS_TUNING, BlockscaledQuery
    from b12x.gemm.wo_projection._tuning import TUNING as WO_TUNING, WoProjectionQuery

    device = DetectedDevice(ordinal=0, identity=_SM120)
    mm = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4096,
        out_features=7168,
        in_features=8192,
        padded_in_features=8192,
        expected_m=4096,
    )
    lowering = _dense_lowering(mm, BS_TUNING.default_config(mm, _SM120), device)
    assert (*lowering.mma_tiler_mn, lowering.tile_k) == (128, 256, 64)

    wo = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=4096,
        groups=8,
        group_width=5120,
        rank=1024,
        hidden=7168,
        operation="prequantized",
    )
    cfg = WO_TUNING.default_config(wo, _SM120)
    WO_TUNING.validate_config(wo, cfg, _SM120)
    assert (cfg.wo_a_mma_tiler_mn, cfg.wo_a_tile_k) == ((128, 256), 64)
    assert (cfg.wo_b_mma_tiler_mn, cfg.wo_b_tile_k) == ((128, 256), 64)


def test_sm120_swiglu_down_k64_raster_admitted_for_k64_aligned_shapes() -> None:
    query = _query(rows=2048, padded_k=12288 + 64, out_features=4096)
    choices = {cfg.backend for _, cfg in SWIGLU_DOWN_CONTRACT.choices(query, _SM120)}
    assert "cutedsl_128x128_k64_raster" in choices
    assert "cutedsl_128x256_k64_raster" not in choices
    default_cfg = SWIGLU_DOWN_CONTRACT.default_config(query, _SM120)
    SWIGLU_DOWN_CONTRACT.validate_config(query, default_cfg, _SM120)


def test_streamk_bytes_zero_for_dp_tactic_and_nonzero_for_streamk_tactic() -> None:
    for rows, out_features, padded_k in [
        (2048, 4096, 12288),
        (1664, 2816, 12288),
        (2048, 7168, 18432),
    ]:
        assert (
            swiglu_down_streamk_bytes(
                rows,
                out_features,
                padded_k,
                _SM121.sm_count,
                tactic="cutedsl_128x256_k64_raster_dp",
            )
            == 0
        )
        assert (
            swiglu_down_streamk_bytes(
                rows,
                out_features,
                padded_k,
                _SM121.sm_count,
                tactic="cutedsl_128x256_k64_raster",
            )
            > 0
        )


def test_tensors_overlap_handles_views_slices_and_disjoint_storage() -> None:
    buf = torch.empty((16, 32), dtype=torch.bfloat16)
    a = buf[:8]
    b_disjoint = buf[8:]
    b_overlap = buf[4:12]
    b_view = a.view(8, 32)
    b_same_slice = buf[:8]
    b_broadcast = a[:1].expand(8, 32)
    b_other = torch.empty((8, 32), dtype=torch.bfloat16)

    assert _tensors_overlap(a, a) is True
    assert _tensors_overlap(a, b_view) is True
    assert _tensors_overlap(a, b_same_slice) is True
    assert _tensors_overlap(a, b_overlap) is True
    assert _tensors_overlap(a, b_broadcast) is True
    assert _tensors_overlap(a, b_disjoint) is False
    assert _tensors_overlap(a, b_other) is False
    assert _tensors_overlap(a[:0], a) is False

    # Exact element-for-element alias checks.
    assert _is_exact_inplace_alias(a, a) is True
    assert _is_exact_inplace_alias(a, b_view) is True
    assert _is_exact_inplace_alias(a, b_same_slice) is True
    assert _is_exact_inplace_alias(a, b_overlap) is False
    assert _is_exact_inplace_alias(a, b_disjoint) is False
    assert _is_exact_inplace_alias(a, b_broadcast) is False
    assert _is_exact_inplace_alias(a, a.view(torch.int16)) is False
    sq = torch.empty((8, 8), dtype=torch.bfloat16)
    assert _is_exact_inplace_alias(sq, sq.t()) is False

    # Exact 2D row-strided disjointness: buf[::513] occupies rows {0, 513},
    # disjoint from buf[1:513] (rows 1..512), but overlaps buf[1:514] (row 513),
    # buf[0:512] (row 0), and interleaved buf[::2] vs buf[1:513].
    big = torch.empty((1026, 32), dtype=torch.bfloat16)
    assert _tensors_overlap(big[1:513], big[::513]) is False
    assert _tensors_overlap(big[::513], big[1:513]) is False
    assert _tensors_overlap(big[1:514], big[::513]) is True
    assert _tensors_overlap(big[0:512], big[::513]) is True
    assert _tensors_overlap(big[1:513], big[::2]) is True


def test_swiglu_down_state_run_overlap_rules_fused_and_unfused_cpu() -> None:
    """Shifted overlap raises on both fused and unfused paths; exact in-place succeeds only when fused."""
    rows, width, padded_k, out_features = 1536, 128, 128, 128
    query = _query(
        rows=rows,
        width=width,
        padded_k=padded_k,
        out_features=out_features,
        residual_capable=True,
        write_scale_rows=False,
    )
    gate_up = torch.empty((rows, 2 * width), dtype=torch.bfloat16)
    vals = torch.empty((rows, padded_k), dtype=torch.float8_e4m3fn)
    smma = torch.empty(
        (1, (rows + 127) // 128, padded_k // 128, 32, 4, 4), dtype=torch.uint8
    )
    w_vals = torch.empty((out_features, padded_k), dtype=torch.float8_e4m3fn)
    w_mma = torch.empty(
        (1, out_features // 128, padded_k // 128, 32, 4, 4), dtype=torch.uint8
    )
    alpha_one = torch.ones((1,), dtype=torch.float32)

    def _make_state(*, has_fused: bool):
        calls: list[str] = []

        def _quant(*_args, **_kwargs):
            calls.append("quant")

        def _dense(*_args, **_kwargs):
            calls.append("dense")

        def _dense_res(*_args, **_kwargs):
            calls.append("dense_residual")

        state = SwiGLUDownState(
            query=query,
            device=torch.device("cpu"),
            swiglu_quant=_quant,
            dense=_dense,
            dense_residual=_dense_res if has_fused else None,
            alpha_one=alpha_one,
            writes_scale_rows=False,
            uses_128x256=not has_fused,
        )
        return state, calls

    # 1. Shifted overlap buf[:1536] vs buf[128:] must raise on BOTH fused and unfused paths
    # before invoking any kernel or modifying storage.
    shifted_buf = torch.randn((1664, out_features), dtype=torch.bfloat16)
    shifted_before = shifted_buf.clone()
    for has_fused in (True, False):
        state, calls = _make_state(has_fused=has_fused)
        with pytest.raises(
            ValueError, match="exact element-for-element in-place aliases"
        ):
            state.run(
                gate_up,
                vals,
                None,
                smma,
                w_vals,
                w_mma,
                shifted_buf[128:],
                residual=shifted_buf[:1536],
            )
        assert calls == []
        assert torch.equal(shifted_buf, shifted_before)

    # 2. Exact in-place alias (same object and distinct identical-slice view) succeeds when fused
    # and raises on unfused.
    inplace_buf = torch.randn((rows, out_features), dtype=torch.bfloat16)
    for out_view, res_view in (
        (inplace_buf, inplace_buf),
        (inplace_buf[:rows], inplace_buf[:rows]),
    ):
        fused_state, fused_calls = _make_state(has_fused=True)
        fused_state.run(
            gate_up, vals, None, smma, w_vals, w_mma, out_view, residual=res_view
        )
        assert fused_calls == ["quant", "dense_residual"]

        unfused_state, unfused_calls = _make_state(has_fused=False)
        with pytest.raises(ValueError, match="SwiGLUDown in-place residual requires"):
            unfused_state.run(
                gate_up, vals, None, smma, w_vals, w_mma, out_view, residual=res_view
            )
        assert unfused_calls == []

    # 3. Disjoint slices succeed on both fused and unfused paths.
    disjoint_buf = torch.zeros((2 * rows, out_features), dtype=torch.bfloat16)
    fused_state, fused_calls = _make_state(has_fused=True)
    fused_state.run(
        gate_up,
        vals,
        None,
        smma,
        w_vals,
        w_mma,
        disjoint_buf[:rows],
        residual=disjoint_buf[rows:],
    )
    assert fused_calls == ["quant", "dense_residual"]

    unfused_state, unfused_calls = _make_state(has_fused=False)
    unfused_state.run(
        gate_up,
        vals,
        None,
        smma,
        w_vals,
        w_mma,
        disjoint_buf[:rows],
        residual=disjoint_buf[rows:],
    )
    assert unfused_calls == ["quant", "dense"]

    # Non-contiguous output (including strided views like buf[::513] paired with
    # disjoint residual buf[1:513], or without residual) must be rejected before
    # quantization or DenseGemm dispatch on both fused and unfused paths so the
    # packed DenseGemm output layout cannot overwrite neighboring rows.
    strided_buf = torch.randn(rows + 512, out_features, dtype=torch.bfloat16)
    strided_before = strided_buf.clone()
    noncontig_out = strided_buf[::513] if rows == 2 else strided_buf[rows::2]
    if noncontig_out.shape[0] != rows:
        strided_buf = torch.randn(3 * rows, out_features, dtype=torch.bfloat16)
        strided_before = strided_buf.clone()
        noncontig_out = strided_buf[rows::2]
    assert not noncontig_out.is_contiguous()
    for has_fused in (True, False):
        state, calls = _make_state(has_fused=has_fused)
        for res in (None, strided_buf[:rows]):
            with pytest.raises(ValueError, match="requires a contiguous output tensor"):
                state.run(
                    gate_up,
                    vals,
                    None,
                    smma,
                    w_vals,
                    w_mma,
                    noncontig_out,
                    residual=res,
                )
        assert calls == []
        assert torch.equal(strided_buf, strided_before)

    # Also test the exact buf[::513] output vs buf[1:513] residual 2-row geometry.
    buf_514 = torch.randn(514, out_features, dtype=torch.bfloat16)
    buf_514_before = buf_514.clone()
    out_513 = buf_514[::513]
    res_513 = buf_514[1:3]
    assert out_513.shape == (2, out_features) and not out_513.is_contiguous()
    gate_up_2 = torch.zeros(2, 2 * padded_k, dtype=torch.bfloat16)
    vals_2 = torch.zeros(2, padded_k, dtype=torch.float8_e4m3fn)
    smma_2 = torch.zeros(1, 1, padded_k // 128, 32, 4, 4, dtype=torch.uint8)
    for has_fused in (True, False):
        state, calls = _make_state(has_fused=has_fused)
        with pytest.raises(ValueError, match="requires a contiguous output tensor"):
            state.run(
                gate_up_2,
                vals_2,
                None,
                smma_2,
                w_vals,
                w_mma,
                out_513,
                residual=res_513,
            )
        assert calls == []
        assert torch.equal(buf_514, buf_514_before)

    # Disjoint row-strided residual with contiguous output must still succeed
    # (falling back to unfused dense + add_ without corrupting other rows).
    strided_res_buf = torch.randn(3 * rows, out_features, dtype=torch.bfloat16)
    contig_out = strided_res_buf[:rows]
    strided_res = strided_res_buf[rows::2]
    assert contig_out.is_contiguous() and not strided_res.is_contiguous()
    for has_fused in (True, False):
        state, calls = _make_state(has_fused=has_fused)
        state.run(
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma,
            contig_out,
            residual=strided_res,
        )
        assert calls == ["quant", "dense"]


def _make_swiglu_down_inputs(
    rows: int, width: int, padded_k: int, out_features: int, seed: int
):
    from b12x.gemm._shared.wo_mxfp8 import quantize_mxfp8_rows_torch

    torch.manual_seed(seed)
    w_bf = (
        torch.randn(out_features, padded_k, device="cuda", dtype=torch.bfloat16)
        / padded_k**0.5
    )
    w_q = quantize_mxfp8_rows_torch(w_bf, retain_scale_rows=True)
    w_mma_phys = w_q.scale_mma.permute(5, 2, 4, 0, 1, 3).contiguous()
    gate_up = (
        torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16) / 4.0
    ).contiguous()
    vals = torch.empty((rows, padded_k), device="cuda", dtype=torch.float8_e4m3fn)
    smma = torch.empty(
        (1, (rows + 127) // 128, padded_k // 128, 32, 4, 4),
        device="cuda",
        dtype=torch.uint8,
    )
    return w_bf, w_q.values, w_mma_phys, gate_up, vals, smma


@pytest.mark.parametrize(
    ("rows", "out_features", "padded_k"),
    [
        # Exact lower corner (96 tiles, 96 % 48 == 0).
        (1536, 2048, 12288),
        # Non-48-divisible tile grid (256 tiles, 256 % 48 == 16).
        (2048, 4096, 12288),
    ],
)
def test_gpu_default_dp_selection_zero_scratch_parity_and_cudagraph(
    rows: int,
    out_features: int,
    padded_k: int,
) -> None:
    require_b12x()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    cc = torch.cuda.get_device_capability()
    width = padded_k
    w_bf, w_vals, w_mma_phys, gate_up, vals, smma = _make_swiglu_down_inputs(
        rows, width, padded_k, out_features, seed=930 + rows
    )

    query = _query(
        rows=rows,
        width=width,
        padded_k=padded_k,
        out_features=out_features,
        residual_capable=False,
        write_scale_rows=False,
    )
    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    default_plan = blockscaled.plan_swiglu_down(query, device=cuda_dev)
    ref_plan = dc_replace(
        blockscaled.plan_swiglu_down(query, device=cuda_dev),
        override=BackendConfig(backend="cutedsl"),
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False, compile_workers=4) as sess:
        # Tight 0 B scratch limit must succeed for the SM121 DP default.
        sess.configure_scratch_limit(0)
        sess.prepare(
            (
                default_plan.request(name="default", prepare_call=noop),
                ref_plan.request(name="ref", prepare_call=noop),
            )
        )
        assert default_plan.memory_requirements().scratch_nbytes == 0
        default_state = require_prepared(default_plan, SWIGLU_DOWN_COMPONENT, cuda_dev)
        ref_state = require_prepared(ref_plan, SWIGLU_DOWN_COMPONENT, cuda_dev)
        if cc == (12, 1):
            assert default_state.uses_128x256 is True
        else:
            assert default_state.uses_128x256 is False

        out_default = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out_ref = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )

        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_default,
        )
        ref_state.run(
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_ref,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        cos_base = F.cosine_similarity(
            out_default.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos_base >= 0.999

        gate = gate_up[:, :width].float()
        up = gate_up[:, width:].float()
        fp32_ref = (F.silu(gate) * up).to(torch.bfloat16).float() @ w_bf.float().T
        cos_fp32 = F.cosine_similarity(
            out_default.float().flatten(), fp32_ref.flatten(), dim=0
        ).item()
        assert cos_fp32 >= 0.995

        # Passing an unused workspace tensor to the DP default must stay bit-safe.
        dummy_ws = torch.empty(1024, device="cuda", dtype=torch.uint8)
        out_with_ws = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_with_ws,
            streamk_workspace=dummy_ws,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_with_ws, out_default)

        # Capture CUDAGraph, mutate inputs and poison output, replay and verify parity.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.run_swiglu_down(
                default_plan,
                gate_up,
                vals,
                None,
                smma,
                w_vals,
                w_mma_phys,
                out_default,
            )

        gate_up.copy_(torch.randn_like(gate_up) / 4.0)
        out_default.fill_(float("nan"))
        out_ref.fill_(float("nan"))

        graph.replay()
        ref_state.run(
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_ref,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_default).all()
        cos_replay = F.cosine_similarity(
            out_default.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos_replay >= 0.999
        graph.reset()


def test_gpu_residual_capable_inplace_default_and_128x256_overlap_rejection() -> None:
    require_b12x()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    rows, width, padded_k, out_features = 1536, 12288, 12288, 2048
    w_bf, w_vals, w_mma_phys, gate_up, vals, smma = _make_swiglu_down_inputs(
        rows, width, padded_k, out_features, seed=941
    )
    residual_init = (
        torch.randn(rows, out_features, device="cuda", dtype=torch.bfloat16) / 4.0
    ).contiguous()

    query = _query(
        rows=rows,
        width=width,
        padded_k=padded_k,
        out_features=out_features,
        residual_capable=True,
        write_scale_rows=False,
    )
    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    default_plan = blockscaled.plan_swiglu_down(query, device=cuda_dev)
    override_sk_plan = dc_replace(
        blockscaled.plan_swiglu_down(query, device=cuda_dev),
        override=BackendConfig(backend="cutedsl_128x256_k64_raster"),
    )
    override_dp_plan = dc_replace(
        blockscaled.plan_swiglu_down(query, device=cuda_dev),
        override=BackendConfig(backend="cutedsl_128x256_k64_raster_dp"),
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                default_plan.request(name="default", prepare_call=noop),
                override_sk_plan.request(name="override_sk", prepare_call=noop),
                override_dp_plan.request(name="override_dp", prepare_call=noop),
            )
        )
        default_state = require_prepared(default_plan, SWIGLU_DOWN_COMPONENT, cuda_dev)
        assert default_state.uses_128x256 is False
        assert default_state.dense_residual is not None
        assert default_plan.memory_requirements().scratch_nbytes == 0

        # Out-of-place reference vs in-place (output is residual) on default plan.
        out_oop = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out_inplace = residual_init.clone()
        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_oop,
            residual=residual_init,
        )
        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_inplace,
            residual=out_inplace,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_inplace).all()
        assert torch.equal(out_inplace, out_oop)
        gate = gate_up[:, :width].float()
        up = gate_up[:, width:].float()
        fp32_ref = (F.silu(gate) * up).to(
            torch.bfloat16
        ).float() @ w_bf.float().T + residual_init.float()
        cos_fp32 = F.cosine_similarity(
            out_inplace.float().flatten(), fp32_ref.flatten(), dim=0
        ).item()
        assert cos_fp32 >= 0.995

        # Mutated CUDAGraph replay with in-place output is residual.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.run_swiglu_down(
                default_plan,
                gate_up,
                vals,
                None,
                smma,
                w_vals,
                w_mma_phys,
                out_inplace,
                residual=out_inplace,
            )

        gate_up.copy_(torch.randn_like(gate_up) / 4.0)
        residual_next = (torch.randn_like(residual_init) / 4.0).contiguous()
        out_inplace.copy_(residual_next)
        out_oop.fill_(float("nan"))

        graph.replay()
        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_oop,
            residual=residual_next,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_inplace, out_oop)
        graph.reset()

        # Identical-view in-place alias (two distinct Tensor views over the exact same
        # contiguous slice) must also succeed on default fused dense_residual.
        alias_backing = torch.empty(
            rows + 128, out_features, device="cuda", dtype=torch.bfloat16
        )
        alias_backing[:rows].copy_(residual_next)
        out_alias_a = alias_backing[:rows]
        res_alias_b = alias_backing[:rows]
        assert out_alias_a is not res_alias_b
        blockscaled.run_swiglu_down(
            default_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_alias_a,
            residual=res_alias_b,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_alias_a, out_oop)

        # Shifted overlap (buf[:1536] vs buf[128:]) must raise on BOTH fused
        # dense_residual (default_plan) and unfused 128x256 plans without mutating storage.
        shifted_buf = torch.randn(
            rows + 128, out_features, device="cuda", dtype=torch.bfloat16
        )
        shifted_before = shifted_buf.clone()
        for plan in (default_plan, override_sk_plan, override_dp_plan):
            with pytest.raises(
                ValueError, match="exact element-for-element in-place aliases"
            ):
                blockscaled.run_swiglu_down(
                    plan,
                    gate_up,
                    vals,
                    None,
                    smma,
                    w_vals,
                    w_mma_phys,
                    shifted_buf[128:],
                    residual=shifted_buf[:rows],
                )
            assert torch.equal(shifted_buf, shifted_before)

        # Disjoint slices of the same base buffer must succeed on both fused and unfused plans.
        disjoint_buf = torch.empty(
            2 * rows, out_features, device="cuda", dtype=torch.bfloat16
        )
        disjoint_buf[rows:].copy_(residual_next)
        for plan in (default_plan, override_dp_plan):
            disjoint_buf[:rows].fill_(float("nan"))
            blockscaled.run_swiglu_down(
                plan,
                gate_up,
                vals,
                None,
                smma,
                w_vals,
                w_mma_phys,
                disjoint_buf[:rows],
                residual=disjoint_buf[rows:],
            )
            torch.cuda.synchronize()
            assert torch.isfinite(disjoint_buf[:rows]).all()
            cos_disjoint = F.cosine_similarity(
                disjoint_buf[:rows].float().flatten(),
                out_oop.float().flatten(),
                dim=0,
            ).item()
            assert cos_disjoint >= 0.999

        # Explicit 128x256 overrides skip dense_residual and must reject exact in-place
        # aliasing before modifying output/residual.
        for plan in (override_sk_plan, override_dp_plan):
            buf = residual_init.clone()
            before = buf.clone()
            with pytest.raises(
                ValueError, match="SwiGLUDown in-place residual requires"
            ):
                blockscaled.run_swiglu_down(
                    plan,
                    gate_up,
                    vals,
                    None,
                    smma,
                    w_vals,
                    w_mma_phys,
                    buf,
                    residual=buf,
                )
            assert torch.equal(buf, before)

        # Non-contiguous output (e.g., row-strided view paired with disjoint contiguous
        # residual or no residual) must raise before kernel dispatch on both fused and
        # unfused plans without mutating storage, while disjoint row-strided residual
        # paired with contiguous output must still succeed.
        strided_gpu_buf = torch.empty(
            3 * rows, out_features, device="cuda", dtype=torch.bfloat16
        )
        strided_gpu_buf[:rows].copy_(residual_next)
        strided_gpu_buf[rows::2].copy_(residual_next)
        strided_gpu_buf[rows + 1 :: 2].fill_(3.0)
        strided_gpu_before = strided_gpu_buf.clone()
        noncontig_gpu_out = strided_gpu_buf[rows::2]
        assert not noncontig_gpu_out.is_contiguous()
        for plan in (default_plan, override_sk_plan, override_dp_plan):
            for res in (None, strided_gpu_buf[:rows]):
                with pytest.raises(
                    ValueError, match="requires a contiguous output tensor"
                ):
                    blockscaled.run_swiglu_down(
                        plan,
                        gate_up,
                        vals,
                        None,
                        smma,
                        w_vals,
                        w_mma_phys,
                        noncontig_gpu_out,
                        residual=res,
                    )
            assert torch.equal(strided_gpu_buf, strided_gpu_before)

        for plan in (default_plan, override_dp_plan):
            strided_gpu_buf[:rows].fill_(float("nan"))
            blockscaled.run_swiglu_down(
                plan,
                gate_up,
                vals,
                None,
                smma,
                w_vals,
                w_mma_phys,
                strided_gpu_buf[:rows],
                residual=strided_gpu_buf[rows::2],
            )
            torch.cuda.synchronize()
            assert torch.isfinite(strided_gpu_buf[:rows]).all()
            cos_strided = F.cosine_similarity(
                strided_gpu_buf[:rows].float().flatten(),
                out_oop.float().flatten(),
                dim=0,
            ).item()
            assert cos_strided >= 0.999
            assert torch.equal(strided_gpu_buf[rows:], strided_gpu_before[rows:])


def test_gpu_explicit_streamk_tactic_workspace_parity_and_cudagraph() -> None:
    require_b12x()
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared

    rows, width, padded_k, out_features = 2048, 12288, 12288, 4096
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    expected_sk = swiglu_down_streamk_bytes(
        rows,
        out_features,
        padded_k,
        sm_count,
        tactic="cutedsl_128x256_k64_raster",
    )
    if expected_sk == 0:
        pytest.skip("shape has zero Stream-K remainder on this SM count")

    w_bf, w_vals, w_mma_phys, gate_up, vals, smma = _make_swiglu_down_inputs(
        rows, width, padded_k, out_features, seed=952
    )
    query = _query(
        rows=rows,
        width=width,
        padded_k=padded_k,
        out_features=out_features,
        residual_capable=False,
        write_scale_rows=False,
    )
    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    sk_plan = dc_replace(
        blockscaled.plan_swiglu_down(query, device=cuda_dev),
        override=BackendConfig(backend="cutedsl_128x256_k64_raster"),
    )
    ref_plan = dc_replace(
        blockscaled.plan_swiglu_down(query, device=cuda_dev),
        override=BackendConfig(backend="cutedsl"),
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    with PreparationSession(device="cuda", autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                sk_plan.request(name="sk", prepare_call=noop),
                ref_plan.request(name="ref", prepare_call=noop),
            )
        )
        req_bytes = sk_plan.memory_requirements().scratch_nbytes
        expected_aligned = (expected_sk + 255) // 256 * 256
        assert req_bytes == expected_aligned

        ref_state = require_prepared(ref_plan, SWIGLU_DOWN_COMPONENT, cuda_dev)
        ws = torch.empty(req_bytes, device="cuda", dtype=torch.uint8)
        out_sk = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out_ref = torch.full(
            (rows, out_features), float("nan"), device="cuda", dtype=torch.bfloat16
        )

        blockscaled.run_swiglu_down(
            sk_plan,
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_sk,
            streamk_workspace=ws,
        )
        ref_state.run(
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_ref,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_sk).all()
        cos_base = F.cosine_similarity(
            out_sk.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos_base >= 0.999

        gate = gate_up[:, :width].float()
        up = gate_up[:, width:].float()
        fp32_ref = (F.silu(gate) * up).to(torch.bfloat16).float() @ w_bf.float().T
        cos_fp32 = F.cosine_similarity(
            out_sk.float().flatten(), fp32_ref.flatten(), dim=0
        ).item()
        assert cos_fp32 >= 0.995

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            blockscaled.run_swiglu_down(
                sk_plan,
                gate_up,
                vals,
                None,
                smma,
                w_vals,
                w_mma_phys,
                out_sk,
                streamk_workspace=ws,
            )

        gate_up.copy_(torch.randn_like(gate_up) / 4.0)
        out_sk.fill_(float("nan"))
        out_ref.fill_(float("nan"))
        graph.replay()
        ref_state.run(
            gate_up,
            vals,
            None,
            smma,
            w_vals,
            w_mma_phys,
            out_ref,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_sk).all()
        cos_replay = F.cosine_similarity(
            out_sk.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        assert cos_replay >= 0.999
        graph.reset()
