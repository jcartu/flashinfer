"""Contract, aliasing, numerical stability, and metadata safety tests for relative_decode."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import relative_decode
from b12x.attention.relative_decode import _preparation as prep_mod
from b12x.attention.relative_decode import _tuning as tuning_mod
from b12x.attention.relative_decode._tuning import (
    TUNING,
    RelativeDecodeConfig,
    RelativeDecodeQuery,
    validate_query,
)
from b12x.preparation import PreparationSession, PreparedCall

from ..conftest import require_b12x


def _valid_query(**overrides) -> RelativeDecodeQuery:
    base = dict(
        num_q_heads=12,
        num_kv_heads=2,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_batch=2,
        max_q_per_req=1,
        max_total_q=2,
        sm_count=48,
    )
    base.update(overrides)
    return RelativeDecodeQuery(**base)


def _valid_config(**overrides) -> RelativeDecodeConfig:
    base = dict(
        split_kv=True,
        max_splits=4,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    base.update(overrides)
    return RelativeDecodeConfig(**base)


def _valid_caps(**overrides) -> relative_decode.Caps:
    base = dict(
        device="cuda:0",
        num_q_heads=12,
        num_kv_heads=2,
        head_dim=128,
        is_window=True,
        commit_ring=True,
        page_or_window=1024,
        window_left=1023,
        rel_extent=1024,
        max_batch=2,
        max_q_per_req=1,
        max_total_q=2,
    )
    base.update(overrides)
    return relative_decode.Caps(**base)


# ---------------------------------------------------------------------------
# Pure CPU contract tests
# ---------------------------------------------------------------------------


def test_strict_query_config_caps_and_supports_contracts_cpu(monkeypatch) -> None:
    # 1. Strict int/bool rejection on RelativeDecodeQuery.
    with pytest.raises(TypeError, match="must be RelativeDecodeQuery"):
        validate_query("bad")  # type: ignore[arg-type]
    for field_name, bad_val in (
        ("num_q_heads", True),
        ("num_kv_heads", True),
        ("head_dim", 128.9),
        ("page_or_window", True),
        ("window_left", False),
        ("rel_extent", True),
        ("max_batch", True),
        ("max_q_per_req", True),
        ("max_total_q", True),
        ("sm_count", True),
        ("is_window", "False"),
        ("commit_ring", "0"),
    ):
        with pytest.raises(TypeError):
            validate_query(_valid_query(**{field_name: bad_val}))

    with pytest.raises(ValueError, match="autotune_effort"):
        validate_query(_valid_query(autotune_effort="turbo"))

    # 2. CUDA grid Y/Z and int32 ABI bounds.
    with pytest.raises(ValueError, match="65535"):
        validate_query(_valid_query(num_q_heads=65536, num_kv_heads=65536))
    with pytest.raises(ValueError, match="int32 ABI"):
        validate_query(_valid_query(max_batch=(1 << 31) - 1, max_total_q=(1 << 31) - 1))

    # 3. Strict config validation and split_kv/max_splits consistency.
    q = _valid_query()
    with pytest.raises(TypeError, match="must be RelativeDecodeConfig"):
        tuning_mod._validate_config(q, "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tuning_mod._validate_config(q, _valid_config(split_kv=1))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tuning_mod._validate_config(q, _valid_config(num_stages=True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_splits >= 2"):
        tuning_mod._validate_config(q, _valid_config(split_kv=True, max_splits=1))
    with pytest.raises(ValueError, match="max_splits == 1"):
        tuning_mod._validate_config(q, _valid_config(split_kv=False, max_splits=2))
    with pytest.raises(ValueError, match="min_tiles_per_split"):
        tuning_mod._validate_config(q, _valid_config(min_tiles_per_split=1 << 25))
    with pytest.raises(TypeError):
        TUNING.decode_config(
            {
                "split_kv": 1,
                "max_splits": 4,
                "stage_rows": 16,
                "num_stages": 4,
                "num_consumer_warps": 2,
                "min_tiles_per_split": 2,
            }
        )

    # 4. Caps coercion, override type, and canonical CUDA device-string validation.
    from b12x.attention.relative_decode import api as api_mod

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(prep_mod, "get_active_sm_count", lambda _dev: 170)
    with pytest.raises(TypeError, match="must be relative_decode.Caps"):
        relative_decode.plan("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        relative_decode.plan(_valid_caps(head_dim=128.9))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        relative_decode.plan(_valid_caps(is_window="False"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        relative_decode.plan(_valid_caps(commit_ring="0"))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        relative_decode.plan(_valid_caps(device=True))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="override must be RelativeDecodeConfig"):
        relative_decode.plan(_valid_caps(), override={"split_kv": False})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_splits >= 2"):
        relative_decode.plan(
            _valid_caps(), override=_valid_config(split_kv=True, max_splits=1)
        )

    non_ascii_cuda = f"cuda:{chr(0x0660)}"
    for bad_dev in (
        "cpu",
        "meta",
        "cuda:256",
        "cuda:-1",
        "cuda:-0",
        "cuda:00",
        "cuda:0_0",
        "cuda:+0",
        non_ascii_cuda,
        256,
        -1,
    ):
        with pytest.raises(ValueError):
            relative_decode.plan(_valid_caps(device=bad_dev))  # type: ignore[arg-type]
        assert relative_decode.is_supported(bad_dev) is False
    assert relative_decode.is_supported(True) is False
    assert relative_decode.is_supported("cuda:99") is False

    # Unavailable CUDA ordinal returns False even when CUDA is reported available.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert relative_decode.is_supported("cuda:1") is False

    # 5. supports() rejects lossy bool/int/str coercions instead of returning True.
    monkeypatch.setattr(api_mod, "is_supported", lambda _dev=None: True)
    assert (
        relative_decode.supports(
            num_q_heads=12,
            num_kv_heads=2,
            head_dim=128,
            is_window=True,
            commit_ring=True,
            page_or_window=1024,
            window_left=1023,
            rel_extent=1024,
        )
        is True
    )
    assert (
        relative_decode.supports(
            num_q_heads=True,  # type: ignore[arg-type]
            num_kv_heads=True,  # type: ignore[arg-type]
            head_dim=128,
            is_window=True,
            commit_ring=True,
            page_or_window=1024,
            window_left=1023,
            rel_extent=1024,
        )
        is False
    )
    assert (
        relative_decode.supports(
            num_q_heads=12,
            num_kv_heads=2,
            head_dim=128,
            is_window="False",  # type: ignore[arg-type]
            commit_ring=True,
            page_or_window=1024,
            window_left=1023,
            rel_extent=1024,
        )
        is False
    )


def test_direct_kernel_constructors_and_tma_swizzle_pinning_cpu(monkeypatch) -> None:
    pytest.importorskip("cutlass")
    from b12x.attention.relative_decode import _kernel as kernel_mod

    with pytest.raises(ValueError, match="group_size"):
        kernel_mod.RelativeDecodeKernel(group_size=0)
    with pytest.raises(ValueError, match="page_or_window"):
        kernel_mod.RelativeDecodeKernel(page_or_window=0)
    with pytest.raises(ValueError, match="num_stages"):
        kernel_mod.RelativeDecodeKernel(num_stages=0)
    with pytest.raises(ValueError, match="num_consumer_warps"):
        kernel_mod.RelativeDecodeKernel(num_consumer_warps=9)
    with pytest.raises(ValueError, match="min_tiles_per_split"):
        kernel_mod.RelativeDecodeKernel(min_tiles_per_split=0)
    with pytest.raises(TypeError):
        kernel_mod.RelativeDecodeKernel(max_q_per_req=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        kernel_mod.RelativeDecodeKernel(is_window="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="window_left must be -1"):
        kernel_mod.RelativeDecodeKernel(is_window=False, window_left=10)

    with pytest.raises(ValueError, match="warps_per_row"):
        kernel_mod.RelativeDecodeMergeKernel(warps_per_row=0)
    with pytest.raises(ValueError, match="warps_per_row"):
        kernel_mod.RelativeDecodeMergeKernel(warps_per_row=33)
    with pytest.raises(ValueError, match="num_q_heads"):
        kernel_mod.RelativeDecodeMergeKernel(num_q_heads=65536)
    with pytest.raises(TypeError):
        kernel_mod.RelativeDecodeMergeKernel(commit_ring="yes")  # type: ignore[arg-type]

    # Pinned TMA plane layout always requests S<3, 4, 3> and ignores env override.
    swizzle_calls: list[tuple[int, int, int]] = []

    def _fake_swizzle(b: int, m: int, s: int):
        swizzle_calls.append((b, m, s))
        return ("swizzle", b, m, s)

    from b12x.attention._shared import _relative_prep as shared_prep

    monkeypatch.setattr(shared_prep, "make_swizzle", _fake_swizzle)
    monkeypatch.setattr(
        shared_prep.cute,
        "make_layout",
        lambda shape, stride: ("layout", shape, stride),
    )
    monkeypatch.setattr(
        shared_prep.cute,
        "make_composed_layout",
        lambda swiz, offset, inner: ("composed", swiz, offset, inner),
    )
    monkeypatch.delenv("B12X_PAGED_KV_TMA_PLANE_SWIZZLE", raising=False)
    layout_default = kernel_mod._relative_kv_tma_plane_layout(16, 128)
    monkeypatch.setenv("B12X_PAGED_KV_TMA_PLANE_SWIZZLE", "none")
    layout_env_none = kernel_mod._relative_kv_tma_plane_layout(16, 128)
    assert swizzle_calls == [(3, 4, 3), (3, 4, 3)]
    assert layout_default == layout_env_none


def test_materialize_device_scoping_scratch_alignment_and_api_guards_cpu(
    monkeypatch,
) -> None:
    q = _valid_query()
    cfg = _valid_config(split_kv=True, max_splits=4)
    specs = prep_mod.scratch_specs(q, cfg, torch.device("cuda", 0))
    assert len(specs) == 3
    assert specs[0].alignment == 16
    assert specs[1].shape == (q.max_total_q, q.num_q_heads, cfg.max_splits, 2)
    assert specs[1].alignment == 8
    assert specs[2].name == "relative_decode.meta_status"
    assert specs[2].shape == (1 + q.max_batch,)
    assert specs[2].dtype == torch.int32
    assert specs[2].alignment == 16
    for cpu_dev in (torch.device("cpu"), "cpu"):
        cpu_specs = prep_mod.scratch_specs(q, cfg, cpu_dev)
        assert len(cpu_specs) == 3
        assert cpu_specs[0].device == torch.device("cpu")
        assert cpu_specs[0].alignment == 16
        assert cpu_specs[1].shape == (q.max_total_q, q.num_q_heads, cfg.max_splits, 2)
        assert cpu_specs[1].alignment == 8
        assert cpu_specs[2].device == torch.device("cpu")
        assert cpu_specs[2].shape == (1 + q.max_batch,)
        assert cpu_specs[2].dtype == torch.int32
        assert cpu_specs[2].alignment == 16
    with pytest.raises(ValueError, match="CUDA"):
        prep_mod.scratch_specs(q, cfg, torch.device("meta"))
    unsplit_specs = prep_mod.scratch_specs(
        q, _valid_config(split_kv=False, max_splits=1), torch.device("cuda", 0)
    )
    assert len(unsplit_specs) == 1
    assert unsplit_specs[0].name == "relative_decode.meta_status"
    assert unsplit_specs[0].shape == (1 + q.max_batch,)
    assert unsplit_specs[0].dtype == torch.int32
    assert unsplit_specs[0].alignment == 16

    # Bounded exact row-interval aliasing check handles disjoint non-periodic strided views.
    arena = torch.empty(5, 1, 128, dtype=torch.bfloat16)
    disjoint_q = arena[0:4:2]  # rows {0, 2}, stride 512 B
    disjoint_g = arena[1:5:3]  # rows {1, 4}, stride 768 B
    assert not prep_mod._tensors_provably_disjoint_periodic(disjoint_q, disjoint_g)
    assert prep_mod._tensors_provably_disjoint_exact(disjoint_q, disjoint_g)
    prep_mod._check_writable_disjoint(
        (("gated", disjoint_g),), (("q", disjoint_q), ("gated", disjoint_g))
    )
    overlap_q = arena[0:5:2]  # rows {0, 2, 4} -> shares row 4 with disjoint_g
    assert not prep_mod._tensors_provably_disjoint_exact(overlap_q, disjoint_g)
    with pytest.raises(ValueError, match="must not overlap"):
        prep_mod._check_writable_disjoint(
            (("gated", disjoint_g),), (("q", overlap_q), ("gated", disjoint_g))
        )
    # Conservative fail-closed when chunk count exceeds max_intervals bound.
    assert not prep_mod._tensors_provably_disjoint_exact(
        disjoint_q, disjoint_g, max_intervals=1
    )

    # softmax_scale validation.
    for bad_scale in (True, False, "1.0", torch.tensor(1.0)):
        with pytest.raises(TypeError):
            prep_mod._validate_softmax_scale(bad_scale, 128)
    for bad_scale_val in (float("nan"), float("inf"), float("-inf"), 1.0e39):
        with pytest.raises(ValueError):
            prep_mod._validate_softmax_scale(bad_scale_val, 128)
    assert prep_mod._validate_softmax_scale(None, 128) == pytest.approx(128**-0.5)
    assert prep_mod._validate_softmax_scale(0.0, 128) == 0.0
    assert prep_mod._validate_softmax_scale(-0.25, 128) == -0.25

    # Public api.bind / api.run type checks.
    with pytest.raises(TypeError, match="plan must be a Plan"):
        relative_decode.bind(
            "bad",  # type: ignore[arg-type]
            scratch=(),
            q=torch.empty((1, 12, 128)),
            new_k=torch.empty((1, 2, 128)),
            new_v=torch.empty((1, 2, 128)),
            k_cache=torch.empty((1, 1024, 2, 128), dtype=torch.uint8),
            v_cache=torch.empty((1, 1024, 2, 128), dtype=torch.uint8),
            starts=torch.zeros((1,), dtype=torch.int64),
            cu_seqlens_q=torch.zeros((2,), dtype=torch.int32),
            bias=torch.empty((1, 12, 1024)),
            gate=torch.empty((1, 12, 128)),
            sink=torch.empty((12,)),
            gated=torch.empty((1, 12, 128)),
        )
    with pytest.raises(TypeError, match="binding must be relative_decode.Binding"):
        relative_decode.run("bad")  # type: ignore[arg-type]

    # materialize validates detected.ordinal and enters torch.cuda.device(cuda:3).
    events: list[tuple[str, object]] = []
    active_devices: list[torch.device] = []

    @contextmanager
    def _fake_cuda_device(dev):
        resolved = (
            torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev)
        )
        active_devices.append(resolved)
        events.append(("enter", resolved))
        try:
            yield
        finally:
            active_devices.pop()
            events.append(("exit", resolved))

    def _fake_compile(query_payload, config_payload, ordinal):
        assert active_devices and active_devices[-1] == torch.device("cuda", ordinal)
        events.append(("compile", ordinal))
        return {"forward": object(), "merge": object()}

    def _fake_load(programs):
        assert active_devices and active_devices[-1] == torch.device("cuda", 3)
        events.append(("load_programs", active_devices[-1]))

    def _fake_dummy_part(hq, d, dev, *, lse_last_dim=None):
        assert active_devices and active_devices[-1] == dev
        assert lse_last_dim == 2
        events.append(("dummy_part", dev))
        return (torch.empty((1, hq, 1, d)), torch.empty((1, hq, 1, 2)))

    def _fake_alloc_const(shape, *, dtype, device):
        assert active_devices and active_devices[-1] == device
        events.append(("alloc_const", device))
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(prep_mod, "get_active_sm_count", lambda _dev: 170)
    monkeypatch.setattr(prep_mod, "compile_relative_decode", _fake_compile)
    monkeypatch.setattr(prep_mod, "load_programs", _fake_load)
    monkeypatch.setattr(prep_mod, "make_dummy_part", _fake_dummy_part)
    monkeypatch.setattr(prep_mod, "allocate_constant", _fake_alloc_const)
    monkeypatch.setattr(prep_mod, "attach_programs", lambda st, *progs: st)

    decl = relative_decode.plan(_valid_caps(device="cuda:3"))
    sel = SimpleNamespace(config=cfg)
    for bad_ord, exc_type in (
        (None, TypeError),
        (True, TypeError),
        ("0", TypeError),
        (-1, ValueError),
        (256, ValueError),
    ):
        with pytest.raises(exc_type):
            decl._materialize(sel, SimpleNamespace(ordinal=bad_ord))
    assert events == []

    state = decl._materialize(sel, SimpleNamespace(ordinal=3))
    assert state.device == torch.device("cuda", 3)
    assert events[0] == ("enter", torch.device("cuda", 3))
    assert events[1] == ("compile", 3)
    assert events[2] == ("load_programs", torch.device("cuda", 3))
    assert events[-1] == ("exit", torch.device("cuda", 3))


# ---------------------------------------------------------------------------
# Live SM120 GPU regression tests
# ---------------------------------------------------------------------------


def _ref_relative_decode_fp64(
    q: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    starts: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    *,
    is_window: bool,
    page_or_window: int,
    window_left: int,
    page_table: torch.Tensor | None,
    state_rows: torch.Tensor | None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    device = q.device
    hq, d = q.shape[1], q.shape[2]
    hkv = new_k.shape[1]
    group = hq // hkv
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    rel_extent = bias.shape[2]
    sink_2d = sink.view(1, hq) if sink.ndim == 1 else sink

    nk = new_k.to(torch.float8_e4m3fn).to(torch.float64)
    nv = new_v.to(torch.float8_e4m3fn).to(torch.float64)
    kh = k_cache.view(torch.float8_e4m3fn).to(torch.float64)
    vh = v_cache.view(torch.float8_e4m3fn).to(torch.float64)

    out = torch.zeros_like(q, dtype=torch.float64)
    for b in range(int(starts.shape[0])):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        qo_len = q1 - q0
        if qo_len <= 0:
            continue
        start = int(starts[b].item())
        first_key = max(0, start - window_left) if is_window else 0
        ks, vs = [], []
        for pos in range(first_key, start):
            if is_window:
                r = int(state_rows[b].item())
                ks.append(kh[r, pos % page_or_window])
                vs.append(vh[r, pos % page_or_window])
            else:
                pg = int(page_table[b, pos // page_or_window].item())
                ks.append(kh[pg, pos % page_or_window])
                vs.append(vh[pg, pos % page_or_window])
        for tok in range(qo_len):
            ks.append(nk[q0 + tok])
            vs.append(nv[q0 + tok])
        K = torch.stack(ks, dim=0)
        V = torch.stack(vs, dim=0)
        key_pos = torch.arange(first_key, start + qo_len, device=device)
        for tok in range(qo_len):
            pos_q = start + tok
            for h in range(hq):
                kvh = h // group
                qv = q[q0 + tok, h].to(torch.float64)
                logits = (K[:, kvh] @ qv) * scale
                dist = pos_q - key_pos
                valid = dist >= 0
                if is_window:
                    valid = valid & (dist <= window_left)
                in_bias = valid & (dist < rel_extent)
                if in_bias.any():
                    logits[in_bias] += bias[q0 + tok, h, dist[in_bias]].to(
                        torch.float64
                    )
                logits = torch.where(
                    valid,
                    logits,
                    torch.tensor(-float("inf"), dtype=torch.float64, device=device),
                )
                lse = torch.logsumexp(logits, dim=0)
                probs = torch.softmax(logits, dim=0)
                acc = probs @ V[:, kvh]
                s_row = (q0 + tok) if sink_2d.shape[0] > 1 else 0
                sig = torch.sigmoid(lse - sink_2d[s_row, h].to(torch.float64))
                g_val = torch.sigmoid(gate[q0 + tok, h].to(torch.float64))
                out[q0 + tok, h] = acc * sig * g_val
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("split_kv", [True, False], ids=["split", "unsplit"])
@pytest.mark.parametrize("start_pos", [1024, 1040], ids=["wrap0", "wrap16"])
def test_cuda_split_kv_committed_ring_boundary_no_race(
    split_kv: bool, start_pos: int
) -> None:
    """Committed ring at start=1024/1040, window_left=1023, capacity=1024 has zero TMA race."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    torch.manual_seed(17)
    B, Q, HQ, HKV, D, W = 2, 1, 12, 2, 128, 1024
    T = B * Q
    caps = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=True,
        page_or_window=W,
        window_left=W - 1,
        rel_extent=W,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    override = RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    plan = relative_decode.plan(caps, override=override)

    q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    # Distinct extreme values in new_k/new_v vs historical slot 0 amplify any physical race.
    new_k = torch.full((T, HKV, D), 4.0, dtype=torch.bfloat16, device=dev)
    new_v = torch.full((T, HKV, D), -4.0, dtype=torch.bfloat16, device=dev)
    k_base = (
        (torch.randn(B, W, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    v_base = (
        (torch.randn(B, W, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    starts = torch.full((B,), start_pos, dtype=torch.int64, device=dev)
    cu_seqlens_q = torch.arange(0, T + 1, Q, dtype=torch.int32, device=dev)
    state_rows = torch.arange(B, dtype=torch.int64, device=dev)
    bias = torch.randn(T, HQ, W, dtype=torch.bfloat16, device=dev) * 0.05
    gate = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev)
    sink = torch.randn(T, HQ, dtype=torch.bfloat16, device=dev) * 0.1

    ref = _ref_relative_decode_fp64(
        q,
        new_k,
        new_v,
        k_base,
        v_base,
        starts,
        cu_seqlens_q,
        bias,
        gate,
        sink,
        is_window=True,
        page_or_window=W,
        window_left=W - 1,
        page_table=None,
        state_rows=state_rows,
    )
    expected_new_k = new_k.to(torch.float8_e4m3fn).view(torch.uint8)
    expected_new_v = new_v.to(torch.float8_e4m3fn).view(torch.uint8)

    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan.request(
                    name=f"ring_race_{split_kv}_{start_pos}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        scratch = [
            torch.full(
                sp.shape,
                float("nan") if sp.dtype.is_floating_point else -1,
                dtype=sp.dtype,
                device=sp.device,
            )
            for sp in plan.scratch_specs()
        ]
        for _ in range(5):
            k_run = k_base.clone()
            v_run = v_base.clone()
            out = torch.full_like(q, float("nan"))
            for sp_buf in scratch:
                sp_buf.fill_(float("nan") if sp_buf.dtype.is_floating_point else -1)
            binding = relative_decode.bind(
                plan,
                scratch=scratch,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_run,
                v_cache=v_run,
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out,
            )
            relative_decode.run(binding)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
            # Boundary-tile routing keeps split-KV parallelism active across all 4 splits
            # without racing with committed ring writes.
            if split_kv:
                assert torch.isfinite(scratch[0]).all()
                assert torch.isfinite(scratch[1]).all()
                assert (scratch[1][:, :, :, 1] > 0).all()
            slot = start_pos % W
            for b in range(B):
                assert torch.equal(k_run[b, slot], expected_new_k[b])
                assert torch.equal(v_run[b, slot], expected_new_v[b])


@pytest.mark.parametrize("split_kv", [False, True], ids=["unsplit", "split"])
def test_cuda_large_finite_logits_and_sink_numerical_stability(split_kv: bool) -> None:
    """Equal large finite logits (2**30) with sink=2**30 preserve softmax mass."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    B, Q, HQ, HKV, D, P = 1, 1, 12, 2, 128, 128
    T = B * Q
    caps = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=False,
        commit_ring=False,
        page_or_window=P,
        window_left=-1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    override = RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    plan = relative_decode.plan(caps, override=override)

    large_val = float(1 << 30)
    q = torch.zeros((T, HQ, D), dtype=torch.bfloat16, device=dev)
    new_k = torch.zeros((T, HKV, D), dtype=torch.bfloat16, device=dev)
    new_v = torch.ones((T, HKV, D), dtype=torch.bfloat16, device=dev)
    # 64 historical tokens + 1 new token -> 65 keys across multiple splits (start=64).
    # At 2**30 (FP32 ULP=128), naive (2**30 + log(65)) - 2**30 cancels to 0 -> 0.25,
    # whereas exact (m - sink) + log(65) yields (65/66) * 0.5 (~0.4924).
    k_cache = torch.zeros((2, P, HKV, D), dtype=torch.uint8, device=dev)
    v_cache = (
        torch.ones((2, P, HKV, D), dtype=torch.float32, device=dev)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    starts = torch.tensor([64], dtype=torch.int64, device=dev)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    bias = torch.full((T, HQ, P), large_val, dtype=torch.bfloat16, device=dev)
    gate = torch.zeros((T, HQ, D), dtype=torch.bfloat16, device=dev)
    sink = torch.full((T, HQ), large_val, dtype=torch.bfloat16, device=dev)

    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan.request(
                    name=f"sink_stab_{split_kv}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        scratch = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan.scratch_specs()
        ]
        out = torch.full_like(q, float("nan"))
        binding = relative_decode.bind(
            plan,
            scratch=scratch,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache.clone(),
            v_cache=v_cache.clone(),
            page_table=page_table,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out,
        )
        relative_decode.run(binding)
        torch.cuda.synchronize()
        # Expected: sigmoid(log(65)) * sigmoid(0) * 1.0 = (65/66) * 0.5 (~0.4924),
        # NOT 0.25 from catastrophic cancellation in (2**30 + log(65)) - 2**30.
        torch.testing.assert_close(
            out.float(),
            torch.full_like(out, (65.0 / 66.0) * 0.5, dtype=torch.float32),
            atol=1e-2,
            rtol=1e-2,
        )

        # Multi-split unequal mass with huge negative sink (-2**30) and zero logits:
        # start=33, 1 new token -> 32 values=0 in split 0, 2 values=1 in split 1.
        # Expected: (2/34) * sigmoid(0) * sigmoid(2**30 + log(34)) = 1/34 (~0.02941).
        v_asym = torch.zeros((2, P, HKV, D), dtype=torch.float32, device=dev)
        v_asym[0, 32] = 1.0
        v_asym_u8 = v_asym.to(torch.float8_e4m3fn).view(torch.uint8)
        out_neg_sink = torch.full_like(q, float("nan"))
        b_neg_sink = relative_decode.bind(
            plan,
            scratch=scratch,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache.clone(),
            v_cache=v_asym_u8.clone(),
            page_table=page_table,
            starts=torch.tensor([33], dtype=torch.int64, device=dev),
            cu_seqlens_q=cu_seqlens_q,
            bias=torch.zeros_like(bias),
            gate=gate,
            sink=torch.full((T, HQ), -float(1 << 30), dtype=torch.bfloat16, device=dev),
            gated=out_neg_sink,
        )
        relative_decode.run(b_neg_sink)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_neg_sink.float(),
            torch.full_like(out_neg_sink, 1.0 / 34.0, dtype=torch.float32),
            atol=5e-3,
            rtol=2e-2,
        )

        # Multi-split unequal mass with large positive logits (bias=2**30) and sink=2**30:
        # Naive lse = 2**30 + log(d_s) rounds both splits to 2**30 -> 0.5 * 0.5 * 0.5 = 0.125,
        # whereas exact (m_s, d_s) yields (2/34) * (34/35) * 0.5 = 1/35 (~0.02857).
        out_large_asym = torch.full_like(q, float("nan"))
        b_large_asym = relative_decode.bind(
            plan,
            scratch=scratch,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache.clone(),
            v_cache=v_asym_u8.clone(),
            page_table=page_table,
            starts=torch.tensor([33], dtype=torch.int64, device=dev),
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_large_asym,
        )
        relative_decode.run(b_large_asym)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out_large_asym.float(),
            torch.full_like(out_large_asym, 1.0 / 35.0, dtype=torch.float32),
            atol=5e-3,
            rtol=2e-2,
        )

        # Infinite sinks (-inf -> 0.5, +inf -> 0.0) produce finite outputs without NaN.
        for inf_sink, expected in ((float("-inf"), 0.5), (float("inf"), 0.0)):
            out_inf = torch.full_like(q, float("nan"))
            b_inf = relative_decode.bind(
                plan,
                scratch=scratch,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_cache.clone(),
                v_cache=v_cache.clone(),
                page_table=page_table,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=torch.zeros_like(bias),
                gate=gate,
                sink=torch.full((T, HQ), inf_sink, dtype=torch.bfloat16, device=dev),
                gated=out_inf,
            )
            relative_decode.run(b_inf)
            torch.cuda.synchronize()
            assert torch.isfinite(out_inf).all()
            torch.testing.assert_close(
                out_inf.float(),
                torch.full_like(out_inf, expected, dtype=torch.float32),
                atol=1e-2,
                rtol=1e-2,
            )


def test_cuda_tma_swizzle_env_invariance(monkeypatch, tmp_path) -> None:
    """B12X_PAGED_KV_TMA_PLANE_SWIZZLE=none cannot corrupt relative_decode TMA loads."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    from b12x._lib.compiler import clear_compile_cache

    monkeypatch.setenv("B12X_PAGED_KV_TMA_PLANE_SWIZZLE", "none")
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "swiz_cache"))
    clear_compile_cache()
    try:
        torch.manual_seed(7)
        B, Q, HQ, HKV, D, P = 1, 1, 12, 2, 128, 128
        T = B * Q
        caps = relative_decode.Caps(
            device=dev,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            head_dim=D,
            is_window=False,
            commit_ring=False,
            page_or_window=P,
            window_left=-1,
            rel_extent=P,
            max_batch=B,
            max_q_per_req=Q,
            max_total_q=T,
        )
        plan = relative_decode.plan(caps)
        q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
        new_k = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
        new_v = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
        k_raw = (
            (torch.randn(2, P, HKV, D, device=dev) * 0.5)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        v_raw = (
            (torch.randn(2, P, HKV, D, device=dev) * 0.5)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
        starts = torch.tensor([96], dtype=torch.int64, device=dev)
        cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        bias = torch.randn(T, HQ, P, dtype=torch.bfloat16, device=dev) * 0.05
        gate = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev)
        sink = torch.randn(T, HQ, dtype=torch.bfloat16, device=dev) * 0.1

        ref = _ref_relative_decode_fp64(
            q,
            new_k,
            new_v,
            k_raw,
            v_raw,
            starts,
            cu_seqlens_q,
            bias,
            gate,
            sink,
            is_window=False,
            page_or_window=P,
            window_left=-1,
            page_table=page_table,
            state_rows=None,
        )
        with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
            session.prepare(
                (
                    plan.request(
                        name="swizzle_inv",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )
            scratch = [
                torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in plan.scratch_specs()
            ]
            out = torch.full_like(q, float("nan"))
            binding = relative_decode.bind(
                plan,
                scratch=scratch,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_raw.clone(),
                v_cache=v_raw.clone(),
                page_table=page_table,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out,
            )
            relative_decode.run(binding)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    finally:
        clear_compile_cache()


def test_cuda_binding_validation_aliasing_scratch_and_autograd() -> None:
    """Covers Binding bypass, scratch alignment/format, overlap, AD, neg views, and version bumps."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    B, Q, HQ, HKV, D, P = 2, 1, 12, 2, 128, 128
    T = B * Q
    caps = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=False,
        commit_ring=False,
        page_or_window=P,
        window_left=-1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    split_cfg = RelativeDecodeConfig(
        split_kv=True,
        max_splits=4,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    unsplit_cfg = RelativeDecodeConfig(
        split_kv=False,
        max_splits=1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    plan_split = relative_decode.plan(caps, override=split_cfg)
    plan_unsplit = relative_decode.plan(caps, override=unsplit_cfg)

    q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_k = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_v = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    k_cache = torch.zeros(4, P, HKV, D, dtype=torch.uint8, device=dev)
    v_cache = torch.zeros(4, P, HKV, D, dtype=torch.uint8, device=dev)
    page_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=dev)
    starts = torch.tensor([32, 32], dtype=torch.int64, device=dev)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    bias = torch.zeros(T, HQ, P, dtype=torch.bfloat16, device=dev)
    gate = torch.zeros(T, HQ, D, dtype=torch.bfloat16, device=dev)
    sink = torch.zeros(T, HQ, dtype=torch.bfloat16, device=dev)
    gated = torch.empty(T, HQ, D, dtype=torch.bfloat16, device=dev)

    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan_split.request(
                    name="contract_split",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                plan_unsplit.request(
                    name="contract_unsplit",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        specs = plan_split.scratch_specs()
        o_buf = torch.empty(specs[0].shape, dtype=torch.float32, device=dev)
        lse_buf = torch.empty(specs[1].shape, dtype=torch.float32, device=dev)
        meta_buf = torch.empty(specs[2].shape, dtype=torch.int32, device=dev)
        scratch = (o_buf, lse_buf, meta_buf)
        unsplit_specs = plan_unsplit.scratch_specs()
        unsplit_scratch = (
            torch.empty(unsplit_specs[0].shape, dtype=torch.int32, device=dev),
        )

        def _bind(p=plan_split, sc=scratch, **kw):
            args = dict(
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=gated,
            )
            args.update(kw)
            return relative_decode.bind(p, scratch=sc, **args)

        # 1. Scratch alignment, device, dtype, format, and buffer-count rejection.
        misaligned_raw = torch.empty(o_buf.numel() + 1, dtype=torch.float32, device=dev)
        misaligned_o = misaligned_raw[1:]
        with pytest.raises(ValueError, match="16-byte aligned"):
            _bind(sc=(misaligned_o, lse_buf, meta_buf))
        with pytest.raises(ValueError, match="must be on"):
            _bind(sc=(o_buf.cpu(), lse_buf, meta_buf))
        with pytest.raises(ValueError, match="byte size"):
            _bind(
                sc=(torch.empty(16, dtype=torch.float32, device=dev), lse_buf, meta_buf)
            )
        with pytest.raises(ValueError, match="binds one scratch buffer"):
            _bind(p=plan_unsplit, sc=scratch)
        with pytest.raises(ValueError, match="binds one scratch buffer"):
            _bind(p=plan_unsplit, sc=())
        with pytest.raises(ValueError, match="binds three scratch buffers"):
            _bind(sc=(o_buf, lse_buf))

        # Flat uint8 scratch buffers with proper byte size and alignment are accepted.
        u8_scratch = (
            torch.empty(o_buf.nbytes, dtype=torch.uint8, device=dev),
            torch.empty(lse_buf.nbytes, dtype=torch.uint8, device=dev),
            torch.empty(meta_buf.nbytes, dtype=torch.uint8, device=dev),
        )
        b_u8 = _bind(sc=u8_scratch)
        relative_decode.run(b_u8)
        torch.cuda.synchronize()

        # 2. Empty cache rejected at bind().
        with pytest.raises(ValueError, match="non-empty outer capacity"):
            _bind(
                k_cache=torch.empty(0, P, HKV, D, dtype=torch.uint8, device=dev),
                v_cache=torch.empty(0, P, HKV, D, dtype=torch.uint8, device=dev),
            )

        # 3. Aliasing / internal overlap rejected; disjoint same-storage slices accepted.
        with pytest.raises(ValueError, match="must not overlap"):
            _bind(v_cache=k_cache)
        with pytest.raises(ValueError, match="must not overlap"):
            _bind(gated=q)
        with pytest.raises(ValueError, match="must not overlap"):
            _bind(gated=gate)
        with pytest.raises(ValueError, match="must not overlap"):
            _bind(
                sc=(
                    o_buf,
                    o_buf.view(-1)[: lse_buf.numel()].view(lse_buf.shape),
                    meta_buf,
                )
            )
        with pytest.raises(ValueError, match="must not overlap"):
            _bind(
                sc=(
                    o_buf,
                    lse_buf,
                    o_buf.view(torch.int32).view(-1)[: meta_buf.numel()],
                )
            )
        expanded_gated = torch.empty(1, HQ, D, dtype=torch.bfloat16, device=dev).expand(
            T, HQ, D
        )
        with pytest.raises(ValueError, match="strictly positive strides"):
            _bind(gated=expanded_gated)

        # Non-monotone but provably non-overlapping strided output layouts (both small
        # and >4096-block grids) are accepted, while genuinely overlapping layouts fail.
        nonmono_backing = torch.empty(1024, dtype=torch.bfloat16, device=dev)
        valid_nonmono = torch.as_strided(nonmono_backing, (3, 2, 128), (256, 384, 1))
        prep_mod._check_no_internal_overlap("valid_nonmono", valid_nonmono)
        bad_nonmono = torch.as_strided(nonmono_backing, (3, 2, 128), (128, 64, 1))
        with pytest.raises(ValueError, match="overlapping internal storage"):
            prep_mod._check_no_internal_overlap("bad_nonmono", bad_nonmono)
        large_backing = torch.empty(2049 * 256 + 1024, dtype=torch.bfloat16, device=dev)
        valid_large_nonmono = torch.as_strided(
            large_backing, (2049, 2, 128), (256, 384, 1)
        )
        prep_mod._check_no_internal_overlap("valid_large_nonmono", valid_large_nonmono)
        bad_large_nonmono = torch.as_strided(
            large_backing, (2049, 3, 128), (256, 384, 1)
        )
        with pytest.raises(ValueError, match="overlapping internal storage"):
            prep_mod._check_no_internal_overlap("bad_large_nonmono", bad_large_nonmono)

        # Split scratch budget accounts for (m_s, d_s) rank-4 lse_part AND 256-byte rounded meta_status,
        # including padded-capacity shapes where default_max_splits alone would pick >= 2 splits.
        q_budget = RelativeDecodeQuery(
            num_q_heads=32,
            num_kv_heads=4,
            head_dim=128,
            is_window=False,
            commit_ring=False,
            page_or_window=128,
            window_left=-1,
            rel_extent=128,
            max_batch=8065,
            max_q_per_req=1,
            max_total_q=8065,
            sm_count=170,
        )
        base_budget = _valid_config(split_kv=False, max_splits=1)
        assert tuning_mod._split_kv_max_splits(q_budget, base_budget) == 1
        q_padded_budget = RelativeDecodeQuery(
            num_q_heads=63,
            num_kv_heads=1,
            head_dim=128,
            is_window=False,
            commit_ring=False,
            page_or_window=128,
            window_left=-1,
            rel_extent=128,
            max_batch=60,
            max_q_per_req=1,
            max_total_q=4097,
            sm_count=170,
        )
        def_padded = tuning_mod.TUNING.default_config(q_padded_budget, None)
        assert (def_padded.split_kv, def_padded.max_splits) == (False, 1)
        assert tuning_mod._split_kv_max_splits(q_padded_budget, def_padded) == 1

        # Disjoint slices of one storage and interleaved packed [N, 2, P, Hkv, D] KV views work cleanly.
        shared_qg = torch.empty(2 * T, HQ, D, dtype=torch.bfloat16, device=dev)
        shared_qg[:T].copy_(q)
        shared_qg[T:].zero_()
        b_disj = _bind(q=shared_qg[:T], gated=shared_qg[T:])
        relative_decode.run(b_disj)
        torch.cuda.synchronize()
        assert torch.isfinite(shared_qg[T:]).all()

        # Disjoint non-periodic strided slices of one arena (e.g. rows {0, 2} vs {1, 4})
        # are accepted by exact interval comparison, while a pair sharing row 4 is rejected.
        arena_qg = torch.empty(5, HQ, D, dtype=torch.bfloat16, device=dev)
        arena_qg[0:4:2].copy_(q)
        arena_qg[1:5:3].zero_()
        b_arena_disj = _bind(q=arena_qg[0:4:2], gated=arena_qg[1:5:3])
        relative_decode.run(b_arena_disj)
        torch.cuda.synchronize()
        assert torch.isfinite(arena_qg[1:5:3]).all()
        with pytest.raises(ValueError, match="must not overlap"):
            _bind(
                q=arena_qg[0:5:2][:T],
                gated=arena_qg[2:5:2],
            )
        # Direct 3-row vs 2-row sharing row 4 (via exact helper on CUDA arena).
        with pytest.raises(ValueError, match="must not overlap"):
            prep_mod._check_writable_disjoint(
                (("gated", arena_qg[1:5:3]),),
                (("q", arena_qg[0:5:2]), ("gated", arena_qg[1:5:3])),
            )

        kv_packed = torch.zeros(4, 2, P, HKV, D, dtype=torch.uint8, device=dev)
        out_packed = torch.full_like(gated, float("nan"))
        b_packed = _bind(
            k_cache=kv_packed[:, 0], v_cache=kv_packed[:, 1], gated=out_packed
        )
        relative_decode.run(b_packed)
        torch.cuda.synchronize()
        assert torch.isfinite(out_packed).all()

        # 4. Direct Binding(...) bypass, dataclasses.replace, and post-bind resize_() caught by run().
        valid_b = _bind()
        with pytest.raises(ValueError, match="softmax_scale"):
            relative_decode.run(replace(valid_b, softmax_scale=float("nan")))
        with pytest.raises(ValueError, match="must not overlap"):
            relative_decode.run(replace(valid_b, gated=q))
        with pytest.raises(ValueError, match="does not match this prepared state"):
            plan_unsplit._prepared.state.run(valid_b)

        resized_gated = torch.empty(T, HQ, D, dtype=torch.bfloat16, device=dev)
        b_resize = _bind(gated=resized_gated)
        resized_gated.resize_(1, HQ, D)
        with pytest.raises(ValueError, match="gated shape"):
            relative_decode.run(b_resize)

        shrunk_gated = torch.empty(T, HQ, D, dtype=torch.bfloat16, device=dev)
        b_shrunk = _bind(gated=shrunk_gated)
        shrunk_gated.untyped_storage().resize_(16)
        with pytest.raises(ValueError, match="backing storage"):
            relative_decode.run(b_shrunk)

        # 5. Autograd (including writable FP32 scratch), forward-mode AD, inference tensor, lazy neg views.
        o_grad = torch.empty(
            specs[0].shape, dtype=torch.float32, device=dev, requires_grad=True
        )
        lse_grad = torch.empty(
            specs[1].shape, dtype=torch.float32, device=dev, requires_grad=True
        )
        with torch.no_grad():
            with pytest.raises(RuntimeError, match="writable tensor o_part"):
                _bind(sc=(o_grad, lse_buf, meta_buf))
            with pytest.raises(RuntimeError, match="writable tensor lse_part"):
                _bind(sc=(o_buf, lse_grad, meta_buf))
            with pytest.raises(RuntimeError, match="writable tensor o_part"):
                relative_decode.run(replace(valid_b, o_part=o_grad))
            with pytest.raises(RuntimeError, match="writable tensor lse_part"):
                relative_decode.run(replace(valid_b, lse_part=lse_grad))

        q_grad = q.clone().requires_grad_(True)
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                _bind(q=q_grad)
        with torch.no_grad():
            b_ng = _bind(q=q_grad)
            relative_decode.run(b_ng)
            torch.cuda.synchronize()
        # Re-enabling grad after no_grad bind must still reject grad-requiring operands (including 1-D sink).
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                relative_decode.run(b_ng)
        sink_1d_grad = sink[0].clone().requires_grad_(True)
        with torch.no_grad():
            b_sink1d = _bind(sink=sink_1d_grad)
            relative_decode.run(b_sink1d)
            torch.cuda.synchronize()
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                relative_decode.run(b_sink1d)
        sink_1d_clean = sink[0].clone()
        b_sink1d_clean = _bind(sink=sink_1d_clean)
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                relative_decode.run(
                    replace(
                        b_sink1d_clean,
                        sink=b_sink1d_clean.sink.detach().requires_grad_(True),
                    )
                )
        # Post-bind requires_grad_(True) on the original 1-D raw sink is caught.
        sink_1d_mut_raw = sink[0].clone()
        b_sink1d_mut_raw = _bind(sink=sink_1d_mut_raw)
        sink_1d_mut_raw.requires_grad_(True)
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                relative_decode.run(b_sink1d_mut_raw)
        # Rebinding storage on binding.sink via set_() (both distinct and same-storage 2-D matrix)
        # executes the rebound operand rather than stale raw_sink.
        nv_strong = torch.full_like(new_v, 2.0)
        sink_1d_rebind = torch.full((HQ,), -100.0, dtype=torch.bfloat16, device=dev)
        out_rebind = torch.empty_like(gated)
        b_sink1d_rebind = _bind(new_v=nv_strong, sink=sink_1d_rebind, gated=out_rebind)
        relative_decode.run(b_sink1d_rebind)
        torch.cuda.synchronize()
        assert out_rebind.abs().max().item() > 1e-2
        other_sink_2d = torch.full((T, HQ), 100.0, dtype=torch.bfloat16, device=dev)
        b_sink1d_rebind.sink.set_(other_sink_2d)
        relative_decode.run(b_sink1d_rebind)
        torch.cuda.synchronize()
        assert out_rebind.abs().max().item() < 1e-3

        sink_matrix = torch.empty((T, HQ), dtype=torch.bfloat16, device=dev)
        sink_matrix[0].fill_(-100.0)
        sink_matrix[1:].fill_(100.0)
        out_mat = torch.empty_like(gated)
        b_sink_mat = _bind(new_v=nv_strong, sink=sink_matrix[0], gated=out_mat)
        b_sink_mat.sink.set_(sink_matrix)
        relative_decode.run(b_sink_mat)
        torch.cuda.synchronize()
        assert out_mat[0].abs().max().item() > 1e-2
        assert out_mat[1:].abs().max().item() < 1e-3
        # Post-bind requires_grad_(True) on a caller-owned flat FP32 scratch buffer is caught,
        # whereas rebinding o_part to a disjoint slice of the same arena detaches the original o_half0.
        o_elems = math.prod(specs[0].shape)
        o_arena = torch.empty(2 * o_elems, dtype=torch.float32, device=dev)
        o_flat_mut = o_arena[:o_elems]
        b_sc_mut = _bind(sc=(o_flat_mut, lse_buf, meta_buf))
        o_flat_mut.requires_grad_(True)
        with pytest.raises(RuntimeError, match="writable tensor o_part"):
            relative_decode.run(b_sc_mut)
        o_arena2 = torch.empty(2 * o_elems, dtype=torch.float32, device=dev)
        o_half0 = o_arena2[:o_elems]
        o_half1 = o_arena2[o_elems:].view(specs[0].shape)
        b_sc_rebind = _bind(sc=(o_half0, lse_buf, meta_buf))
        b_sc_rebind.o_part.set_(o_half1)
        o_half0.requires_grad_(True)
        # Rebound o_part points to o_half1, disjoint from the original o_half0, so run() succeeds.
        relative_decode.run(b_sc_rebind)
        torch.cuda.synchronize()
        b_sink1d_clean.sink.requires_grad_(True)
        with torch.enable_grad():
            with pytest.raises(RuntimeError, match="inference-only"):
                relative_decode.run(b_sink1d_clean)

        # Fast path on unchanged bound operands avoids repeating aliasing/scratch_specs sweeps,
        # and refreshes after a valid in-place set_() rebind while still catching later mutations.
        disjoint_calls = 0
        scratch_calls = 0
        orig_disjoint = prep_mod._check_writable_disjoint
        orig_scratch = prep_mod.scratch_specs

        def _count_disjoint(*args, **kwargs):
            nonlocal disjoint_calls
            disjoint_calls += 1
            return orig_disjoint(*args, **kwargs)

        def _count_scratch(*args, **kwargs):
            nonlocal scratch_calls
            scratch_calls += 1
            return orig_scratch(*args, **kwargs)

        prep_mod._check_writable_disjoint = _count_disjoint  # type: ignore[assignment]
        prep_mod.scratch_specs = _count_scratch  # type: ignore[assignment]
        try:
            relative_decode.run(valid_b)
            relative_decode.run(valid_b)
            torch.cuda.synchronize()
            assert disjoint_calls == 0
            assert scratch_calls == 0
            # Valid in-place set_() on binding.sink triggers one fallback validation, refreshes
            # the snapshot, and returns subsequent eager calls to the zero-fallback fast path.
            rebind_sink_1d = torch.full((HQ,), -100.0, dtype=torch.bfloat16, device=dev)
            rebind_sink_2d = torch.full(
                (T, HQ), 100.0, dtype=torch.bfloat16, device=dev
            )
            b_refresh = _bind(sink=rebind_sink_1d)
            disjoint_calls = 0
            relative_decode.run(b_refresh)
            assert disjoint_calls == 0
            b_refresh.sink.set_(rebind_sink_2d)
            relative_decode.run(b_refresh)
            assert disjoint_calls == 1
            relative_decode.run(b_refresh)
            relative_decode.run(b_refresh)
            torch.cuda.synchronize()
            assert disjoint_calls == 1
            assert scratch_calls == 0
            # Subsequent invalid mutation after refresh is still caught.
            b_refresh.sink.requires_grad_(True)
            with torch.enable_grad():
                with pytest.raises(RuntimeError, match="inference-only"):
                    relative_decode.run(b_refresh)
            assert disjoint_calls == 2
            # Mutating requires_grad in place invalidates the snapshot and triggers full validation.
            mut_q = q.clone()
            b_mut = _bind(q=mut_q)
            disjoint_calls = 0
            relative_decode.run(b_mut)
            assert disjoint_calls == 0
            mut_q.requires_grad_(True)
            with torch.enable_grad():
                with pytest.raises(RuntimeError, match="inference-only"):
                    relative_decode.run(b_mut)
            assert disjoint_calls == 1
        finally:
            prep_mod._check_writable_disjoint = orig_disjoint  # type: ignore[assignment]
            prep_mod.scratch_specs = orig_scratch  # type: ignore[assignment]

        with torch.autograd.forward_ad.dual_level(), torch.no_grad():
            q_dual = torch.autograd.forward_ad.make_dual(q, torch.ones_like(q))
            with pytest.raises(RuntimeError, match="forward-mode autograd"):
                _bind(q=q_dual)
            q_mut_dual = q.clone()
            b_mut_dual = _bind(q=q_mut_dual)
            q_mut_dual.copy_(q_dual)
            with pytest.raises(RuntimeError, match="forward-mode autograd"):
                relative_decode.run(b_mut_dual)

        with torch.inference_mode():
            gated_inf = torch.empty_like(gated)
        with pytest.raises(RuntimeError, match="Cannot mutate inference tensor"):
            _bind(gated=gated_inf)

        with pytest.raises(ValueError, match="negative view"):
            _bind(q=torch._neg_view(q))
        with pytest.raises(ValueError, match="negative view"):
            _bind(gated=torch._neg_view(gated))

        # 6. Version counter increments on all mutated tensors (saved-tensor backward check).
        gated_v = torch.ones_like(gated)
        k_v = k_cache.clone()
        v_v = v_cache.clone()
        p = torch.ones_like(gated_v, requires_grad=True)
        loss = (p * gated_v).sum()
        v_g0, v_k0, v_v0, v_o0, v_l0 = (
            gated_v._version,
            k_v._version,
            v_v._version,
            o_buf._version,
            lse_buf._version,
        )
        b_ver = _bind(gated=gated_v, k_cache=k_v, v_cache=v_v)
        relative_decode.run(b_ver)
        assert gated_v._version == v_g0 + 1
        assert k_v._version == v_k0 + 1
        assert v_v._version == v_v0 + 1
        assert o_buf._version == v_o0 + 1
        assert lse_buf._version == v_l0 + 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()

        # Releasing a plan invalidates retained state.run(binding) handles, including
        # bindings captured inside prepare_call with no intervening bind/run after publish.
        state_unsplit = plan_unsplit._prepared.state
        b_unsplit = relative_decode.bind(
            plan_unsplit,
            scratch=unsplit_scratch,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=gated,
        )
        session.release(plan_unsplit)
        with pytest.raises(RuntimeError, match="closed"):
            state_unsplit.run(b_unsplit)

    # Binding captured during prepare_call (before publish) must also reject after release.
    plan_pre_pub = relative_decode.plan(caps, override=unsplit_cfg)
    captured_pre_pub: list[tuple[object, object]] = []
    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:

        def _capture_pre_pub(st):
            sc_pre = [
                torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in prep_mod.scratch_specs(st.query, st.config, st.device)
            ]
            b_cap = st.bind(
                plan=plan_pre_pub,
                scratch=sc_pre,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=gated,
            )
            captured_pre_pub.append((st, b_cap))
            return PreparedCall(run=lambda: None, owners=tuple(sc_pre))

        session.prepare(
            (plan_pre_pub.request(name="pre_pub_rel", prepare_call=_capture_pre_pub),)
        )
        session.release(plan_pre_pub)
        pre_state, pre_binding = captured_pre_pub[0]
        with pytest.raises(RuntimeError, match="closed"):
            pre_state.run(pre_binding)
        # Re-preparing plan_pre_pub with a new state must still reject the never-executed
        # pre_binding from the released state via public relative_decode.run().
        session.prepare(
            (
                plan_pre_pub.request(
                    name="pre_pub_rel_reprep",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        with pytest.raises(ValueError, match="does not match this prepared state"):
            relative_decode.run(pre_binding)

    # 7. Windowed staged mode (commit_ring=False): staged_k/v version bumps, k/v_cache unchanged.
    caps_staged = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=False,
        page_or_window=P,
        window_left=P - 1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    plan_staged = relative_decode.plan(caps_staged, override=unsplit_cfg)
    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan_staged.request(
                    name="contract_staged",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        sc_staged = [
            torch.empty(sp.shape, dtype=sp.dtype, device=dev)
            for sp in plan_staged.scratch_specs()
        ]
        sk = torch.zeros(B, P + Q, HKV, D, dtype=torch.uint8, device=dev)
        sv = torch.zeros(B, P + Q, HKV, D, dtype=torch.uint8, device=dev)
        srows = torch.tensor([0, 1], dtype=torch.int64, device=dev)
        kc_ro = k_cache.clone()
        vc_ro = v_cache.clone()
        out_st = torch.empty_like(gated)
        with pytest.raises(ValueError, match="must not overlap"):
            relative_decode.bind(
                plan_staged,
                scratch=sc_staged,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=kc_ro,
                v_cache=vc_ro,
                staged_k=sk,
                staged_v=sk,
                state_rows=srows,
                starts=starts,
                cu_seqlens_q=cu_seqlens_q,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out_st,
            )
        v_kc0, v_vc0, v_sk0, v_sv0, v_out0 = (
            kc_ro._version,
            vc_ro._version,
            sk._version,
            sv._version,
            out_st._version,
        )
        b_st = relative_decode.bind(
            plan_staged,
            scratch=sc_staged,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=kc_ro,
            v_cache=vc_ro,
            staged_k=sk,
            staged_v=sv,
            state_rows=srows,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_st,
        )
        relative_decode.run(b_st)
        torch.cuda.synchronize()
        assert kc_ro._version == v_kc0
        assert vc_ro._version == v_vc0
        assert sk._version == v_sk0 + 1
        assert sv._version == v_sv0 + 1
        assert out_st._version == v_out0 + 1


@pytest.mark.parametrize("split_kv", [False, True], ids=["unsplit", "split"])
def test_cuda_device_metadata_guards_zero_oob_and_xid_free(split_kv: bool) -> None:
    """Malformed device-side metadata (including multi-request races) never corrupts cache or output."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    B, Q, HQ, HKV, D, P = 2, 1, 12, 2, 128, 64
    T = 2
    cfg = RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=2,
        min_tiles_per_split=2,
    )
    caps_win = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=True,
        page_or_window=P,
        window_left=P - 1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    caps_pg = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=False,
        commit_ring=False,
        page_or_window=P,
        window_left=-1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    plan_win = relative_decode.plan(caps_win, override=cfg)
    plan_pg = relative_decode.plan(caps_pg, override=cfg)

    q = torch.ones(T, HQ, D, dtype=torch.bfloat16, device=dev)
    new_k = torch.ones(T, HKV, D, dtype=torch.bfloat16, device=dev)
    new_v = torch.ones(T, HKV, D, dtype=torch.bfloat16, device=dev)
    k_cache = torch.zeros(3, P, HKV, D, dtype=torch.uint8, device=dev)
    v_cache = torch.zeros(3, P, HKV, D, dtype=torch.uint8, device=dev)
    bias = torch.zeros(T, HQ, P, dtype=torch.bfloat16, device=dev)
    gate = torch.zeros(T, HQ, D, dtype=torch.bfloat16, device=dev)
    sink = torch.zeros(T, HQ, dtype=torch.bfloat16, device=dev)
    sentinel = torch.full_like(q, 7.0)

    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan_win.request(
                    name=f"guard_win_{split_kv}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                plan_pg.request(
                    name=f"guard_pg_{split_kv}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        sc_win = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_win.scratch_specs()
        ]
        sc_pg = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan_pg.scratch_specs()
        ]

        # Windowed invalid metadata: global non-monotonic cu_seqlens_q (including [0, 1, 0]
        # padding race), bad prefix/overflow, negative/overflowing start, OOB/duplicate state_rows.
        bad_win_cases = [
            ([1, 1, 2], [0, 0], [0, 1]),
            ([0, -1, 1], [0, 0], [0, 1]),
            ([0, 1, 0], [0, 0], [0, 1]),
            ([0, 2, 1], [0, 0], [0, 1]),
            ([0, 1, 3], [0, 0], [0, 1]),
            ([0, 1, 2], [-1, -1], [0, 1]),
            ([0, 1, 2], [1 << 32, 1 << 32], [0, 1]),
            ([0, 1, 2], [(1 << 31) - 1, (1 << 31) - 1], [0, 1]),
            ([0, 1, 2], [16, 16], [3, 3]),
            ([0, 1, 2], [16, 16], [-1, -1]),
            ([0, 1, 2], [16, 16], [0, 0]),  # duplicate writable state_row race
        ]
        for bad_cu, bad_starts, bad_srows in bad_win_cases:
            k_c = k_cache.clone()
            v_c = v_cache.clone()
            out = sentinel.clone()
            b = relative_decode.bind(
                plan_win,
                scratch=sc_win,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_c,
                v_cache=v_c,
                state_rows=torch.tensor(bad_srows, dtype=torch.int64, device=dev),
                starts=torch.tensor(bad_starts, dtype=torch.int64, device=dev),
                cu_seqlens_q=torch.tensor(bad_cu, dtype=torch.int32, device=dev),
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out,
            )
            relative_decode.run(b)
            torch.cuda.synchronize()
            assert torch.equal(k_c, k_cache)
            assert torch.equal(v_c, v_cache)
            assert torch.equal(out, sentinel)

        # Negative int64 state_row (-2**32 + 3) with zero history must stay negative
        # and never wrap to +3 (which would write OOB past cache_rows=3).
        k_wrap = k_cache.clone()
        v_wrap = v_cache.clone()
        out_wrap = torch.full_like(q, float("nan"))
        b_wrap = relative_decode.bind(
            plan_win,
            scratch=sc_win,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_wrap,
            v_cache=v_wrap,
            state_rows=torch.tensor(
                [-(1 << 32) + 3, -(1 << 32) + 3], dtype=torch.int64, device=dev
            ),
            starts=torch.tensor([0, 0], dtype=torch.int64, device=dev),
            cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_wrap,
        )
        relative_decode.run(b_wrap)
        torch.cuda.synchronize()
        assert torch.equal(k_wrap, k_cache)
        assert torch.equal(v_wrap, v_cache)
        assert torch.isfinite(out_wrap).all()

        # Zero-history window (window_left=0) at an unaligned start (start=1) with
        # state_row=-1 has zero historical keys and must produce valid finite output.
        caps_w0 = relative_decode.Caps(
            device=dev,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            head_dim=D,
            is_window=True,
            commit_ring=True,
            page_or_window=P,
            window_left=0,
            rel_extent=P,
            max_batch=B,
            max_q_per_req=Q,
            max_total_q=T,
        )
        plan_w0 = relative_decode.plan(caps_w0, override=cfg)
        with PreparationSession(device=dev, autotune=False, cache_dir=None) as sess_w0:
            sess_w0.prepare(
                (
                    plan_w0.request(
                        name=f"guard_w0_{split_kv}",
                        prepare_call=lambda _s: PreparedCall(run=lambda: None),
                    ),
                )
            )
            sc_w0 = [
                torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                for sp in plan_w0.scratch_specs()
            ]
            k_w0 = k_cache.clone()
            v_w0 = v_cache.clone()
            out_w0 = torch.full_like(q, float("nan"))
            b_w0 = relative_decode.bind(
                plan_w0,
                scratch=sc_w0,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_w0,
                v_cache=v_w0,
                state_rows=torch.tensor([-1, -1], dtype=torch.int64, device=dev),
                starts=torch.tensor([1, 1], dtype=torch.int64, device=dev),
                cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out_w0,
            )
            relative_decode.run(b_w0)
            torch.cuda.synchronize()
            assert torch.equal(k_w0, k_cache)
            assert torch.equal(v_w0, v_cache)
            assert torch.isfinite(out_w0).all()

        # Paged invalid metadata: width OOB, page ID OOB/negative, and intra-req read/write collision.
        # Cross-request writable page exclusivity is a caller contract (api.py).
        bad_pg_cases = [
            ([64, 64], [[0], [1]]),
            ([16, 16], [[3, 1], [3, 2]]),
            ([16, 16], [[-1, 1], [-1, 2]]),
            ([64, 64], [[0, 0], [1, 1]]),  # intra-request read/write collision
        ]
        for st_vals, bad_pt in bad_pg_cases:
            k_c = k_cache.clone()
            v_c = v_cache.clone()
            out = sentinel.clone()
            b = relative_decode.bind(
                plan_pg,
                scratch=sc_pg,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_c,
                v_cache=v_c,
                page_table=torch.tensor(bad_pt, dtype=torch.int32, device=dev),
                starts=torch.tensor(st_vals, dtype=torch.int64, device=dev),
                cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out,
            )
            relative_decode.run(b)
            torch.cuda.synchronize()
            assert torch.equal(k_c, k_cache)
            assert torch.equal(v_c, v_cache)
            assert torch.equal(out, sentinel)

        # Shared read-only historical prefix page (page 0) with exclusive writable pages
        # (pages 1 and 2) remains completely legal and matches the FP64 reference.
        torch.manual_seed(19)
        k_shared = (
            (torch.randn(3, P, HKV, D, device=dev) * 0.5)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        v_shared = (
            (torch.randn(3, P, HKV, D, device=dev) * 0.5)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        pt_shared = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32, device=dev)
        starts_shared = torch.tensor([64, 64], dtype=torch.int64, device=dev)
        cu_shared = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
        ref_shared = _ref_relative_decode_fp64(
            q,
            new_k,
            new_v,
            k_shared,
            v_shared,
            starts_shared,
            cu_shared,
            bias,
            gate,
            sink,
            is_window=False,
            page_or_window=P,
            window_left=-1,
            page_table=pt_shared,
            state_rows=None,
        )
        out_shared = torch.full_like(q, float("nan"))
        b_shared = relative_decode.bind(
            plan_pg,
            scratch=sc_pg,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_shared.clone(),
            v_cache=v_shared.clone(),
            page_table=pt_shared,
            starts=starts_shared,
            cu_seqlens_q=cu_shared,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_shared,
        )
        relative_decode.run(b_shared)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_shared, ref_shared, rtol=2e-2, atol=2e-2)


def test_cuda_merge_kernel_over_32_splits_and_abort_sentinel() -> None:
    """Direct RelativeDecodeMergeKernel test exercises the active > 32 split path."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    import cutlass
    from b12x._lib.utils.device import current_cuda_stream
    from b12x.attention._shared._relative_prep import kernel_operand
    from b12x.attention.relative_decode._kernel import RelativeDecodeMergeKernel

    HQ, D, S = 12, 128, 40
    kernel = RelativeDecodeMergeKernel(
        num_q_heads=HQ,
        max_q_per_req=1,
        is_window=False,
        commit_ring=False,
        page_or_window=16,
        window_left=-1,
        stage_rows=16,
        min_tiles_per_split=1,
    )
    o_part = torch.zeros((1, HQ, S, D), dtype=torch.float32, device=dev)
    o_part[:, :, -1, :] = 1.0
    lse_part = torch.empty((1, HQ, S, 2), dtype=torch.float32, device=dev)
    large_m = float(1 << 30)
    lse_part[..., 0] = large_m
    lse_part[..., 1] = 1.0
    starts = torch.tensor([S * 16], dtype=torch.int64, device=dev)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    gate = torch.zeros((1, HQ, D), dtype=torch.bfloat16, device=dev)
    sink = torch.full((1, HQ), large_m, dtype=torch.bfloat16, device=dev)
    gated = torch.full((1, HQ, D), float("nan"), dtype=torch.bfloat16, device=dev)
    meta_status = torch.zeros((2,), dtype=torch.int32, device=dev)

    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        kernel(
            kernel_operand(o_part, cutlass.Float32, 16),
            kernel_operand(lse_part, cutlass.Float32, 8),
            kernel_operand(starts, cutlass.Int64, 8),
            kernel_operand(cu_seqlens_q, cutlass.Int32, 4),
            kernel_operand(gate, cutlass.BFloat16, 8),
            kernel_operand(sink, cutlass.BFloat16, 2),
            kernel_operand(gated, cutlass.BFloat16, 8),
            kernel_operand(meta_status, cutlass.Int32, 16),
            stream,
        )
        torch.cuda.synchronize()
    # Expected: (1/40) * sigmoid(log(40)) * sigmoid(0) = (1/40) * (40/41) * 0.5 = 1/82.
    torch.testing.assert_close(
        gated.float(),
        torch.full_like(gated, 1.0 / 82.0, dtype=torch.float32),
        atol=2e-3,
        rtol=2e-2,
    )

    # Abort sentinel in split index >= 32 preserves gated sentinel untouched.
    lse_part[:, :, 35, 1] = -1.0
    sentinel = torch.full((1, HQ, D), 5.0, dtype=torch.bfloat16, device=dev)
    gated_abort = sentinel.clone()
    with torch.cuda.device(dev):
        stream = current_cuda_stream()
        kernel(
            kernel_operand(o_part, cutlass.Float32, 16),
            kernel_operand(lse_part, cutlass.Float32, 8),
            kernel_operand(starts, cutlass.Int64, 8),
            kernel_operand(cu_seqlens_q, cutlass.Int32, 4),
            kernel_operand(gate, cutlass.BFloat16, 8),
            kernel_operand(sink, cutlass.BFloat16, 2),
            kernel_operand(gated_abort, cutlass.BFloat16, 8),
            kernel_operand(meta_status, cutlass.Int32, 16),
            stream,
        )
        torch.cuda.synchronize()
    assert torch.equal(gated_abort, sentinel)


def test_cuda_committed_ring_overlap_preserves_split_kv_parallelism() -> None:
    """Steady-state committed ring decode keeps split-KV active on 16/16 steps via boundary-tile routing."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    HQ, HKV, D = 12, 2, 128
    W_SIZE = 1024
    W_LEFT = 1023
    MAX_SPLITS = 8
    MIN_TILES = 4

    caps = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=True,
        page_or_window=W_SIZE,
        window_left=W_LEFT,
        rel_extent=W_SIZE,
        max_batch=1,
        max_q_per_req=1,
        max_total_q=1,
    )
    cfg = RelativeDecodeConfig(
        stage_rows=16,
        num_consumer_warps=2,
        num_stages=2,
        split_kv=True,
        max_splits=MAX_SPLITS,
        min_tiles_per_split=MIN_TILES,
    )
    plan = relative_decode.plan(caps, override=cfg)
    specs = plan.scratch_specs()
    o_buf = torch.empty(specs[0].shape, dtype=torch.float32, device=dev)
    lse_buf = torch.empty(specs[1].shape, dtype=torch.float32, device=dev)
    meta_buf = torch.empty(specs[2].shape, dtype=torch.int32, device=dev)

    torch.manual_seed(123)
    k_ring_init = (
        (torch.randn(1, W_SIZE, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    v_ring_init = (
        (torch.randn(1, W_SIZE, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    q = torch.randn(1, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_k = torch.randn(1, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_v = torch.randn(1, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    bias = torch.randn(1, HQ, W_SIZE, dtype=torch.bfloat16, device=dev) * 0.1
    gate = torch.randn(1, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    sink = torch.randn(HQ, dtype=torch.bfloat16, device=dev) * 0.5
    state_rows = torch.tensor([0], dtype=torch.int64, device=dev)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    out = torch.empty_like(q)

    with PreparationSession(device=dev, autotune=False, compile_workers=0) as session:
        session.prepare(
            (
                plan.request(
                    name="ring_split_kv",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            st.bind(
                                plan=plan,
                                scratch=(o_buf, lse_buf, meta_buf),
                                q=q,
                                new_k=new_k,
                                new_v=new_v,
                                k_cache=k_ring_init.clone(),
                                v_cache=v_ring_init.clone(),
                                state_rows=state_rows,
                                starts=torch.tensor(
                                    [1024], dtype=torch.int64, device=dev
                                ),
                                cu_seqlens_q=cu,
                                bias=bias,
                                gate=gate,
                                sink=sink,
                                gated=out,
                            )
                        )
                    ),
                ),
            )
        )
        # Test both ring_overlap=True offsets (1024, 1025, 1038) and non-overlap (1039).
        for start_val in (1024, 1025, 1038, 1039):
            k_ring = k_ring_init.clone()
            v_ring = v_ring_init.clone()
            starts = torch.tensor([start_val], dtype=torch.int64, device=dev)
            ref = _ref_relative_decode_fp64(
                q,
                new_k,
                new_v,
                k_ring,
                v_ring,
                starts,
                cu,
                bias,
                gate,
                sink,
                is_window=True,
                page_or_window=W_SIZE,
                window_left=W_LEFT,
                page_table=None,
                state_rows=state_rows,
            )
            o_buf.fill_(float("nan"))
            lse_buf.fill_(float("nan"))
            out_step = torch.full_like(q, float("nan"))
            b = relative_decode.bind(
                plan,
                scratch=(o_buf, lse_buf, meta_buf),
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_ring,
                v_cache=v_ring,
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=out_step,
            )
            relative_decode.run(b)
            torch.cuda.synchronize()
            torch.testing.assert_close(out_step, ref, rtol=2e-2, atol=2e-2)
            # All 8 splits must actively write finite (m_s, d_s) partials even when ring_overlap=True!
            assert torch.isfinite(lse_buf[0, :, :MAX_SPLITS, :]).all()
            assert (lse_buf[0, :, :MAX_SPLITS, 1] > 0).all()

    # Also verify multi-token qo_len=4 with ring_overlap=True (P=64, W_LEFT=60, max_q_per_req=4).
    caps_mt = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=True,
        page_or_window=64,
        window_left=60,
        rel_extent=64,
        max_batch=1,
        max_q_per_req=4,
        max_total_q=4,
    )
    cfg_mt = RelativeDecodeConfig(
        stage_rows=16,
        num_consumer_warps=2,
        num_stages=2,
        split_kv=True,
        max_splits=3,
        min_tiles_per_split=1,
    )
    plan_mt = relative_decode.plan(caps_mt, override=cfg_mt)
    specs_mt = plan_mt.scratch_specs()
    o_mt = torch.empty(specs_mt[0].shape, dtype=torch.float32, device=dev)
    lse_mt = torch.empty(specs_mt[1].shape, dtype=torch.float32, device=dev)
    meta_mt = torch.empty(specs_mt[2].shape, dtype=torch.int32, device=dev)
    k_mt_init = (
        (torch.randn(1, 64, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    v_mt_init = (
        (torch.randn(1, 64, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    q_mt = torch.randn(4, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    nk_mt = torch.randn(4, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    nv_mt = torch.randn(4, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    bias_mt = torch.randn(4, HQ, 64, dtype=torch.bfloat16, device=dev) * 0.1
    gate_mt = torch.randn(4, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    cu_mt = torch.tensor([0, 4], dtype=torch.int32, device=dev)
    out_mt = torch.empty_like(q_mt)
    with PreparationSession(device=dev, autotune=False, compile_workers=0) as session:
        session.prepare(
            (
                plan_mt.request(
                    name="ring_split_mt",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            st.bind(
                                plan=plan_mt,
                                scratch=(o_mt, lse_mt, meta_mt),
                                q=q_mt,
                                new_k=nk_mt,
                                new_v=nv_mt,
                                k_cache=k_mt_init.clone(),
                                v_cache=v_mt_init.clone(),
                                state_rows=state_rows,
                                starts=torch.tensor(
                                    [64], dtype=torch.int64, device=dev
                                ),
                                cu_seqlens_q=cu_mt,
                                bias=bias_mt,
                                gate=gate_mt,
                                sink=sink,
                                gated=out_mt,
                            )
                        )
                    ),
                ),
            )
        )
        for start_val, expected_splits in ((64, 3), (65, 2), (79, 3), (80, 3)):
            k_mt = k_mt_init.clone()
            v_mt = v_mt_init.clone()
            st_mt = torch.tensor([start_val], dtype=torch.int64, device=dev)
            ref_mt = _ref_relative_decode_fp64(
                q_mt,
                nk_mt,
                nv_mt,
                k_mt,
                v_mt,
                st_mt,
                cu_mt,
                bias_mt,
                gate_mt,
                sink,
                is_window=True,
                page_or_window=64,
                window_left=60,
                page_table=None,
                state_rows=state_rows,
            )
            lse_mt.fill_(float("nan"))
            out_step = torch.full_like(q_mt, float("nan"))
            b_mt = relative_decode.bind(
                plan_mt,
                scratch=(o_mt, lse_mt, meta_mt),
                q=q_mt,
                new_k=nk_mt,
                new_v=nv_mt,
                k_cache=k_mt,
                v_cache=v_mt,
                state_rows=state_rows,
                starts=st_mt,
                cu_seqlens_q=cu_mt,
                bias=bias_mt,
                gate=gate_mt,
                sink=sink,
                gated=out_step,
            )
            relative_decode.run(b_mt)
            torch.cuda.synchronize()
            torch.testing.assert_close(out_step, ref_mt, rtol=2e-2, atol=2e-2)
            assert torch.isfinite(lse_mt[:, :, :expected_splits, :]).all()
            assert (lse_mt[:, :, :expected_splits, 1] > 0).all()
            if expected_splits < 3:
                assert torch.isnan(lse_mt[:, :, expected_splits:, :]).all()


def test_cuda_retain_benchmark_call_and_lifecycle(tmp_path) -> None:
    """retain_benchmark_call=True binds and executes after prepare() while preserving release/wrong-plan guards."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    B, Q, HQ, HKV, D, P = 2, 1, 12, 2, 128, 64
    T = B * Q
    caps = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=True,
        page_or_window=P,
        window_left=P - 1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    torch.manual_seed(77)
    q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_k = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_v = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    k_init = (
        (torch.randn(B, P, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    v_init = (
        (torch.randn(B, P, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    state_rows = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    starts = torch.tensor([16, 24], dtype=torch.int64, device=dev)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    bias = torch.randn(T, HQ, P, dtype=torch.bfloat16, device=dev) * 0.1
    gate = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    sink = torch.randn(HQ, dtype=torch.bfloat16, device=dev) * 0.5
    ref = _ref_relative_decode_fp64(
        q,
        new_k,
        new_v,
        k_init,
        v_init,
        starts,
        cu,
        bias,
        gate,
        sink,
        is_window=True,
        page_or_window=P,
        window_left=P - 1,
        page_table=None,
        state_rows=state_rows,
    )

    plan_retain = relative_decode.plan(caps)
    plan_other = relative_decode.plan(caps)
    retained_states: list[object] = []

    def _bench_factory(state):
        retained_states.append(state)
        sc = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in prep_mod.scratch_specs(state.query, state.config, state.device)
        ]
        k_tmp = k_init.clone()
        v_tmp = v_init.clone()
        out_tmp = torch.full_like(q, float("nan"))
        binding = state.bind(
            plan=plan_retain,
            scratch=sc,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_tmp,
            v_cache=v_tmp,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_tmp,
        )
        return PreparedCall(
            run=lambda b=binding: state.run(b),
            output=out_tmp,
            produce=lambda: (k_tmp.copy_(k_init), v_tmp.copy_(v_init)),
            owners=(k_tmp, v_tmp, out_tmp, *sc),
        )

    with PreparationSession(device=dev, autotune=True, cache_dir=tmp_path) as session:
        result = session.prepare(
            (
                plan_retain.request(
                    name="reldec_retain",
                    prepare_call=_bench_factory,
                    benchmark_call=_bench_factory,
                    retain_benchmark_call=True,
                ),
                plan_other.request(
                    name="reldec_other",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert "reldec_retain" in result.benchmark_calls
        retained_call = result.benchmark_calls["reldec_retain"]
        assert retained_call.produce is not None
        retained_call.produce()
        retained_call.run()
        torch.cuda.synchronize()
        torch.testing.assert_close(retained_call.output, ref, rtol=2e-2, atol=2e-2)

        # Retained benchmark state must still reject binding against a different plan.
        bench_state = retained_states[-1]
        assert bench_state is not plan_retain._prepared.state
        sc_wrong = [
            torch.empty(sp.shape, dtype=sp.dtype, device=dev)
            for sp in prep_mod.scratch_specs(bench_state.query, bench_state.config, dev)
        ]
        with pytest.raises(ValueError, match="does not match this prepared state"):
            bench_state.bind(
                plan=plan_other,
                scratch=sc_wrong,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_init.clone(),
                v_cache=v_init.clone(),
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=torch.empty_like(q),
            )

        # Serving state works independently while and after result.close().
        sc_serve = [
            torch.empty(sp.shape, dtype=sp.dtype, device=dev)
            for sp in plan_retain.scratch_specs()
        ]
        k_serve = k_init.clone()
        v_serve = v_init.clone()
        out_serve = torch.full_like(q, float("nan"))
        b_serve = relative_decode.bind(
            plan_retain,
            scratch=sc_serve,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_serve,
            v_cache=v_serve,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_serve,
        )
        result.close()
        relative_decode.run(b_serve)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_serve, ref, rtol=2e-2, atol=2e-2)

        # Releasing plan_retain invalidates both serving and retained benchmark states.
        session.release(plan_retain)
        with pytest.raises(RuntimeError, match="closed"):
            bench_state.bind(
                plan=plan_retain,
                scratch=sc_wrong,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_init.clone(),
                v_cache=v_init.clone(),
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=torch.empty_like(q),
            )

    # Re-preparing an already-prepared plan (autotune=False -> autotune=True replacement)
    # publishes a usable serving state, lets a prepare_call binding created before replacement
    # transition onto the new serving payload, and still rejects after release.
    plan_reprep = relative_decode.plan(caps)
    reprep_bindings: list[
        tuple[object, object, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = []

    def _reprep_factory(state):
        sc = [
            torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in prep_mod.scratch_specs(state.query, state.config, state.device)
        ]
        k_tmp = k_init.clone()
        v_tmp = v_init.clone()
        out_tmp = torch.full_like(q, float("nan"))
        binding = state.bind(
            plan=plan_reprep,
            scratch=sc,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_tmp,
            v_cache=v_tmp,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_tmp,
        )
        reprep_bindings.append((state, binding, k_tmp, v_tmp, out_tmp))
        return PreparedCall(
            run=lambda b=binding: state.run(b),
            output=out_tmp,
            produce=lambda: (k_tmp.copy_(k_init), v_tmp.copy_(v_init)),
            owners=(k_tmp, v_tmp, out_tmp, *sc),
        )

    with PreparationSession(device=dev, autotune=False, cache_dir=tmp_path) as s_rep:
        s_rep.prepare(
            (plan_reprep.request(name="reprep_a", prepare_call=_reprep_factory),)
        )
        old_state = plan_reprep._prepared.state
        reprep_bindings.clear()
        s_rep.prepare(
            (
                plan_reprep.request(
                    name="reprep_b",
                    prepare_call=_reprep_factory,
                    benchmark_call=_reprep_factory,
                ),
            ),
            autotune=True,
        )
        # Reusing the binding captured in the replacement serving state's prepare_call works.
        new_state = plan_reprep._prepared.state
        rep_matches = [entry for entry in reprep_bindings if entry[0] is new_state]
        assert rep_matches
        _, cap_binding, cap_k, cap_v, cap_out = rep_matches[-1]
        cap_k.copy_(k_init)
        cap_v.copy_(v_init)
        cap_out.fill_(float("nan"))
        new_state.run(cap_binding)
        torch.cuda.synchronize()
        torch.testing.assert_close(cap_out, ref, rtol=2e-2, atol=2e-2)

        sc_rep = [
            torch.empty(sp.shape, dtype=sp.dtype, device=dev)
            for sp in plan_reprep.scratch_specs()
        ]
        out_rep = torch.full_like(q, float("nan"))
        b_rep = relative_decode.bind(
            plan_reprep,
            scratch=sc_rep,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_init.clone(),
            v_cache=v_init.clone(),
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_rep,
        )
        relative_decode.run(b_rep)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_rep, ref, rtol=2e-2, atol=2e-2)
        with pytest.raises((ValueError, RuntimeError)):
            old_state.bind(
                plan=plan_reprep,
                scratch=sc_rep,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_init.clone(),
                v_cache=v_init.clone(),
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=torch.empty_like(q),
            )
        s_rep.release(plan_reprep)
        with pytest.raises(RuntimeError, match="closed"):
            new_state.run(cap_binding)
        # Even if plan_reprep is prepared again with a fresh state, public api.run
        # must still reject the stale cap_binding from the released publication.
        s_rep.prepare(
            (plan_reprep.request(name="reprep_c", prepare_call=_reprep_factory),)
        )
        with pytest.raises(RuntimeError, match="closed"):
            relative_decode.run(cap_binding)

    # Equivalent shared declarations alias one prepared payload and remain usable
    # after the original owner declaration is released.
    shared_a = replace(relative_decode.plan(caps), shared=True)
    shared_b = replace(relative_decode.plan(caps), shared=True)
    with PreparationSession(device=dev, autotune=False, cache_dir=tmp_path) as s_shared:
        s_shared.prepare(
            (
                shared_a.request(
                    name="shared_a",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                shared_b.request(
                    name="shared_b",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        assert shared_a.prepared is not None
        assert shared_a.prepared is shared_b.prepared
        shared_state = shared_a.prepared.state

        sc_shared = [
            torch.empty(sp.shape, dtype=sp.dtype, device=dev)
            for sp in shared_b.scratch_specs()
        ]
        k_sb = k_init.clone()
        v_sb = v_init.clone()
        out_sb = torch.full_like(q, float("nan"))
        b_shared = relative_decode.bind(
            shared_b,
            scratch=sc_shared,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_sb,
            v_cache=v_sb,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_sb,
        )
        relative_decode.run(b_shared)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_sb, ref, rtol=2e-2, atol=2e-2)

        # Release original owner; shared alias must continue to run and bind cleanly.
        s_shared.release(shared_a)
        assert shared_a.prepared is None
        assert shared_b.prepared is not None
        k_sb.copy_(k_init)
        v_sb.copy_(v_init)
        out_sb.fill_(float("nan"))
        relative_decode.run(b_shared)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_sb, ref, rtol=2e-2, atol=2e-2)

        out_sb2 = torch.full_like(q, float("nan"))
        b_shared2 = relative_decode.bind(
            shared_b,
            scratch=sc_shared,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_init.clone(),
            v_cache=v_init.clone(),
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=out_sb2,
        )
        relative_decode.run(b_shared2)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_sb2, ref, rtol=2e-2, atol=2e-2)

        with pytest.raises(RuntimeError, match="closed"):
            shared_state.bind(
                plan=shared_a,
                scratch=sc_shared,
                q=q,
                new_k=new_k,
                new_v=new_v,
                k_cache=k_init.clone(),
                v_cache=v_init.clone(),
                state_rows=state_rows,
                starts=starts,
                cu_seqlens_q=cu,
                bias=bias,
                gate=gate,
                sink=sink,
                gated=torch.empty_like(q),
            )

        s_shared.release(shared_b)
        with pytest.raises(RuntimeError, match="closed"):
            shared_state.run(b_shared)


@pytest.mark.parametrize("split_kv", [False, True], ids=["unsplit", "split"])
def test_cuda_graph_capture_malformed_metadata_and_meta_status_reuse(
    split_kv: bool,
) -> None:
    """Once-per-launch meta_check preserves whole-batch no-write under CUDA graph capture and replay."""
    dev = require_b12x()
    if not relative_decode.is_supported(dev):
        pytest.skip("relative_decode unsupported on this device")

    B, Q, HQ, HKV, D, P = 2, 1, 12, 2, 128, 64
    T = B * Q
    cfg = RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=4 if split_kv else 1,
        stage_rows=16,
        num_stages=2,
        num_consumer_warps=2,
        min_tiles_per_split=1,
    )
    caps = relative_decode.Caps(
        device=dev,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        head_dim=D,
        is_window=True,
        commit_ring=True,
        page_or_window=P,
        window_left=P - 1,
        rel_extent=P,
        max_batch=B,
        max_q_per_req=Q,
        max_total_q=T,
    )
    plan = relative_decode.plan(caps, override=cfg)
    torch.manual_seed(91)
    q = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_k = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    new_v = torch.randn(T, HKV, D, dtype=torch.bfloat16, device=dev) * 0.5
    k_init = (
        (torch.randn(B, P, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    v_init = (
        (torch.randn(B, P, HKV, D, device=dev) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    k_cache = k_init.clone()
    v_cache = v_init.clone()
    state_rows = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    starts = torch.tensor([16, 20], dtype=torch.int64, device=dev)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    bias = torch.randn(T, HQ, P, dtype=torch.bfloat16, device=dev) * 0.1
    gate = torch.randn(T, HQ, D, dtype=torch.bfloat16, device=dev) * 0.5
    sink = torch.randn(HQ, dtype=torch.bfloat16, device=dev) * 0.5
    gated = torch.full_like(q, 3.0)

    ref = _ref_relative_decode_fp64(
        q,
        new_k,
        new_v,
        k_init,
        v_init,
        starts,
        cu,
        bias,
        gate,
        sink,
        is_window=True,
        page_or_window=P,
        window_left=P - 1,
        page_table=None,
        state_rows=state_rows,
    )

    with PreparationSession(device=dev, autotune=False, cache_dir=None) as session:
        session.prepare(
            (
                plan.request(
                    name="graph_meta",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        sc = [
            torch.empty(sp.shape, dtype=sp.dtype, device=dev)
            for sp in plan.scratch_specs()
        ]
        b = relative_decode.bind(
            plan,
            scratch=sc,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=gated,
        )
        # Warmup and capture once into a CUDA graph.
        relative_decode.run(b)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            relative_decode.run(b)
        torch.cuda.synchronize()

        # 1. Malformed cu_seqlens_q under graph replay: whole-batch no-write.
        k_cache.copy_(k_init)
        v_cache.copy_(v_init)
        gated.fill_(7.0)
        cu.copy_(torch.tensor([0, 2, 1], dtype=torch.int32, device=dev))
        state_rows.copy_(torch.tensor([0, 1], dtype=torch.int64, device=dev))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(k_cache, k_init)
        assert torch.equal(v_cache, v_init)
        assert torch.equal(gated, torch.full_like(gated, 7.0))

        # 2. Active state_rows collision under graph replay: colliding requests suppress writes.
        k_cache.copy_(k_init)
        v_cache.copy_(v_init)
        gated.fill_(5.0)
        cu.copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device=dev))
        state_rows.copy_(torch.tensor([0, 0], dtype=torch.int64, device=dev))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(k_cache, k_init)
        assert torch.equal(v_cache, v_init)
        assert torch.equal(gated, torch.full_like(gated, 5.0))

        # 3. Valid replay on the same captured graph overwrites meta_status cleanly and matches ref.
        k_cache.copy_(k_init)
        v_cache.copy_(v_init)
        gated.fill_(float("nan"))
        cu.copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device=dev))
        state_rows.copy_(torch.tensor([0, 1], dtype=torch.int64, device=dev))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(gated, ref, rtol=2e-2, atol=2e-2)
