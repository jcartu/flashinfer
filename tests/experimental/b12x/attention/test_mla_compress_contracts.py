"""Contract and regression tests for b12x.attention.mla_compress."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.attention import mla_compress as op
from b12x.attention.mla_compress import _cute, _impl, _preparation
from b12x.preparation import PreparedCall, PreparationSession
from b12x.preparation.types import MemoryRequirements, Plan
from b12x.testing.reference.helpers import require_b12x


def _make_fake_tensors(
    *,
    ratio: int,
    max_tokens=4,
    max_requests: int = 2,
    max_states: int = 3,
    device: str = "cuda:0",
    strided_vg: bool = False,
):
    val_dtype = torch.float32 if ratio == 2 else torch.bfloat16
    if strided_vg and ratio == 2:
        fused = torch.empty((max_tokens, 1024), dtype=torch.float32, device=device)
        values = fused[:, :512]
        gates = fused[:, 512:]
    elif strided_vg:
        backing = torch.empty((max_tokens, 640), dtype=val_dtype, device=device)
        values = backing[:, :512]
        gates = None
    else:
        values = torch.empty((max_tokens, 512), dtype=val_dtype, device=device)
        gates = (
            torch.empty((max_tokens, 512), dtype=torch.float32, device=device)
            if ratio == 2
            else None
        )
    common = dict(
        values=values,
        weight=torch.empty((512,), dtype=torch.float32, device=device),
        query_start_loc=torch.empty(
            (max_requests + 1,), dtype=torch.int32, device=device
        ),
        positions=torch.empty((max_requests,), dtype=torch.int64, device=device),
        state_ids=torch.empty((max_requests,), dtype=torch.int64, device=device),
        destination_slots=torch.empty((max_tokens,), dtype=torch.int64, device=device),
        live_counts=torch.empty((2,), dtype=torch.int32, device=device),
        out=torch.empty((max_tokens, 512), dtype=torch.bfloat16, device=device),
        emitted=torch.empty((max_tokens,), dtype=torch.bool, device=device),
        emitted_slots=torch.empty((max_tokens,), dtype=torch.int64, device=device),
    )
    if ratio == 2:
        common.update(
            gates=gates,
            pending_values=torch.empty(
                (max_states, 512), dtype=torch.float32, device=device
            ),
            pending_gates=torch.empty(
                (max_states, 512), dtype=torch.float32, device=device
            ),
            pending_position=torch.empty(
                (max_states,), dtype=torch.int64, device=device
            ),
        )
    return common


def test_is_supported_respects_device_and_caps_validates_types():
    assert op.is_supported("cpu") is False
    assert op.is_supported(torch.device("cpu")) is False

    with pytest.raises(ValueError, match="requires CUDA"):
        op.Caps(device="cpu", max_tokens=4, max_requests=2, max_states=2, ratio=1)

    with pytest.raises(TypeError, match="must be an int"):
        op.Caps(device="cuda:0", max_tokens=True, max_requests=2, max_states=2, ratio=1)

    with pytest.raises(TypeError, match="mla_compress.Caps"):
        op.plan(SimpleNamespace())


def test_materialize_scopes_cuda_device_and_rejects_bad_ordinals(monkeypatch):
    target_device = torch.device("cuda", 2)
    active_devices: list[torch.device] = []
    events: list[tuple[str, torch.device | None, object]] = []

    @contextmanager
    def _fake_cuda_device(dev):
        active_devices.append(torch.device(dev))
        try:
            yield
        finally:
            active_devices.pop()

    def _current():
        return active_devices[-1] if active_devices else None

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(
        _preparation,
        "compile_mla_compress",
        lambda payload, ordinal: (
            events.append(("compile", _current(), ordinal)) or "fake-program"
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "load_programs",
        lambda prog: events.append(("load", _current(), prog)) or prog,
    )

    plan = op.plan(
        op.Caps(
            device=target_device,
            max_tokens=4,
            max_requests=2,
            max_states=3,
            ratio=2,
        )
    )

    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        plan._materialize(SimpleNamespace(), SimpleNamespace(ordinal=None))
    for bad_ordinal in (-1, 0, 2.0, 256):
        with pytest.raises(ValueError, match="CUDA ordinal"):
            plan._materialize(SimpleNamespace(), SimpleNamespace(ordinal=bad_ordinal))

    plan_cuda1 = op.plan(
        op.Caps(
            device=torch.device("cuda", 1),
            max_tokens=4,
            max_requests=2,
            max_states=3,
            ratio=2,
        )
    )
    with pytest.raises(ValueError, match="CUDA ordinal"):
        plan_cuda1._materialize(SimpleNamespace(), SimpleNamespace(ordinal=True))
    assert events == []

    state = plan._materialize(SimpleNamespace(), SimpleNamespace(ordinal=2))
    assert state.caps.device == target_device
    assert events == [
        ("compile", target_device, 2),
        ("load", target_device, "fake-program"),
    ]


def test_mla_compress_fake_ops_validate_plan_meta_cuda_and_symint():
    # Importing b12x.attention.mla_compress registers all three custom ops.
    import b12x.attention.mla_compress as mla_op

    plan_r1 = mla_op.plan(
        mla_op.Caps(
            device="cuda:0", max_tokens=4, max_requests=2, max_states=3, ratio=1
        )
    )
    plan_r2 = mla_op.plan(
        mla_op.Caps(
            device="cuda:0", max_tokens=4, max_requests=2, max_states=3, ratio=2
        )
    )

    # 1. All-Meta dispatch succeeds on real unprepared plans without lazy preparation.
    r1_meta = _make_fake_tensors(ratio=1, device="meta", strided_vg=True)
    assert (
        torch.ops.b12x.mla_compress_ratio1(
            plan_r1.handle,
            r1_meta["values"],
            r1_meta["weight"],
            r1_meta["query_start_loc"],
            r1_meta["positions"],
            r1_meta["state_ids"],
            r1_meta["destination_slots"],
            r1_meta["live_counts"],
            r1_meta["out"],
            r1_meta["emitted"],
            r1_meta["emitted_slots"],
        )
        is None
    )
    assert plan_r1._prepared is None

    r2_meta = _make_fake_tensors(ratio=2, device="meta", strided_vg=True)
    for fn in (
        torch.ops.b12x.mla_compress_ratio2,
        torch.ops.b12x.mla_compress_ratio2_no_commit,
    ):
        assert (
            fn(
                plan_r2.handle,
                r2_meta["values"],
                r2_meta["gates"],
                r2_meta["weight"],
                r2_meta["query_start_loc"],
                r2_meta["positions"],
                r2_meta["state_ids"],
                r2_meta["destination_slots"],
                r2_meta["live_counts"],
                r2_meta["pending_values"],
                r2_meta["pending_gates"],
                r2_meta["pending_position"],
                r2_meta["out"],
                r2_meta["emitted"],
                r2_meta["emitted_slots"],
            )
            is None
        )
    assert plan_r2._prepared is None

    # b12x::mla_compress_ratio2 is commit-only and rejects skip_commit=True.
    with pytest.raises(ValueError, match="mutates pending state"):
        torch.ops.b12x.mla_compress_ratio2(
            plan_r2.handle,
            r2_meta["values"],
            r2_meta["gates"],
            r2_meta["weight"],
            r2_meta["query_start_loc"],
            r2_meta["positions"],
            r2_meta["state_ids"],
            r2_meta["destination_slots"],
            r2_meta["live_counts"],
            r2_meta["pending_values"],
            r2_meta["pending_gates"],
            r2_meta["pending_position"],
            r2_meta["out"],
            r2_meta["emitted"],
            r2_meta["emitted_slots"],
            skip_commit=True,
        )

    # 2. Unknown handle, foreign plan, closed plan, ratio mismatch, and CPU plan fail closed.
    with pytest.raises(RuntimeError, match="does not name a live plan"):
        torch.ops.b12x.mla_compress_ratio1(
            0,
            r1_meta["values"],
            r1_meta["weight"],
            r1_meta["query_start_loc"],
            r1_meta["positions"],
            r1_meta["state_ids"],
            r1_meta["destination_slots"],
            r1_meta["live_counts"],
            r1_meta["out"],
            r1_meta["emitted"],
            r1_meta["emitted_slots"],
        )

    foreign_plan = Plan(
        contract=SimpleNamespace(component_id="attention.foreign_dummy"),
        query={},
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: None,
    )
    with pytest.raises(ValueError, match="attention.mla_compress Plan"):
        torch.ops.b12x.mla_compress_ratio1(
            foreign_plan.handle,
            r1_meta["values"],
            r1_meta["weight"],
            r1_meta["query_start_loc"],
            r1_meta["positions"],
            r1_meta["state_ids"],
            r1_meta["destination_slots"],
            r1_meta["live_counts"],
            r1_meta["out"],
            r1_meta["emitted"],
            r1_meta["emitted_slots"],
        )

    closed_plan = mla_op.plan(
        mla_op.Caps(
            device="cuda:0", max_tokens=4, max_requests=2, max_states=3, ratio=1
        )
    )
    object.__setattr__(closed_plan, "_prepared", SimpleNamespace(closed=True))
    with pytest.raises(RuntimeError, match="plan has been closed"):
        torch.ops.b12x.mla_compress_ratio1(
            closed_plan.handle,
            r1_meta["values"],
            r1_meta["weight"],
            r1_meta["query_start_loc"],
            r1_meta["positions"],
            r1_meta["state_ids"],
            r1_meta["destination_slots"],
            r1_meta["live_counts"],
            r1_meta["out"],
            r1_meta["emitted"],
            r1_meta["emitted_slots"],
        )

    with pytest.raises(ValueError, match="plan ratio"):
        torch.ops.b12x.mla_compress_ratio2_no_commit(
            plan_r1.handle,
            r2_meta["values"],
            r2_meta["gates"],
            r2_meta["weight"],
            r2_meta["query_start_loc"],
            r2_meta["positions"],
            r2_meta["state_ids"],
            r2_meta["destination_slots"],
            r2_meta["live_counts"],
            r2_meta["pending_values"],
            r2_meta["pending_gates"],
            r2_meta["pending_position"],
            r2_meta["out"],
            r2_meta["emitted"],
            r2_meta["emitted_slots"],
        )

    cpu_plan = Plan(
        contract=SimpleNamespace(component_id="attention.mla_compress"),
        query=plan_r1.query,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: None,
        _device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="requires CUDA"):
        torch.ops.b12x.mla_compress_ratio1(
            cpu_plan.handle,
            r1_meta["values"],
            r1_meta["weight"],
            r1_meta["query_start_loc"],
            r1_meta["positions"],
            r1_meta["state_ids"],
            r1_meta["destination_slots"],
            r1_meta["live_counts"],
            r1_meta["out"],
            r1_meta["emitted"],
            r1_meta["emitted_slots"],
        )

    # 3. Operand contract defects (width 511, wrong dtype, wrong live_counts, wrong device,
    #    non-unit inner stride, overlapping row stride) all fail during fake dispatch.
    bad_width = {
        **r1_meta,
        "values": torch.empty((4, 511), dtype=torch.bfloat16, device="meta"),
    }
    with pytest.raises(ValueError, match="invalid values"):
        torch.ops.b12x.mla_compress_ratio1(
            plan_r1.handle,
            bad_width["values"],
            bad_width["weight"],
            bad_width["query_start_loc"],
            bad_width["positions"],
            bad_width["state_ids"],
            bad_width["destination_slots"],
            bad_width["live_counts"],
            bad_width["out"],
            bad_width["emitted"],
            bad_width["emitted_slots"],
        )

    bad_dtype = {
        **r1_meta,
        "values": torch.empty((4, 512), dtype=torch.float32, device="meta"),
    }
    with pytest.raises(ValueError, match="invalid values"):
        torch.ops.b12x.mla_compress_ratio1(
            plan_r1.handle,
            bad_dtype["values"],
            bad_dtype["weight"],
            bad_dtype["query_start_loc"],
            bad_dtype["positions"],
            bad_dtype["state_ids"],
            bad_dtype["destination_slots"],
            bad_dtype["live_counts"],
            bad_dtype["out"],
            bad_dtype["emitted"],
            bad_dtype["emitted_slots"],
        )

    bad_counts = {
        **r1_meta,
        "live_counts": torch.empty((3,), dtype=torch.int32, device="meta"),
    }
    with pytest.raises(ValueError, match="invalid live_counts"):
        torch.ops.b12x.mla_compress_ratio1(
            plan_r1.handle,
            bad_counts["values"],
            bad_counts["weight"],
            bad_counts["query_start_loc"],
            bad_counts["positions"],
            bad_counts["state_ids"],
            bad_counts["destination_slots"],
            bad_counts["live_counts"],
            bad_counts["out"],
            bad_counts["emitted"],
            bad_counts["emitted_slots"],
        )

    with FakeTensorMode():
        r2_cuda = _make_fake_tensors(ratio=2, device="cuda:0", strided_vg=True)
        pv_before = r2_cuda["pending_values"]._version
        pg_before = r2_cuda["pending_gates"]._version
        pp_before = r2_cuda["pending_position"]._version
        assert (
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan_r2.handle,
                r2_cuda["values"],
                r2_cuda["gates"],
                r2_cuda["weight"],
                r2_cuda["query_start_loc"],
                r2_cuda["positions"],
                r2_cuda["state_ids"],
                r2_cuda["destination_slots"],
                r2_cuda["live_counts"],
                r2_cuda["pending_values"],
                r2_cuda["pending_gates"],
                r2_cuda["pending_position"],
                r2_cuda["out"],
                r2_cuda["emitted"],
                r2_cuda["emitted_slots"],
            )
            is None
        )
        assert r2_cuda["pending_values"]._version == pv_before
        assert r2_cuda["pending_gates"]._version == pg_before
        assert r2_cuda["pending_position"]._version == pp_before

        # Wrong CUDA device vs plan fails.
        r1_cuda1 = _make_fake_tensors(ratio=1, device="cuda:1")
        with pytest.raises(ValueError, match="must be on"):
            torch.ops.b12x.mla_compress_ratio1(
                plan_r1.handle,
                r1_cuda1["values"],
                r1_cuda1["weight"],
                r1_cuda1["query_start_loc"],
                r1_cuda1["positions"],
                r1_cuda1["state_ids"],
                r1_cuda1["destination_slots"],
                r1_cuda1["live_counts"],
                r1_cuda1["out"],
                r1_cuda1["emitted"],
                r1_cuda1["emitted_slots"],
            )

        # Overlapping row stride fails.
        overlap_val = torch.as_strided(
            torch.empty((4, 1024), dtype=torch.float32, device="cuda:0"),
            (4, 512),
            (256, 1),
        )
        with pytest.raises(ValueError, match="invalid values"):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan_r2.handle,
                overlap_val,
                r2_cuda["gates"],
                r2_cuda["weight"],
                r2_cuda["query_start_loc"],
                r2_cuda["positions"],
                r2_cuda["state_ids"],
                r2_cuda["destination_slots"],
                r2_cuda["live_counts"],
                r2_cuda["pending_values"],
                r2_cuda["pending_gates"],
                r2_cuda["pending_position"],
                r2_cuda["out"],
                r2_cuda["emitted"],
                r2_cuda["emitted_slots"],
            )

        # Non-unit inner stride fails.
        nonunit_val = torch.as_strided(
            torch.empty((4, 1024), dtype=torch.float32, device="cuda:0"),
            (4, 512),
            (1024, 2),
        )
        with pytest.raises(ValueError, match="invalid values"):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan_r2.handle,
                nonunit_val,
                r2_cuda["gates"],
                r2_cuda["weight"],
                r2_cuda["query_start_loc"],
                r2_cuda["positions"],
                r2_cuda["state_ids"],
                r2_cuda["destination_slots"],
                r2_cuda["live_counts"],
                r2_cuda["pending_values"],
                r2_cuda["pending_gates"],
                r2_cuda["pending_position"],
                r2_cuda["out"],
                r2_cuda["emitted"],
                r2_cuda["emitted_slots"],
            )

        # Commit-only op rejects skip_commit=True under FakeTensor CUDA dispatch too.
        with pytest.raises(ValueError, match="mutates pending state"):
            torch.ops.b12x.mla_compress_ratio2(
                plan_r2.handle,
                r2_cuda["values"],
                r2_cuda["gates"],
                r2_cuda["weight"],
                r2_cuda["query_start_loc"],
                r2_cuda["positions"],
                r2_cuda["state_ids"],
                r2_cuda["destination_slots"],
                r2_cuda["live_counts"],
                r2_cuda["pending_values"],
                r2_cuda["pending_gates"],
                r2_cuda["pending_position"],
                r2_cuda["out"],
                r2_cuda["emitted"],
                r2_cuda["emitted_slots"],
                skip_commit=True,
            )

    # 4. Symbolic token dimension and symbolic plan handle trace cleanly while
    #    still enforcing fixed capacities, cross-operand shapes, and contiguity.
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_t = shape_env.create_symintnode(
            shape_env.create_symbol(4, source=ConstantSource("mc_t")), hint=4
        )
        assert isinstance(sym_t, torch.SymInt)
        sym_ops = _make_fake_tensors(ratio=2, max_tokens=sym_t, device="cuda:0")
        assert (
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan_r2.handle,
                sym_ops["values"],
                sym_ops["gates"],
                sym_ops["weight"],
                sym_ops["query_start_loc"],
                sym_ops["positions"],
                sym_ops["state_ids"],
                sym_ops["destination_slots"],
                sym_ops["live_counts"],
                sym_ops["pending_values"],
                sym_ops["pending_gates"],
                sym_ops["pending_position"],
                sym_ops["out"],
                sym_ops["emitted"],
                sym_ops["emitted_slots"],
            )
            is None
        )
        assert plan_r2._prepared is None

        # Statically non-contiguous symbolic output stride (640, 1) must be rejected.
        bad_sym_out = torch.as_strided(
            torch.empty((sym_t, 640), dtype=torch.bfloat16, device="cuda:0"),
            (sym_t, 512),
            (640, 1),
        )
        with pytest.raises(ValueError, match="invalid out"):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan_r2.handle,
                sym_ops["values"],
                sym_ops["gates"],
                sym_ops["weight"],
                sym_ops["query_start_loc"],
                sym_ops["positions"],
                sym_ops["state_ids"],
                sym_ops["destination_slots"],
                sym_ops["live_counts"],
                sym_ops["pending_values"],
                sym_ops["pending_gates"],
                sym_ops["pending_position"],
                bad_sym_out,
                sym_ops["emitted"],
                sym_ops["emitted_slots"],
            )

        # Symbolic token count conflicting with fixed plan capacity must be rejected.
        sym_bad = shape_env.create_symintnode(
            shape_env.create_symbol(6, source=ConstantSource("mc_bad_t")), hint=6
        )
        sym_bad_ops = _make_fake_tensors(ratio=2, max_tokens=sym_bad, device="cuda:0")
        with pytest.raises((ValueError, RuntimeError)):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan_r2.handle,
                sym_bad_ops["values"],
                sym_bad_ops["gates"],
                sym_bad_ops["weight"],
                sym_bad_ops["query_start_loc"],
                sym_bad_ops["positions"],
                sym_bad_ops["state_ids"],
                sym_bad_ops["destination_slots"],
                sym_bad_ops["live_counts"],
                sym_bad_ops["pending_values"],
                sym_bad_ops["pending_gates"],
                sym_bad_ops["pending_position"],
                sym_bad_ops["out"],
                sym_bad_ops["emitted"],
                sym_bad_ops["emitted_slots"],
            )

        # Symbolic plan_handle (as produced by Dynamo across compiled calls) traces
        # cleanly while still enforcing operand contracts and cross-operand shapes.
        sym_handle = shape_env.create_symintnode(
            shape_env.create_symbol(plan_r2.handle, source=ConstantSource("mc_handle")),
            hint=plan_r2.handle,
        )
        assert isinstance(sym_handle, torch.SymInt)
        assert (
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                sym_handle,
                sym_ops["values"],
                sym_ops["gates"],
                sym_ops["weight"],
                sym_ops["query_start_loc"],
                sym_ops["positions"],
                sym_ops["state_ids"],
                sym_ops["destination_slots"],
                sym_ops["live_counts"],
                sym_ops["pending_values"],
                sym_ops["pending_gates"],
                sym_ops["pending_position"],
                sym_ops["out"],
                sym_ops["emitted"],
                sym_ops["emitted_slots"],
            )
            is None
        )

        # Cross-operand row mismatch fails even when plan_handle is symbolic.
        mismatched_out = torch.empty((3, 512), dtype=torch.bfloat16, device="cuda:0")
        with pytest.raises((ValueError, RuntimeError)):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                sym_handle,
                sym_ops["values"],
                sym_ops["gates"],
                sym_ops["weight"],
                sym_ops["query_start_loc"],
                sym_ops["positions"],
                sym_ops["state_ids"],
                sym_ops["destination_slots"],
                sym_ops["live_counts"],
                sym_ops["pending_values"],
                sym_ops["pending_gates"],
                sym_ops["pending_position"],
                mismatched_out,
                sym_ops["emitted"],
                sym_ops["emitted_slots"],
            )

    # 5. Fresh ShapeEnv: symbolic plan_handle + symbolic leading dim + symbolic invalid
    #    outer strides must all be rejected (no prior fixed-capacity specialization).
    fresh_env = ShapeEnv()
    with FakeTensorMode(shape_env=fresh_env):
        sym_t2 = fresh_env.create_symintnode(
            fresh_env.create_symbol(4, source=ConstantSource("mc_fresh_t")), hint=4
        )
        sym_h2 = fresh_env.create_symintnode(
            fresh_env.create_symbol(
                plan_r2.handle, source=ConstantSource("mc_fresh_h")
            ),
            hint=plan_r2.handle,
        )
        fresh_ops = _make_fake_tensors(ratio=2, max_tokens=sym_t2, device="cuda:0")
        assert (
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                sym_h2,
                fresh_ops["values"],
                fresh_ops["gates"],
                fresh_ops["weight"],
                fresh_ops["query_start_loc"],
                fresh_ops["positions"],
                fresh_ops["state_ids"],
                fresh_ops["destination_slots"],
                fresh_ops["live_counts"],
                fresh_ops["pending_values"],
                fresh_ops["pending_gates"],
                fresh_ops["pending_position"],
                fresh_ops["out"],
                fresh_ops["emitted"],
                fresh_ops["emitted_slots"],
            )
            is None
        )

        # Overlapping symbolic row stride on values: (t, 512) with stride (t, 1).
        bad_sym_vals = torch.as_strided(
            torch.empty((sym_t2, 512), dtype=torch.float32, device="cuda:0"),
            (sym_t2, 512),
            (sym_t2, 1),
        )
        with pytest.raises((ValueError, RuntimeError)):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                sym_h2,
                bad_sym_vals,
                fresh_ops["gates"],
                fresh_ops["weight"],
                fresh_ops["query_start_loc"],
                fresh_ops["positions"],
                fresh_ops["state_ids"],
                fresh_ops["destination_slots"],
                fresh_ops["live_counts"],
                fresh_ops["pending_values"],
                fresh_ops["pending_gates"],
                fresh_ops["pending_position"],
                fresh_ops["out"],
                fresh_ops["emitted"],
                fresh_ops["emitted_slots"],
            )

        # Non-contiguous symbolic outer stride on out: (t, 512) with stride (512 + t, 1).
        bad_sym_out2 = torch.as_strided(
            torch.empty((sym_t2, 512 + sym_t2), dtype=torch.bfloat16, device="cuda:0"),
            (sym_t2, 512),
            (512 + sym_t2, 1),
        )
        with pytest.raises((ValueError, RuntimeError)):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                sym_h2,
                fresh_ops["values"],
                fresh_ops["gates"],
                fresh_ops["weight"],
                fresh_ops["query_start_loc"],
                fresh_ops["positions"],
                fresh_ops["state_ids"],
                fresh_ops["destination_slots"],
                fresh_ops["live_counts"],
                fresh_ops["pending_values"],
                fresh_ops["pending_gates"],
                fresh_ops["pending_position"],
                bad_sym_out2,
                fresh_ops["emitted"],
                fresh_ops["emitted_slots"],
            )

        # Non-contiguous symbolic stride on 1D emitted: (t,) with stride (t,).
        bad_sym_emitted = torch.as_strided(
            torch.empty((sym_t2 * sym_t2,), dtype=torch.bool, device="cuda:0"),
            (sym_t2,),
            (sym_t2,),
        )
        with pytest.raises((ValueError, RuntimeError)):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                sym_h2,
                fresh_ops["values"],
                fresh_ops["gates"],
                fresh_ops["weight"],
                fresh_ops["query_start_loc"],
                fresh_ops["positions"],
                fresh_ops["state_ids"],
                fresh_ops["destination_slots"],
                fresh_ops["live_counts"],
                fresh_ops["pending_values"],
                fresh_ops["pending_gates"],
                fresh_ops["pending_position"],
                fresh_ops["out"],
                bad_sym_emitted,
                fresh_ops["emitted_slots"],
            )

    # 6. Fake-dispatch enforces the mode-specific mutation alias contract across Meta
    #    and CUDA FakeTensors (ratio 1, ratio 2 commit, and ratio 2 no-commit).
    r1_alias_meta = _make_fake_tensors(ratio=1, device="meta")
    with pytest.raises(ValueError, match="must not overlap"):
        torch.ops.b12x.mla_compress_ratio1(
            plan_r1.handle,
            r1_alias_meta["values"],
            r1_alias_meta["weight"],
            r1_alias_meta["query_start_loc"],
            r1_alias_meta["positions"],
            r1_alias_meta["state_ids"],
            r1_alias_meta["destination_slots"],
            r1_alias_meta["live_counts"],
            r1_alias_meta["values"],
            r1_alias_meta["emitted"],
            r1_alias_meta["emitted_slots"],
        )

    for use_fake_cuda in (False, True):
        ctx = FakeTensorMode() if use_fake_cuda else None
        dev = "cuda:0" if use_fake_cuda else "meta"

        def _check_r2_fake_aliasing(device_str: str) -> None:
            ops_r2 = _make_fake_tensors(ratio=2, device=device_str)
            shared = torch.empty((4, 512), dtype=torch.float32, device=device_str)
            # pending_values aliasing read-only values: rejected in commit, allowed in no_commit.
            with pytest.raises(ValueError, match="must not overlap"):
                torch.ops.b12x.mla_compress_ratio2(
                    plan_r2.handle,
                    shared,
                    ops_r2["gates"],
                    ops_r2["weight"],
                    ops_r2["query_start_loc"],
                    ops_r2["positions"],
                    ops_r2["state_ids"],
                    ops_r2["destination_slots"],
                    ops_r2["live_counts"],
                    shared[:3],
                    ops_r2["pending_gates"],
                    ops_r2["pending_position"],
                    ops_r2["out"],
                    ops_r2["emitted"],
                    ops_r2["emitted_slots"],
                )
            assert (
                torch.ops.b12x.mla_compress_ratio2_no_commit(
                    plan_r2.handle,
                    shared,
                    ops_r2["gates"],
                    ops_r2["weight"],
                    ops_r2["query_start_loc"],
                    ops_r2["positions"],
                    ops_r2["state_ids"],
                    ops_r2["destination_slots"],
                    ops_r2["live_counts"],
                    shared[:3],
                    ops_r2["pending_gates"],
                    ops_r2["pending_position"],
                    ops_r2["out"],
                    ops_r2["emitted"],
                    ops_r2["emitted_slots"],
                )
                is None
            )
            # out overlapping pending_values through a dtype view: rejected in no_commit too.
            out_view = shared.view(torch.bfloat16).reshape(-1)[: 4 * 512].view(4, 512)
            with pytest.raises(ValueError, match="must not overlap"):
                torch.ops.b12x.mla_compress_ratio2_no_commit(
                    plan_r2.handle,
                    ops_r2["values"],
                    ops_r2["gates"],
                    ops_r2["weight"],
                    ops_r2["query_start_loc"],
                    ops_r2["positions"],
                    ops_r2["state_ids"],
                    ops_r2["destination_slots"],
                    ops_r2["live_counts"],
                    shared[:3],
                    ops_r2["pending_gates"],
                    ops_r2["pending_position"],
                    out_view,
                    ops_r2["emitted"],
                    ops_r2["emitted_slots"],
                )

            # Disjoint sibling views sharing storage with a mutable output would share
            # a PyTorch autograd version counter and must be rejected in no_commit too.
            sibling_i64 = torch.empty((7,), dtype=torch.int64, device=device_str)
            with pytest.raises(ValueError, match="must not share storage"):
                torch.ops.b12x.mla_compress_ratio2_no_commit(
                    plan_r2.handle,
                    ops_r2["values"],
                    ops_r2["gates"],
                    ops_r2["weight"],
                    ops_r2["query_start_loc"],
                    ops_r2["positions"],
                    ops_r2["state_ids"],
                    ops_r2["destination_slots"],
                    ops_r2["live_counts"],
                    ops_r2["pending_values"],
                    ops_r2["pending_gates"],
                    sibling_i64[:3],
                    ops_r2["out"],
                    ops_r2["emitted"],
                    sibling_i64[3:],
                )

        if ctx is not None:
            with ctx:
                _check_r2_fake_aliasing(dev)
        else:
            _check_r2_fake_aliasing(dev)


def test_cute_kernel_uses_overflow_safe_midpoint_and_int64_pos_guard():
    import inspect

    kernel_src = inspect.getsource(_cute._Compress.kernel)
    commit_src = inspect.getsource(_cute._Compress.commit)
    assert "mid = low + (high - low) // 2" in kernel_src
    assert "(low + high) // 2" not in kernel_src
    assert "9223372036854775807" in kernel_src
    assert "9223372036854775807" in commit_src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_int64_position_overflow_and_skip_commit_version_on_cuda():
    device = require_b12x()
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    assert op.is_supported(device) is True

    caps = op.Caps(device=device, max_tokens=4, max_requests=2, max_states=2, ratio=2)
    owned = dict(
        values=torch.randn((4, 512), dtype=torch.float32, device=device),
        gates=torch.randn((4, 512), dtype=torch.float32, device=device),
        weight=torch.ones((512,), dtype=torch.float32, device=device),
        query_start_loc=torch.tensor([0, 2, 2], dtype=torch.int32, device=device),
        positions=torch.tensor([0, -1], dtype=torch.int64, device=device),
        state_ids=torch.tensor([0, -1], dtype=torch.int64, device=device),
        destination_slots=torch.arange(4, dtype=torch.int64, device=device),
        live_counts=torch.tensor([2, 1], dtype=torch.int32, device=device),
        pending_values=torch.zeros((2, 512), dtype=torch.float32, device=device),
        pending_gates=torch.zeros((2, 512), dtype=torch.float32, device=device),
        pending_position=torch.full((2,), -1, dtype=torch.int64, device=device),
        out=torch.empty((4, 512), dtype=torch.bfloat16, device=device),
        emitted=torch.empty((4,), dtype=torch.bool, device=device),
        emitted_slots=torch.empty((4,), dtype=torch.int64, device=device),
    )

    declaration = op.plan(caps)
    session = PreparationSession(device=device, autotune=False, compile_workers=1)
    result = session.prepare(
        (
            declaration.request(
                name="mla-compress-contracts",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(st.bind(**owned))
                ),
            ),
        )
    )
    try:
        plan = result.plans["mla-compress-contracts"]
        binding = op.bind(plan, **owned)
        int64_max = (1 << 63) - 1

        # 1. Int64 position wraparound: 3 tokens starting at INT64_MAX - 1 (span=2).
        #    Tokens 0 and 1 would otherwise form a valid emitting pair (INT64_MAX - 1,
        #    INT64_MAX) and token 2 would wrap to INT64_MIN (even) and corrupt
        #    pending_position[0]. Both the compression and commit guards must suppress
        #    the overflowing request and leave pending state intact.
        binding.pending_values.fill_(7.0)
        binding.pending_gates.fill_(3.0)
        binding.pending_position.fill_(-1)
        binding.query_start_loc.copy_(
            torch.tensor([0, 3, 3], dtype=torch.int32, device=device)
        )
        binding.positions.copy_(
            torch.tensor([int64_max - 1, -1], dtype=torch.int64, device=device)
        )
        binding.state_ids.copy_(torch.tensor([0, -1], dtype=torch.int64, device=device))
        binding.live_counts.copy_(
            torch.tensor([3, 1], dtype=torch.int32, device=device)
        )
        binding.out.fill_(float("nan"))
        binding.emitted.fill_(True)
        binding.emitted_slots.fill_(99)

        op.run(binding)
        torch.cuda.synchronize(device)

        assert not binding.emitted.any()
        assert torch.equal(
            binding.emitted_slots,
            torch.full((4,), -1, dtype=torch.int64, device=device),
        )
        assert torch.equal(
            binding.out, torch.zeros((4, 512), dtype=torch.bfloat16, device=device)
        )
        assert binding.pending_position[0].item() == -1
        assert torch.all(binding.pending_values[0] == 7.0)
        assert torch.all(binding.pending_gates[0] == 3.0)

        # 2. Exact representable boundary: start_position = INT64_MAX - 1 with 2 tokens
        #    emits token 1 at INT64_MAX and must actively clear a nonnegative pending
        #    position sentinel (4 -> -1) in the commit kernel.
        binding.pending_position.copy_(
            torch.tensor([4, -1], dtype=torch.int64, device=device)
        )
        binding.query_start_loc.copy_(
            torch.tensor([0, 2, 2], dtype=torch.int32, device=device)
        )
        binding.positions.copy_(
            torch.tensor([int64_max - 1, -1], dtype=torch.int64, device=device)
        )
        binding.live_counts.copy_(
            torch.tensor([2, 1], dtype=torch.int32, device=device)
        )
        op.run(binding)
        torch.cuda.synchronize(device)
        assert binding.emitted[:2].tolist() == [False, True]
        assert binding.emitted_slots[1].item() == 1
        assert binding.pending_position[0].item() == -1

        # 3. skip_commit=True must NOT bump autograd version counters or mutate
        #    pending_* tensor contents (both eager and torch.compile(fullgraph=True)),
        #    and compiled execution must write fresh outputs matching eager execution.
        binding.pending_values.fill_(1.5)
        binding.pending_gates.fill_(0.25)
        binding.pending_position.copy_(
            torch.tensor([0, -1], dtype=torch.int64, device=device)
        )
        binding.query_start_loc.copy_(
            torch.tensor([0, 1, 1], dtype=torch.int32, device=device)
        )
        binding.positions.copy_(torch.tensor([1, -1], dtype=torch.int64, device=device))
        binding.live_counts.copy_(
            torch.tensor([1, 1], dtype=torch.int32, device=device)
        )

        x = torch.ones_like(binding.pending_values, requires_grad=True)
        loss = (x * binding.pending_values).sum()
        pv_ver = binding.pending_values._version
        pg_ver = binding.pending_gates._version
        pp_ver = binding.pending_position._version
        pv_snap = binding.pending_values.clone()
        pg_snap = binding.pending_gates.clone()
        pp_snap = binding.pending_position.clone()

        with torch.no_grad():
            op.run(binding, skip_commit=True)
        torch.cuda.synchronize(device)
        assert binding.emitted[0].item() is True
        assert binding.pending_values._version == pv_ver
        assert binding.pending_gates._version == pg_ver
        assert binding.pending_position._version == pp_ver
        assert torch.equal(binding.pending_values, pv_snap)
        assert torch.equal(binding.pending_gates, pg_snap)
        assert torch.equal(binding.pending_position, pp_snap)

        eager_out = binding.out.clone()
        eager_emitted = binding.emitted.clone()
        eager_slots = binding.emitted_slots.clone()

        # Poison outputs before compiled execution to verify fresh writes.
        binding.out.fill_(float("nan"))
        binding.emitted.fill_(False)
        binding.emitted_slots.fill_(-99)

        compiled_nc = torch.compile(
            lambda: op.run(binding, skip_commit=True), fullgraph=True
        )
        with torch.no_grad():
            compiled_nc()
        torch.cuda.synchronize(device)
        assert torch.equal(binding.out, eager_out)
        assert torch.equal(binding.emitted, eager_emitted)
        assert torch.equal(binding.emitted_slots, eager_slots)
        assert binding.pending_values._version == pv_ver
        assert binding.pending_gates._version == pg_ver
        assert binding.pending_position._version == pp_ver
        assert torch.equal(binding.pending_values, pv_snap)
        assert torch.equal(binding.pending_gates, pg_snap)
        assert torch.equal(binding.pending_position, pp_snap)

        # Backward through the earlier consumer succeeds because pending_values._version never bumped.
        loss.backward()
        assert x.grad is not None and torch.all(x.grad == 1.5)

        # 4. Commit-only custom op rejects skip_commit=True eagerly on CUDA.
        with pytest.raises(ValueError, match="mutates pending state"):
            torch.ops.b12x.mla_compress_ratio2(
                plan.handle,
                binding.values,
                binding.gates,
                binding.weight,
                binding.query_start_loc,
                binding.positions,
                binding.state_ids,
                binding.destination_slots,
                binding.live_counts,
                binding.pending_values,
                binding.pending_gates,
                binding.pending_position,
                binding.out,
                binding.emitted,
                binding.emitted_slots,
                skip_commit=True,
            )

        # 5. Alias contract: pending_values aliasing read-only values is allowed only under
        #    skip_commit=True, while out aliasing pending_values is rejected in both modes.
        shared_fp32 = torch.randn((4, 512), dtype=torch.float32, device=device)
        ro_alias_owned = {
            **owned,
            "values": shared_fp32,
            "pending_values": shared_fp32[:2],
        }
        with pytest.raises(ValueError, match="must not overlap"):
            op.bind(plan, **ro_alias_owned, skip_commit=False)
        ro_alias_binding = op.bind(plan, **ro_alias_owned, skip_commit=True)
        with torch.no_grad():
            op.run(ro_alias_binding, skip_commit=True)
        torch.cuda.synchronize(device)
        with pytest.raises(ValueError, match="must not overlap"):
            op.run(ro_alias_binding, skip_commit=False)

        out_alias_owned = {
            **owned,
            "pending_values": shared_fp32[:2],
            "out": shared_fp32.view(torch.bfloat16).reshape(-1)[: 4 * 512].view(4, 512),
        }
        with pytest.raises(ValueError, match="must not overlap"):
            op.bind(plan, **out_alias_owned, skip_commit=False)
        with pytest.raises(ValueError, match="must not overlap"):
            op.bind(plan, **out_alias_owned, skip_commit=True)

        # Disjoint sibling views sharing storage between pending_position and mutable
        # emitted_slots would share a PyTorch autograd version counter, so no-commit
        # rejects them consistently across eager bind and custom-op dispatch.
        sibling_backing = torch.empty((6,), dtype=torch.int64, device=device)
        sibling_owned = {
            **owned,
            "pending_position": sibling_backing[:2],
            "emitted_slots": sibling_backing[2:],
        }
        with pytest.raises(ValueError, match="must not share storage"):
            op.bind(plan, **sibling_owned, skip_commit=True)
        with pytest.raises(ValueError, match="must not share storage"):
            torch.ops.b12x.mla_compress_ratio2_no_commit(
                plan.handle,
                sibling_owned["values"],
                sibling_owned["gates"],
                sibling_owned["weight"],
                sibling_owned["query_start_loc"],
                sibling_owned["positions"],
                sibling_owned["state_ids"],
                sibling_owned["destination_slots"],
                sibling_owned["live_counts"],
                sibling_owned["pending_values"],
                sibling_owned["pending_gates"],
                sibling_owned["pending_position"],
                sibling_owned["out"],
                sibling_owned["emitted"],
                sibling_owned["emitted_slots"],
            )
    finally:
        result.close()
        session.close()
