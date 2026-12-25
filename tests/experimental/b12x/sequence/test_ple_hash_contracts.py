"""Contract, bounds, checkpoint validation, and FakeTensor regressions for b12x PLE hash."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import ple_hash
from b12x.sequence.ple_hash import _contracts as contracts
from b12x.sequence.ple_hash import _kernels as kernels
from b12x.sequence.ple_hash import _preparation as prep
from b12x.sequence.ple_hash._tuning import OPERANDS, PleHashConfig, PleHashQuery, TUNING
from b12x.sequence.ple_hash.geometry import _GeometryInputs, compute_geometry
from b12x.sequence.ple_hash.reference import (
    ple_hash_packed_reference,
    ple_multipliers,
    ple_table_geometry,
)

from ..conftest import require_b12x


def _cpu_caps(**overrides) -> ple_hash.Caps:
    params = dict(
        device="cpu",
        max_tokens=4,
        max_seqs=2,
        vocab_size=256,
        eos_token_id=0,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=101,
    )
    params.update(overrides)
    return ple_hash.Caps(**params)


def _cpu_operand_map(
    caps: ple_hash.Caps, geometry: ple_hash.Geometry
) -> dict[str, torch.Tensor]:
    return {
        "token_ids": torch.arange(caps.max_tokens, dtype=torch.int64),
        "query_start_loc": torch.tensor([0, 2, caps.max_tokens], dtype=torch.int32),
        "committed_history": torch.zeros(
            (caps.max_seqs, caps.max_order - 1), dtype=torch.int64
        ),
        "num_seqs": torch.tensor([caps.max_seqs], dtype=torch.int32),
        "num_tokens": torch.tensor([caps.max_tokens], dtype=torch.int32),
        "multipliers": torch.tensor(geometry.multipliers, dtype=torch.int64),
        "prime_sizes": torch.tensor(geometry.prime_sizes, dtype=torch.int64),
        "table_offsets": torch.tensor(geometry.table_offsets, dtype=torch.int64),
        "out": torch.full((caps.max_tokens, caps.head_count), -1, dtype=torch.int64),
        "request_ids": torch.full((caps.max_tokens,), -1, dtype=torch.int32),
    }


def _cpu_state(caps: ple_hash.Caps, alignments: tuple[int, ...] | None = None):
    geometry = compute_geometry(caps)
    query = PleHashQuery(
        max_tokens=caps.max_tokens,
        max_seqs=caps.max_seqs,
        vocab_size=caps.vocab_size,
        eos_token_id=caps.eos_token_id,
        max_order=caps.max_order,
        heads_per_order=caps.heads_per_order,
        base_table_size=caps.base_table_size,
        dense_layer_ordinal=caps.dense_layer_ordinal,
        table_alignment=caps.table_alignment,
        geometry=geometry.key(),
        input_alignments=(
            (16, 16, 16, 4, 4, 16, 16, 16, 16, 16) if alignments is None else alignments
        ),
    )
    layout = contracts._materialize_layout(
        caps, geometry, PleHashConfig(backend="triton")
    )
    geom_tensors = ple_hash.allocate_geometry(geometry, device=torch.device("cpu"))
    launched = []

    class _FakeKernel:
        def __init__(self, label):
            self.label = label

        def __getitem__(self, grid):
            def _launch(*args):
                launched.append((self.label, grid, args))

            return _launch

    state = prep._HashState(
        query=query,
        layout=layout,
        geometry=geom_tensors,
        programs=(_FakeKernel("req"), _FakeKernel("hash")),
    )
    return state, geometry, launched


def test_caps_and_query_reject_unlaunchable_grid_and_bool_dimensions():
    with pytest.raises(ValueError, match="grid.y"):
        _cpu_caps(max_order=2, heads_per_order=65_536)

    with pytest.raises(ValueError, match="int32"):
        _cpu_caps(max_tokens=2**31)

    with pytest.raises(ValueError, match="int32"):
        _cpu_caps(max_seqs=2**31)

    with pytest.raises(TypeError, match="bool"):
        _cpu_caps(max_tokens=True)

    with pytest.raises(TypeError, match="bool"):
        _cpu_caps(eos_token_id=False)

    caps = _cpu_caps()
    geom = compute_geometry(caps)
    base_q = PleHashQuery(
        max_tokens=caps.max_tokens,
        max_seqs=caps.max_seqs,
        vocab_size=caps.vocab_size,
        eos_token_id=caps.eos_token_id,
        max_order=caps.max_order,
        heads_per_order=caps.heads_per_order,
        base_table_size=caps.base_table_size,
        dense_layer_ordinal=caps.dense_layer_ordinal,
        table_alignment=caps.table_alignment,
        geometry=geom.key(),
    )
    TUNING.validate_query(base_q, None)

    for bad_q in (
        PleHashQuery(**{**base_q.__dict__, "max_tokens": 2**31}),
        PleHashQuery(**{**base_q.__dict__, "max_seqs": 2**31}),
        PleHashQuery(**{**base_q.__dict__, "max_order": 2, "heads_per_order": 65_536}),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_query(bad_q, None)


def test_host_geometry_constructors_stay_on_cpu_under_meta_and_fake_mode():
    caps = _cpu_caps()
    expected = compute_geometry(caps)

    with torch.device("meta"):
        assert compute_geometry(caps) == expected
        mults = ple_multipliers(
            vocab_size=caps.vocab_size,
            max_order=caps.max_order,
            dense_layer_ordinal=caps.dense_layer_ordinal,
        )
        sizes, offsets = ple_table_geometry(
            base_size=caps.base_table_size,
            dense_layer_ordinal=caps.dense_layer_ordinal,
            total_heads=caps.head_count,
        )
        assert mults.device.type == "cpu"
        assert sizes.device.type == "cpu"
        assert offsets.device.type == "cpu"

    with FakeTensorMode():
        assert compute_geometry(caps) == expected


def test_geometry_inputs_revalidate_mutated_sources_and_reject_non_cpu_copy_bypass():
    caps = _cpu_caps()
    geometry = compute_geometry(caps)
    prime_sizes = torch.tensor(geometry.prime_sizes, dtype=torch.int64)
    table_offsets = torch.tensor(geometry.table_offsets, dtype=torch.int64)
    multipliers = torch.tensor(geometry.multipliers, dtype=torch.int64)

    inputs = _GeometryInputs(
        caps,
        geometry=geometry,
        prime_sizes=prime_sizes,
        table_offsets=table_offsets,
        multipliers=multipliers,
    )
    first = inputs.materialize(torch.device("cpu"))
    assert first.geometry == geometry

    # Mutating a supplied checkpoint tensor in place must fail re-materialization
    # (both when values remain locally valid and when extents become invalid).
    multipliers[0] += 2
    with pytest.raises(ValueError, match="disagree"):
        inputs.materialize(torch.device("cpu"))
    multipliers[0] -= 2
    table_offsets[1] += 1
    with pytest.raises(ValueError, match="table_offsets"):
        inputs.materialize(torch.device("cpu"))

    # Non-CPU checkpoint sources must be contiguous on caps.device (no silent copy).
    meta_sizes = torch.empty((caps.head_count,), dtype=torch.int64, device="meta")
    meta_offsets = torch.empty((caps.head_count,), dtype=torch.int64, device="meta")
    with pytest.raises(ValueError, match="non-CPU"):
        _GeometryInputs(
            caps,
            geometry=geometry,
            prime_sizes=meta_sizes,
            table_offsets=meta_offsets,
        )


def test_plan_materialize_scopes_cuda_device_and_rejects_missing_ordinal(monkeypatch):
    caps = _cpu_caps(device="cuda:3")
    plan = ple_hash.plan(caps)
    cfg = PleHashConfig(backend="triton")

    with pytest.raises(ValueError, match="CUDA device"):
        plan._materialize(SimpleNamespace(config=cfg), SimpleNamespace(ordinal=None))

    with pytest.raises(ValueError, match="prepared for cuda:3"):
        plan._materialize(SimpleNamespace(config=cfg), SimpleNamespace(ordinal=0))

    events = []

    @contextmanager
    def _spy_device(dev):
        events.append(("enter", torch.device(dev)))
        try:
            yield
        finally:
            events.append(("exit", torch.device(dev)))

    monkeypatch.setattr(torch.cuda, "device", _spy_device)
    monkeypatch.setattr(
        prep,
        "compile_hash",
        lambda q, c, ordinal: events.append(("compile", ordinal)) or ("p0", "p1"),
    )
    monkeypatch.setattr(
        prep,
        "load_programs",
        lambda progs: events.append(("load", progs)),
    )
    monkeypatch.setattr(
        _GeometryInputs,
        "materialize",
        lambda self, dev: events.append(("geom", dev)) or "geom_tensors",
    )

    state = plan._materialize(SimpleNamespace(config=cfg), SimpleNamespace(ordinal=3))
    assert state.programs == ("p0", "p1")
    assert events[:4] == [
        ("enter", torch.device("cuda:3")),
        ("compile", 3),
        ("load", ("p0", "p1")),
        ("exit", torch.device("cuda:3")),
    ]


def test_hash_state_check_enforces_contracts_and_allows_better_alignment(monkeypatch):
    caps = _cpu_caps()
    # Plan prepared with 8-byte alignment for token_ids; 16-byte aligned runtime must pass.
    aligns = (8, 16, 16, 4, 4, 16, 16, 16, 16, 16)
    state, geometry, launched = _cpu_state(caps, alignments=aligns)
    tensors = _cpu_operand_map(caps, geometry)

    @contextmanager
    def _noop_device(_dev):
        yield

    monkeypatch.setattr(torch.cuda, "device", _noop_device)

    # 16-byte aligned token_ids passes on an 8-byte aligned plan; token_count=0 skips launch.
    state.run_tensors(*(tensors[name] for name in OPERANDS), token_count=0)
    assert launched == []

    # Under-aligned tensor (8-byte when plan requires 16) must raise.
    state16, _, _ = _cpu_state(caps)
    buf = torch.arange(caps.max_tokens + 1, dtype=torch.int64)
    unaligned_toks = buf[1 : 1 + caps.max_tokens]
    assert unaligned_toks.data_ptr() % 16 == 8
    with pytest.raises(ValueError, match="alignment"):
        state16.run_tensors(
            *(
                unaligned_toks if name == "token_ids" else tensors[name]
                for name in OPERANDS
            )
        )

    # Wrong shape, wrong dtype, non-contiguous, non-strided, and aliased out must raise.
    bad_shape = {
        **tensors,
        "out": torch.zeros((caps.max_tokens - 1, caps.head_count), dtype=torch.int64),
    }
    with pytest.raises(ValueError, match="shape"):
        state16.run_tensors(*(bad_shape[name] for name in OPERANDS))

    bad_dtype = {
        **tensors,
        "token_ids": torch.zeros((caps.max_tokens,), dtype=torch.int32),
    }
    with pytest.raises(TypeError, match="dtype"):
        state16.run_tensors(*(bad_dtype[name] for name in OPERANDS))

    non_contig = {**tensors, "out": tensors["out"].t().contiguous().t()}
    with pytest.raises(ValueError, match="contiguous"):
        state16.run_tensors(*(non_contig[name] for name in OPERANDS))

    sparse_tok = torch.zeros((caps.max_tokens,), dtype=torch.int64).to_sparse()
    with pytest.raises(ValueError, match="strided"):
        state16.run_tensors(
            *(sparse_tok if name == "token_ids" else tensors[name] for name in OPERANDS)
        )

    # Aliasing out to retained state.geometry storage must raise even when cloned
    # geometry tensors are passed as the direct operands.
    caps_1x4 = _cpu_caps(max_tokens=1, max_seqs=1, max_order=3, heads_per_order=2)
    state_1x4, geom_1x4, _ = _cpu_state(caps_1x4)
    t_1x4 = _cpu_operand_map(caps_1x4, geom_1x4)
    t_1x4["query_start_loc"] = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="overlap"):
        state_1x4.run_tensors(
            *(
                state_1x4.geometry.prime_sizes.view(1, 4)
                if name == "out"
                else t_1x4[name].clone()
                if name in ("multipliers", "prime_sizes", "table_offsets")
                else t_1x4[name]
                for name in OPERANDS
            )
        )

    # Aliasing out to committed_history (via same-sized reshaped view) must raise.
    shared = torch.zeros((caps.max_tokens * caps.head_count,), dtype=torch.int64)
    aliased_out = shared.view(caps.max_tokens, caps.head_count)
    aliased_hist = shared[: caps.max_seqs * (caps.max_order - 1)].view(
        caps.max_seqs, caps.max_order - 1
    )
    with pytest.raises(ValueError, match="overlap"):
        state16.run_tensors(
            *(
                aliased_out
                if name == "out"
                else aliased_hist
                if name == "committed_history"
                else tensors[name]
                for name in OPERANDS
            )
        )


def test_overlaps_handles_fake_and_meta_tensors_accurately():
    real = torch.zeros(8, dtype=torch.int64)
    assert not contracts._overlaps(real, real[2:2])
    with FakeTensorMode():
        a = torch.zeros(8, dtype=torch.int64)
        b = torch.zeros(8, dtype=torch.int64)
        a_lo = a[:4]
        a_hi = a[4:]
        a_mid = a[2:6]
        assert not contracts._overlaps(a, b)
        assert not contracts._overlaps(a_lo, a_hi)
        assert not contracts._overlaps(a, a[2:2])
        assert contracts._overlaps(a_lo, a_mid)
        assert not contracts._overlaps(a, real)

    m_a = torch.empty(8, dtype=torch.int64, device="meta")
    m_b = torch.empty(8, dtype=torch.int64, device="meta")
    assert not contracts._overlaps(m_a, m_b)
    assert not contracts._overlaps(m_a[:4], m_a[4:])
    assert not contracts._overlaps(m_a, m_a[2:2])
    assert contracts._overlaps(m_a[:4], m_a[2:6])
    assert not contracts._overlaps(m_a, real)


def test_hash_pipeline_fake_validates_static_metadata_under_fake_and_meta_modes(
    monkeypatch,
):
    caps = _cpu_caps()
    state, geometry, _ = _cpu_state(caps)
    fake_plan = SimpleNamespace(
        handle=777,
        component_id="sequence.ple_hash",
        _prepared=SimpleNamespace(state=state),
    )
    unprepared_plan = SimpleNamespace(
        handle=778, component_id="sequence.ple_hash", _prepared=None
    )
    foreign_plan = SimpleNamespace(
        handle=779, component_id="sequence.short_conv", _prepared=None
    )
    seen_devices = []

    def _fake_require(_plan, _cid, dev):
        seen_devices.append(dev)
        return state

    plans_by_handle = {777: fake_plan, 778: unprepared_plan, 779: foreign_plan}
    monkeypatch.setattr(kernels, "plan_from_handle", lambda h: plans_by_handle[h])
    monkeypatch.setattr(kernels, "require_prepared", _fake_require)

    with FakeTensorMode():
        fake_t = _cpu_operand_map(caps, geometry)
        with pytest.raises(ValueError, match="plan belongs to sequence.short_conv"):
            torch.ops.b12x.ple_hash_pipeline(
                *(fake_t[name] for name in OPERANDS), foreign_plan.handle
            )
        with pytest.raises(RuntimeError, match="not prepared"):
            torch.ops.b12x.ple_hash_pipeline(
                *(fake_t[name] for name in OPERANDS), unprepared_plan.handle
            )
        assert seen_devices == []
        torch.ops.b12x.ple_hash_pipeline(
            *(fake_t[name] for name in OPERANDS), fake_plan.handle
        )
        short_out = {
            **fake_t,
            "out": torch.zeros(
                (caps.max_tokens - 1, caps.head_count), dtype=torch.int64
            ),
        }
        with pytest.raises(ValueError, match="shape"):
            torch.ops.b12x.ple_hash_pipeline(
                *(short_out[name] for name in OPERANDS), fake_plan.handle
            )

    meta_t = {
        name: t.to("meta") for name, t in _cpu_operand_map(caps, geometry).items()
    }
    torch.ops.b12x.ple_hash_pipeline(
        *(meta_t[name] for name in OPERANDS), fake_plan.handle
    )
    assert seen_devices[-1] is None

    mixed_meta = {
        **meta_t,
        "out": torch.zeros((caps.max_tokens, caps.head_count), dtype=torch.int64),
    }
    with pytest.raises(ValueError, match="meta"):
        torch.ops.b12x.ple_hash_pipeline(
            *(mixed_meta[name] for name in OPERANDS), fake_plan.handle
        )


@contextmanager
def _prepare_cuda_case(
    *,
    max_tokens: int = 6,
    max_seqs: int = 2,
    max_order: int = 3,
    heads_per_order: int = 2,
    vocab_size: int = 256,
    eos_token_id: int = 0,
    base_table_size: int = 101,
    token_ids: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    prime_sizes: torch.Tensor | None = None,
    table_offsets: torch.Tensor | None = None,
    multipliers: torch.Tensor | None = None,
    geometry: ple_hash.Geometry | None = None,
):
    device = require_b12x()
    caps = ple_hash.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        max_order=max_order,
        heads_per_order=heads_per_order,
        dense_layer_ordinal=0,
        base_table_size=base_table_size,
    )
    token_ids = (
        torch.zeros((max_tokens,), dtype=torch.int64, device=device)
        if token_ids is None
        else token_ids
    )
    query_start_loc = (
        torch.zeros((max_seqs + 1,), dtype=torch.int32, device=device)
        if query_start_loc is None
        else query_start_loc
    )
    committed_history = torch.full(
        (max_seqs, max_order - 1), eos_token_id, dtype=torch.int64, device=device
    )
    num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([1], dtype=torch.int32, device=device)
    out = (
        torch.full((max_tokens, caps.head_count), -1, dtype=torch.int64, device=device)
        if out is None
        else out
    )
    args = dict(
        token_ids=token_ids,
        query_start_loc=query_start_loc,
        committed_history=committed_history,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        out=out,
    )
    inv = ple_hash.invocation_from_tensors(**args)
    plan = ple_hash.plan(
        caps,
        geometry=geometry,
        prime_sizes=prime_sizes,
        table_offsets=table_offsets,
        multipliers=multipliers,
        invocation=inv,
    )
    box = []

    def prepare_call(state):
        scratch = {
            s.name: torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in plan.scratch_specs()
        }
        binding = state.bind(_plan=plan, scratch=scratch, **args)
        box.append(binding)
        return PreparedCall(run=lambda: state.run(binding), output=binding.out)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare((plan.request(name="ple_hash", prepare_call=prepare_call),))
        session.freeze()
        yield box[0]


def test_overflow_num_seqs_clamped_safely_with_poisoned_qsl_on_cuda():
    device = require_b12x()
    # Trailing zeros in backing storage attract an unclamped binary search past max_seqs.
    qsl_backing = torch.tensor([0, 2, 4] + [0] * 8, dtype=torch.int32, device=device)
    with _prepare_cuda_case(
        max_tokens=4, max_seqs=2, query_start_loc=qsl_backing[:3]
    ) as b_ovf:
        b_ovf.token_ids.copy_(torch.tensor([11, 13, 17, 19], dtype=torch.int64))
        b_ovf.committed_history.copy_(torch.tensor([[3, 5], [7, 9]], dtype=torch.int64))
        b_ovf.num_seqs.fill_(10)
        b_ovf.num_tokens.fill_(4)
        out_ovf = ple_hash.run(b_ovf).clone()

    with _prepare_cuda_case(max_tokens=4, max_seqs=2) as b_ref:
        b_ref.token_ids.copy_(torch.tensor([11, 13, 17, 19], dtype=torch.int64))
        b_ref.query_start_loc.copy_(torch.tensor([0, 2, 4], dtype=torch.int32))
        b_ref.committed_history.copy_(torch.tensor([[3, 5], [7, 9]], dtype=torch.int64))
        b_ref.num_seqs.fill_(2)
        b_ref.num_tokens.fill_(4)
        out_ref = ple_hash.run(b_ref).clone()

    torch.cuda.synchronize()
    assert torch.equal(out_ovf, out_ref)


def test_malformed_query_start_loc_and_zero_prime_stay_memory_safe_on_cuda():
    device = require_b12x()
    tok_arena = torch.full((8,), 42, dtype=torch.int64, device=device)
    tok_view = tok_arena[2:6]
    out_arena = torch.full((8, 4), 77, dtype=torch.int64, device=device)
    out_view = out_arena[2:6]

    with _prepare_cuda_case(
        max_tokens=4, max_seqs=1, token_ids=tok_view, out=out_view
    ) as b:
        b.num_seqs.fill_(1)
        b.num_tokens.fill_(4)
        for bad_qsl in ([-2, 2], [5, 6], [3, 1]):
            b.out.fill_(99)
            b.query_start_loc.copy_(torch.tensor(bad_qsl, dtype=torch.int32))
            ple_hash.run(b)
            torch.cuda.synchronize()
            assert torch.equal(out_arena[:2], torch.full_like(out_arena[:2], 77))
            assert torch.equal(out_arena[6:], torch.full_like(out_arena[6:], 77))
            if bad_qsl[0] < 0 or bad_qsl[0] >= 4:
                assert torch.equal(out_view, torch.full_like(out_view, -1))
            else:
                assert (out_view[:3] == -1).all() and (out_view[3] >= 0).all()

        # Direct op call with zeroed prime_sizes must write -1 without trapping.
        b.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32))
        zero_primes = torch.zeros_like(b.geometry.prime_sizes)
        torch.ops.b12x.ple_hash_pipeline(
            b.token_ids,
            b.query_start_loc,
            b.committed_history,
            b.num_seqs,
            b.num_tokens,
            b.geometry.multipliers,
            zero_primes,
            b.geometry.table_offsets,
            b.out,
            b.request_ids,
            b.plan.handle,
        )
        torch.cuda.synchronize()
        assert torch.equal(b.out, torch.full_like(b.out, -1))


def test_run_rejects_out_aliased_to_committed_history_and_short_out_before_mutation_on_cuda():
    with _prepare_cuda_case(
        max_tokens=2, max_seqs=2, max_order=3, heads_per_order=1
    ) as b:
        # max_tokens * head_count == 2 * 2 == 4 == max_seqs * (max_order - 1)
        b.committed_history.fill_(123)
        b.request_ids.fill_(55)
        b.query_start_loc.copy_(torch.tensor([0, 1, 2], dtype=torch.int32))
        b.num_seqs.fill_(2)
        b.num_tokens.fill_(2)

        aliased_out = b.committed_history.view(2, 2)
        with pytest.raises(ValueError, match="overlap"):
            torch.ops.b12x.ple_hash_pipeline(
                b.token_ids,
                b.query_start_loc,
                b.committed_history,
                b.num_seqs,
                b.num_tokens,
                b.geometry.multipliers,
                b.geometry.prime_sizes,
                b.geometry.table_offsets,
                aliased_out,
                b.request_ids,
                b.plan.handle,
            )
        assert torch.equal(
            b.committed_history, torch.full_like(b.committed_history, 123)
        )
        assert torch.equal(b.request_ids, torch.full_like(b.request_ids, 55))

        short_out = torch.zeros((1, 2), dtype=torch.int64, device=b.out.device)
        with pytest.raises(ValueError, match="shape"):
            torch.ops.b12x.ple_hash_pipeline(
                b.token_ids,
                b.query_start_loc,
                b.committed_history,
                b.num_seqs,
                b.num_tokens,
                b.geometry.multipliers,
                b.geometry.prime_sizes,
                b.geometry.table_offsets,
                short_out,
                b.request_ids,
                b.plan.handle,
            )
        assert torch.equal(b.request_ids, torch.full_like(b.request_ids, 55))

    # Aliasing out to retained geometry storage must raise even when cloned
    # geometry tensors are supplied as the direct operands.
    with _prepare_cuda_case(
        max_tokens=1, max_seqs=1, max_order=3, heads_per_order=2
    ) as b_ret:
        b_ret.request_ids.fill_(55)
        b_ret.query_start_loc.copy_(torch.tensor([0, 1], dtype=torch.int32))
        b_ret.num_seqs.fill_(1)
        b_ret.num_tokens.fill_(1)
        saved_primes = b_ret.geometry.prime_sizes.clone()
        with pytest.raises(ValueError, match="overlap"):
            torch.ops.b12x.ple_hash_pipeline(
                b_ret.token_ids,
                b_ret.query_start_loc,
                b_ret.committed_history,
                b_ret.num_seqs,
                b_ret.num_tokens,
                b_ret.geometry.multipliers.clone(),
                b_ret.geometry.prime_sizes.clone(),
                b_ret.geometry.table_offsets.clone(),
                b_ret.geometry.prime_sizes.view(1, 4),
                b_ret.request_ids,
                b_ret.plan.handle,
            )
        assert torch.equal(b_ret.geometry.prime_sizes, saved_primes)
        assert torch.equal(b_ret.request_ids, torch.full_like(b_ret.request_ids, 55))


def test_better_aligned_binding_and_zero_token_count_on_cuda():
    device = require_b12x()
    tok_buf = torch.tensor([99, 5, 7, 11, 13], dtype=torch.int64, device=device)
    tok_8 = tok_buf[1:5]
    assert tok_8.data_ptr() % 16 == 8
    tok_16 = tok_8.clone()
    assert tok_16.data_ptr() % 16 == 0

    with _prepare_cuda_case(max_tokens=4, max_seqs=1, token_ids=tok_8) as b:
        b.query_start_loc.copy_(torch.tensor([0, 4], dtype=torch.int32))
        b.num_seqs.fill_(1)
        b.num_tokens.fill_(4)

        b_better = ple_hash.bind(
            b.plan,
            scratch=b.scratch,
            token_ids=tok_16,
            query_start_loc=b.query_start_loc,
            committed_history=b.committed_history,
            num_seqs=b.num_seqs,
            num_tokens=b.num_tokens,
            out=b.out,
        )
        ple_hash.run(b_better)
        expected = ple_hash_packed_reference(
            tok_16,
            b.query_start_loc,
            b.committed_history,
            eos_token_id=0,
            multipliers=b.geometry.multipliers,
            prime_sizes=b.geometry.prime_sizes,
            table_offsets=b.geometry.table_offsets,
            heads_per_order=2,
        )
        assert torch.equal(b_better.out, expected)

        # Zero token_count skips launches and preserves out.
        b_better.out.fill_(17)
        b.plan._prepared.state.run(b_better, token_count=0)
        assert torch.equal(b_better.out, torch.full_like(b_better.out, 17))


def test_geometry_rematerialization_rejects_in_place_cuda_mutation_on_cuda():
    device = require_b12x()
    caps = ple_hash.Caps(
        device=device,
        max_tokens=4,
        max_seqs=1,
        vocab_size=256,
        eos_token_id=0,
        max_order=3,
        heads_per_order=2,
        dense_layer_ordinal=0,
        base_table_size=101,
    )
    geometry = compute_geometry(caps)
    cuda_geom = ple_hash.allocate_geometry(geometry, device=device)
    inputs = _GeometryInputs(
        caps,
        geometry=geometry,
        prime_sizes=cuda_geom.prime_sizes,
        table_offsets=cuda_geom.table_offsets,
        multipliers=cuda_geom.multipliers,
    )
    mem = inputs.memory(torch.device("cuda"))
    assert mem.resident_nbytes == geometry.nbytes
    mat1 = inputs.materialize(torch.device("cuda"))
    assert mat1.prime_sizes.data_ptr() == cuda_geom.prime_sizes.data_ptr()

    cuda_geom.multipliers[0] += 2
    with pytest.raises(ValueError, match="disagree"):
        inputs.materialize(device)


def test_torch_compile_fullgraph_and_cudagraph_replay_on_cuda():
    with _prepare_cuda_case(max_tokens=4, max_seqs=2) as b:
        b.token_ids.copy_(torch.tensor([5, 7, 11, 13], dtype=torch.int64))
        b.query_start_loc.copy_(torch.tensor([0, 2, 4], dtype=torch.int32))
        b.committed_history.copy_(torch.tensor([[1, 2], [3, 4]], dtype=torch.int64))
        b.num_seqs.fill_(2)
        b.num_tokens.fill_(4)

        eager_out = ple_hash.run(b).clone()

        @torch.compile(fullgraph=True)
        def _compiled_step(
            token_ids,
            query_start_loc,
            committed_history,
            num_seqs,
            num_tokens,
            multipliers,
            prime_sizes,
            table_offsets,
            out,
            request_ids,
        ):
            torch.ops.b12x.ple_hash_pipeline(
                token_ids,
                query_start_loc,
                committed_history,
                num_seqs,
                num_tokens,
                multipliers,
                prime_sizes,
                table_offsets,
                out,
                request_ids,
                b.plan.handle,
            )
            return out

        b.out.fill_(-1)
        compiled_out = _compiled_step(
            b.token_ids,
            b.query_start_loc,
            b.committed_history,
            b.num_seqs,
            b.num_tokens,
            b.geometry.multipliers,
            b.geometry.prime_sizes,
            b.geometry.table_offsets,
            b.out,
            b.request_ids,
        ).clone()
        assert torch.equal(compiled_out, eager_out)

        # CUDAGraph capture at num_tokens=4, then replay at num_tokens=2 with new tokens.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ple_hash.run(b)

        b.token_ids.copy_(torch.tensor([21, 23, 29, 31], dtype=torch.int64))
        b.num_tokens.fill_(2)
        b.out.fill_(99)
        graph.replay()
        torch.cuda.synchronize()
        replay_out = b.out.clone()

        b.out.fill_(99)
        ref_out = ple_hash.run(b).clone()
        assert torch.equal(replay_out, ref_out)
        assert torch.equal(replay_out[2:], torch.full_like(replay_out[2:], -1))

        # Direct all-Meta call against the real CUDA-prepared plan exercises unmocked
        # require_prepared(..., None) + validate_static_tensors(..., allow_meta=True).
        meta_args = tuple(t.to("meta") for t in prep._binding_tensors(b))
        torch.ops.b12x.ple_hash_pipeline(*meta_args, b.plan.handle)
        with pytest.raises(ValueError, match="shape"):
            torch.ops.b12x.ple_hash_pipeline(
                *meta_args[:-2],
                torch.empty((2, 4), dtype=torch.int64, device="meta"),
                meta_args[-1],
                b.plan.handle,
            )
