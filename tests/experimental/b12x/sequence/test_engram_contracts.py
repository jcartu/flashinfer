"""Contract, bounds, disk-transaction, and device-scoping tests for sequence.engram."""

from __future__ import annotations

from contextlib import contextmanager
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import engram
from b12x.sequence._shared import disk_table
from b12x.sequence.engram import _disk, _impl, _preparation
from b12x.sequence.engram.reference import hash_reference

from ..conftest import require_b12x


def _make_mock_disk_table(monkeypatch, *, lock_order_log=None, barrier=None, label="A"):
    class _Cache:
        def __init__(self, **kwargs):
            self.weight = torch.zeros((72, 256), dtype=torch.uint8)
            self.scale = torch.zeros((72, 8), dtype=torch.uint8)
            self.active = False
            self.staged = None
            self.rows = None
            self.closed = False
            self._lock = threading.RLock()
            self.shard_start = kwargs["shard_start"]
            self.shard_end = kwargs["shard_end"]
            self.shard_rows = kwargs["shard_rows"]

        @contextmanager
        def transaction(self):
            with self._lock:
                if lock_order_log is not None:
                    lock_order_log.append(label)
                if barrier is not None:
                    barrier.wait(timeout=5.0)
                if self.active:
                    raise RuntimeError("disk row transactions cannot be nested")
                self.active = True
                try:
                    yield self
                finally:
                    self.active = False

        def _stage_ids(self, ids, count):
            assert self.active
            self.staged = ids.view(-1)[:count].clone()

        def _read_staged(self, count):
            assert self.active
            self.rows = self.staged[:count].clone()

        def read_rows(self, ids, count):
            self._stage_ids(ids, count)
            self._read_staged(count)

        def require_complete(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(disk_table, "DiskRowCache", _Cache)
    monkeypatch.setattr(_disk, "_require_disk_eager", lambda _: None)
    state = object.__new__(_impl._State)
    for name, value in dict(
        caps=SimpleNamespace(device=torch.device("cuda:0"), max_tokens=3),
        table_rows=6,
        shard_start=0,
        shard_end=6,
        shard_rows=6,
        compact_rows=True,
        resident_scales=False,
    ).items():
        object.__setattr__(state, name, value)
    return state, engram.DiskTable(state, resident_scales=False)


def test_run_lookups_shared_disk_table_falls_back_sequentially(monkeypatch):
    state, table = _make_mock_disk_table(monkeypatch, label="shared")

    ids_a = torch.arange(0, 72, dtype=torch.int64).reshape(3, 24)
    ids_b = torch.arange(100, 172, dtype=torch.int64).reshape(3, 24)
    out_a = torch.full((3,), -1, dtype=torch.int64)
    out_b = torch.full((3,), -1, dtype=torch.int64)
    binding_a = engram.LookupBinding(
        plan=SimpleNamespace(handle=1),
        _state=state,
        disk_table=table,
        weight=table.weight,
        scale_bytes=table.scale_bytes,
        hash_ids=ids_a,
        num_tokens=torch.tensor([2], dtype=torch.int32),
        out=out_a,
    )
    binding_b = engram.LookupBinding(
        plan=SimpleNamespace(handle=1),
        _state=state,
        disk_table=table,
        weight=table.weight,
        scale_bytes=table.scale_bytes,
        hash_ids=ids_b,
        num_tokens=torch.tensor([2], dtype=torch.int32),
        out=out_b,
    )

    def _fake_lookup(
        handle, weight, scales, hash_ids, num_tokens, result, count, clear_tail
    ):
        del handle, weight, scales, hash_ids, num_tokens, clear_tail
        assert table._cache.active
        result[:count].copy_(table._cache.rows.view(count, 24)[:, 0])

    monkeypatch.setitem(
        sys.modules,
        "b12x.sequence.engram._kernels",
        SimpleNamespace(lookup_op=_fake_lookup),
    )
    try:
        outs = engram.run_lookups([binding_a, binding_b], [2, 2], clear_tail=False)
        assert outs == (out_a, out_b)
        torch.testing.assert_close(out_a, torch.tensor([0, 24, -1]))
        torch.testing.assert_close(out_b, torch.tensor([100, 124, -1]))
    finally:
        table.close()


def test_run_lookups_acquires_transactions_in_canonical_lock_order(monkeypatch):
    order_log: list[str] = []
    state_a, table_a = _make_mock_disk_table(
        monkeypatch, lock_order_log=order_log, label="A"
    )
    state_b, table_b = _make_mock_disk_table(
        monkeypatch, lock_order_log=order_log, label="B"
    )

    def _make_binding(st, tbl, base):
        return engram.LookupBinding(
            plan=SimpleNamespace(handle=1),
            _state=st,
            disk_table=tbl,
            weight=tbl.weight,
            scale_bytes=tbl.scale_bytes,
            hash_ids=torch.arange(base, base + 72, dtype=torch.int64).reshape(3, 24),
            num_tokens=torch.tensor([2], dtype=torch.int32),
            out=torch.full((3,), -1, dtype=torch.int64),
        )

    b_a = _make_binding(state_a, table_a, 0)
    b_b = _make_binding(state_b, table_b, 200)
    table_by_weight = {
        id(table_a.weight): table_a,
        id(table_b.weight): table_b,
    }

    def _fake_lookup(
        handle, weight, scales, hash_ids, num_tokens, result, count, clear_tail
    ):
        del handle, scales, hash_ids, num_tokens, clear_tail
        tbl = table_by_weight[id(weight)]
        assert tbl._cache.active
        result[:count].copy_(tbl._cache.rows.view(count, 24)[:, 0])

    monkeypatch.setitem(
        sys.modules,
        "b12x.sequence.engram._kernels",
        SimpleNamespace(lookup_op=_fake_lookup),
    )
    expected_pair = ["A", "B"] if id(table_a) < id(table_b) else ["B", "A"]
    try:
        order_log.clear()
        engram.run_lookups([b_a, b_b], [2, 2], clear_tail=False)
        assert order_log == expected_pair

        order_log.clear()
        engram.run_lookups([b_b, b_a], [2, 2], clear_tail=False)
        assert order_log == expected_pair

        # Concurrent opposite-order calls must complete cleanly without ABBA deadlock.
        start_barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def _worker(pair):
            try:
                start_barrier.wait(timeout=5.0)
                for _ in range(10):
                    engram.run_lookups(pair, [2, 2], clear_tail=False)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker, args=([b_a, b_b],), daemon=True)
        t2 = threading.Thread(target=_worker, args=([b_b, b_a],), daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert not errors
    finally:
        table_a.close()
        table_b.close()


def test_materialize_and_state_run_scope_cuda_device_and_bound_prepared(monkeypatch):
    target_device = torch.device("cuda", 2)
    active_devices: list[torch.device] = []
    events: list[tuple[str, torch.device | None, tuple]] = []

    @contextmanager
    def _fake_cuda_device(dev):
        active_devices.append(torch.device(dev))
        try:
            yield
        finally:
            active_devices.pop()

    def _current():
        return active_devices[-1] if active_devices else None

    class _FakeKernel:
        def __init__(self, name: str):
            self.name = name

        def __getitem__(self, grid):
            def _launch(*args):
                events.append((self.name, _current(), (grid, *args)))

            return _launch

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setattr(
        _preparation,
        "copy_to_device_constant",
        lambda tensor, dev: (
            events.append(("copy_const", _current(), (dev,))) or tensor
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "compile_engram",
        lambda q, cfg, ordinal: (
            events.append(("compile", _current(), (ordinal,)))
            or (_FakeKernel("compress"), _FakeKernel("requests"), _FakeKernel("hashes"))
        ),
    )
    monkeypatch.setattr(
        _preparation,
        "load_programs",
        lambda progs: events.append(("load_programs", _current(), ())) or progs,
    )

    geometry = engram.build_geometry(base_table_size=101, compressed_vocab_size=32)
    caps = engram.Caps(
        device=target_device,
        max_tokens=8,
        max_seqs=3,
        max_requests=5,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    plan = engram.plan(caps, token_map=list(range(32)), geometry=geometry)
    from b12x.preparation.types import _plan_scope

    selection = SimpleNamespace(
        config=_preparation.TUNING.default_config(plan.query, None)
    )
    with _plan_scope(plan):
        state = plan._materialize(selection, None)

    assert [name for name, _, _ in events] == [
        "copy_const",
        "copy_const",
        "copy_const",
        "copy_const",
        "compile",
        "load_programs",
    ]
    assert all(dev == target_device for _, dev, _ in events)

    # Verify _State.run bounds prepared_tokens, scopes device, and forwards max_seqs/max_requests.
    events.clear()
    dummy_binding = SimpleNamespace(
        token_ids="ids",
        token_mask="mask",
        query_start_loc="starts",
        request_slots="slots",
        committed_history="history",
        num_seqs="ns",
        num_tokens="nt",
        hash_ids="hashes",
        compressed="comp",
        request_ids="rids",
    )
    with pytest.raises(ValueError, match="token count exceeds capacity"):
        state.run(dummy_binding, -1)
    with pytest.raises(ValueError, match="token count exceeds capacity"):
        state.run(dummy_binding, 9)

    assert state.run(dummy_binding, 4) == "hashes"
    assert [name for name, _, _ in events] == ["compress", "requests", "hashes"]
    assert all(dev == target_device for _, dev, _ in events)
    # requests receives (starts, ns, nt, rids, max_tokens=8, max_seqs=3).
    assert events[1][2][-2:] == (8, 3)
    # hashes receives (..., prepared=4, max_requests=5).
    assert events[2][2][-2:] == (4, 5)

    # Verify _State.run_lookup bounds prepared_tokens and scopes device.
    events.clear()
    lookup_state = _impl._State(
        caps=caps,
        geometry=None,
        token_map=None,
        multipliers=None,
        primes=None,
        offsets=None,
        pad_id=2,
        table_rows=101,
        shard_start=0,
        shard_end=101,
        shard_rows=101,
        operation="lookup",
        compact_rows=False,
        _scratch_specs=(),
        programs=(_FakeKernel("lookup"),),
    )
    out_buf = torch.ones((8, 6144), dtype=torch.bfloat16)
    lookup_binding = SimpleNamespace(
        weight="w",
        scale_bytes="s",
        hash_ids="h",
        num_tokens="nt",
        out=out_buf,
    )
    with pytest.raises(ValueError, match="token count exceeds capacity"):
        lookup_state.run_lookup(lookup_binding, 9, clear_tail=True)
    lookup_state.run_lookup(lookup_binding, 3, clear_tail=True)
    assert len(events) == 1
    assert events[0][0] == "lookup"
    assert events[0][1] == target_device
    assert torch.all(out_buf[3:] == 0)
    assert torch.all(out_buf[:3] == 1)


def test_engram_fake_ops_validate_cuda_meta_and_symint():
    # Explicitly import op registration so this test runs standalone in a fresh process.
    import b12x.sequence.engram._kernels as _engram_kernels

    del _engram_kernels

    def _hash_tensors(tokens, *, seqs=2, reqs=3, device="cuda:0"):
        return (
            torch.empty((tokens,), dtype=torch.int64, device=device),
            torch.empty((tokens,), dtype=torch.bool, device=device),
            torch.empty((seqs + 1,), dtype=torch.int32, device=device),
            torch.empty((seqs,), dtype=torch.int32, device=device),
            torch.empty((reqs, 3), dtype=torch.int64, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((tokens, 24), dtype=torch.int64, device=device),
            torch.empty((tokens,), dtype=torch.int64, device=device),
            torch.empty((tokens,), dtype=torch.int32, device=device),
        )

    def _lookup_tensors(tokens, *, rows=16, device="cuda:0"):
        return (
            torch.empty((rows, 256), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, 8), dtype=torch.uint8, device=device),
            torch.empty((tokens, 24), dtype=torch.int64, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((tokens, 6144), dtype=torch.bfloat16, device=device),
        )

    # 1. Direct Meta dispatch.
    meta_hash = _hash_tensors(8, device="meta")
    assert torch.ops.b12x.engram_hash(0, *meta_hash, 8) is None
    with pytest.raises(ValueError, match="token count exceeds capacity"):
        torch.ops.b12x.engram_hash(0, *meta_hash, 9)

    meta_lookup = _lookup_tensors(8, device="meta")
    assert torch.ops.b12x.engram_lookup(0, *meta_lookup, 8, True) is None
    meta_lookup_e8m0 = (
        meta_lookup[0],
        torch.empty((16, 8), dtype=torch.float8_e8m0fnu, device="meta"),
        *meta_lookup[2:],
    )
    assert torch.ops.b12x.engram_lookup(0, *meta_lookup_e8m0, 8, True) is None
    with pytest.raises(ValueError, match="token count exceeds capacity"):
        torch.ops.b12x.engram_lookup(0, *meta_lookup, 9, True)

    # 2. Concrete CUDA FakeTensor validation.
    with FakeTensorMode():
        h_ops = _hash_tensors(8, device="cuda:0")
        assert torch.ops.b12x.engram_hash(0, *h_ops, 4) is None
        bad_h = list(h_ops)
        bad_h[-1] = torch.empty((8,), dtype=torch.int64, device="cuda:0")
        with pytest.raises(TypeError, match="request_ids"):
            torch.ops.b12x.engram_hash(0, *bad_h, 4)

        l_ops = _lookup_tensors(8, device="cuda:0")
        assert torch.ops.b12x.engram_lookup(0, *l_ops, 4, False) is None
        mixed_l = list(l_ops)
        mixed_l[-1] = torch.empty((8, 6144), dtype=torch.bfloat16, device="meta")
        with pytest.raises(ValueError, match="must be on"):
            torch.ops.b12x.engram_lookup(0, *mixed_l, 4, False)

    # 3. Symbolic token dimension (torch.SymInt).
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_t = shape_env.create_symintnode(
            shape_env.create_symbol(16, source=ConstantSource("engram_t")),
            hint=16,
        )
        assert isinstance(sym_t, torch.SymInt)
        sym_h = _hash_tensors(sym_t, device="cuda:0")
        assert torch.ops.b12x.engram_hash(0, *sym_h, sym_t) is None
        sym_l = _lookup_tensors(sym_t, device="cuda:0")
        assert torch.ops.b12x.engram_lookup(0, *sym_l, sym_t, True) is None


def test_disk_table_empty_tp_rank_require_complete(monkeypatch):
    class _EmptyRankCache:
        def __init__(self, **kwargs):
            self.weight = torch.zeros((72, 256), dtype=torch.uint8)
            self.scale = None
            self.shard_start = kwargs["shard_start"]
            self.shard_end = kwargs["shard_end"]
            self.shard_rows = kwargs["shard_rows"]
            self.shard_count = (
                kwargs["table_rows"] + self.shard_rows - 1
            ) // self.shard_rows
            self._lock = threading.RLock()
            self._frozen = False

        def require_complete(self):
            pass

        def close(self):
            pass

    def _mapped_scales(shape, dtype, device):
        del device
        host = torch.zeros(shape, dtype=dtype)
        return SimpleNamespace(host_view=host, device_view=host, close=lambda: None)

    monkeypatch.setattr(disk_table, "DiskRowCache", _EmptyRankCache)
    monkeypatch.setattr(disk_table, "MappedHostAllocation", _mapped_scales)
    monkeypatch.setattr(_disk, "_require_disk_eager", lambda _: None)
    state = object.__new__(_impl._State)
    for name, value in dict(
        caps=SimpleNamespace(device=torch.device("cuda:0"), max_tokens=3),
        table_rows=10,
        shard_start=10,
        shard_end=10,
        shard_rows=4,
        compact_rows=True,
        resident_scales=True,
    ).items():
        object.__setattr__(state, name, value)

    table = engram.DiskTable(state, shard_rows=4, resident_scales=True)
    try:
        # Empty TP rank (shard_start == shard_end == 10 with shard_rows == 4) needs no scale shards.
        table.require_complete()
    finally:
        table.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hash_clamps_num_seqs_and_rejects_oob_request_slots_on_cuda():
    device = require_b12x()
    geometry = engram.build_geometry(base_table_size=101, compressed_vocab_size=32)
    token_map = list(range(32))

    # Case 1: OOB and negative request_slots must never read past committed_history[:max_requests].
    caps_slots = engram.Caps(
        device=device,
        max_tokens=6,
        max_seqs=3,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    plan_slots = engram.plan(caps_slots, token_map=token_map, geometry=geometry)
    history_backing = torch.tensor(
        [[3, 4, 5], [6, 7, 8], [11, 12, 13]], dtype=torch.int64, device=device
    )
    token_ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, device=device)
    token_mask = torch.ones((6,), dtype=torch.bool, device=device)
    starts = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device=device)
    slots = torch.tensor([0, 2, -1], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([3], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([6], dtype=torch.int32, device=device)
    hash_ids = torch.full((6, 24), -99, dtype=torch.int64, device=device)
    scratch = torch.empty((4096,), dtype=torch.uint8, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan_slots.request(
                    name="engram-oob-slots",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            _impl._bind_state(
                                st,
                                plan=plan_slots,
                                scratch=scratch,
                                token_ids=token_ids,
                                token_mask=token_mask,
                                query_start_loc=starts,
                                request_slots=slots,
                                committed_history=history_backing[:2],
                                num_seqs=num_seqs,
                                num_tokens=num_tokens,
                                hash_ids=hash_ids,
                            ),
                            6,
                        )
                    ),
                ),
            )
        )
        session.freeze()
        binding_slots = engram.bind(
            plan_slots,
            scratch=scratch,
            token_ids=token_ids,
            token_mask=token_mask,
            query_start_loc=starts,
            request_slots=slots,
            committed_history=history_backing[:2],
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            hash_ids=hash_ids,
        )
        engram.run(binding_slots)
        torch.cuda.synchronize(device)
        first_out = hash_ids.clone()

        # Mutate the out-of-bounds canary row and re-run: bad slots must stay -1.
        history_backing[2].copy_(torch.tensor([19, 23, 29], device=device))
        hash_ids.fill_(-99)
        engram.run(binding_slots)
        torch.cuda.synchronize(device)
        assert torch.equal(hash_ids, first_out)

    ref_seq0 = hash_reference(
        token_ids[:2].tolist(),
        token_mask[:2].tolist(),
        [0, 2],
        [0],
        history_backing[:2].tolist(),
        token_map,
        geometry,
        1,
    )
    torch.testing.assert_close(hash_ids[:2].cpu(), ref_seq0, rtol=0, atol=0)
    assert torch.all(hash_ids[2:] == -1)

    # Case 2: num_seqs > max_seqs must clamp to max_seqs and emit -1 for tokens past starts[max_seqs].
    caps_seqs = engram.Caps(
        device=device,
        max_tokens=4,
        max_seqs=1,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    plan_seqs = engram.plan(caps_seqs, token_map=token_map, geometry=geometry)
    starts_backing = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    slots_backing = torch.tensor([0, 1], dtype=torch.int32, device=device)
    t_ids2 = torch.tensor([5, 6, 7, 8], dtype=torch.int64, device=device)
    t_mask2 = torch.ones((4,), dtype=torch.bool, device=device)
    hist2 = torch.tensor([[3, 4, 5], [9, 10, 11]], dtype=torch.int64, device=device)
    ns2 = torch.tensor([2], dtype=torch.int32, device=device)
    nt2 = torch.tensor([4], dtype=torch.int32, device=device)
    hashes2 = torch.full((4, 24), -99, dtype=torch.int64, device=device)
    scratch2 = torch.empty((4096,), dtype=torch.uint8, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan_seqs.request(
                    name="engram-oob-seqs",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            _impl._bind_state(
                                st,
                                plan=plan_seqs,
                                scratch=scratch2,
                                token_ids=t_ids2,
                                token_mask=t_mask2,
                                query_start_loc=starts_backing[:2],
                                request_slots=slots_backing[:1],
                                committed_history=hist2,
                                num_seqs=ns2,
                                num_tokens=nt2,
                                hash_ids=hashes2,
                            ),
                            4,
                        )
                    ),
                ),
            )
        )
        session.freeze()
        binding_seqs = engram.bind(
            plan_seqs,
            scratch=scratch2,
            token_ids=t_ids2,
            token_mask=t_mask2,
            query_start_loc=starts_backing[:2],
            request_slots=slots_backing[:1],
            committed_history=hist2,
            num_seqs=ns2,
            num_tokens=nt2,
            hash_ids=hashes2,
        )
        engram.run(binding_seqs)
        torch.cuda.synchronize(device)

    ref_clamped = hash_reference(
        t_ids2[:2].tolist(),
        t_mask2[:2].tolist(),
        [0, 2],
        [0],
        hist2.tolist(),
        token_map,
        geometry,
        1,
    )
    torch.testing.assert_close(hashes2[:2].cpu(), ref_clamped, rtol=0, atol=0)
    assert torch.all(hashes2[2:] == -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_raw_hash_and_lookup_ops_validate_operands_and_preserve_canary_on_cuda():
    device = require_b12x()
    geometry = engram.build_geometry(base_table_size=101, compressed_vocab_size=32)
    token_map = list(range(32))
    caps = engram.Caps(
        device=device,
        max_tokens=4,
        max_seqs=2,
        max_requests=2,
        vocab_size=32,
        layer_id=1,
        tp_size=1,
        tp_rank=0,
    )
    hash_plan = engram.plan(caps, token_map=token_map, geometry=geometry)
    lookup_plan = engram.plan(
        caps,
        token_map=token_map,
        geometry=geometry,
        invocation={"operation": "lookup", "compact_rows": False},
    )

    t_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
    t_mask = torch.ones((4,), dtype=torch.bool, device=device)
    starts = torch.tensor([0, 2, 4], dtype=torch.int32, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    history = torch.zeros((2, 3), dtype=torch.int64, device=device)
    ns = torch.tensor([2], dtype=torch.int32, device=device)
    nt = torch.tensor([4], dtype=torch.int32, device=device)
    hashes = torch.zeros((4, 24), dtype=torch.int64, device=device)
    scratch = torch.empty((4096,), dtype=torch.uint8, device=device)

    rows = lookup_plan.query.table_rows
    weight = torch.zeros((rows, 256), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.full((rows, 8), 127, dtype=torch.uint8, device=device)
    out_backing = torch.full((5, 6144), 77.0, dtype=torch.bfloat16, device=device)
    out = out_backing[:4]

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                hash_plan.request(
                    name="engram-raw-hash",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            _impl._bind_state(
                                st,
                                plan=hash_plan,
                                scratch=scratch,
                                token_ids=t_ids,
                                token_mask=t_mask,
                                query_start_loc=starts,
                                request_slots=slots,
                                committed_history=history,
                                num_seqs=ns,
                                num_tokens=nt,
                                hash_ids=hashes,
                            ),
                            4,
                        )
                    ),
                ),
                lookup_plan.request(
                    name="engram-raw-lookup",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run_lookup(
                            _impl._bind_lookup_state(
                                st,
                                plan=lookup_plan,
                                weight=weight,
                                scales=scales,
                                hash_ids=hashes,
                                num_tokens=nt,
                                out=out,
                            ),
                            4,
                            clear_tail=True,
                        )
                    ),
                ),
            )
        )
        session.freeze()

        hb = engram.bind(
            hash_plan,
            scratch=scratch,
            token_ids=t_ids,
            token_mask=t_mask,
            query_start_loc=starts,
            request_slots=slots,
            committed_history=history,
            num_seqs=ns,
            num_tokens=nt,
            hash_ids=hashes,
        )

        # Raw lookup_op with prepared_tokens > max_tokens must raise and preserve the canary row.
        with pytest.raises(ValueError, match="token count exceeds capacity"):
            engram.lookup_op(
                lookup_plan.handle, weight, scales, hashes, nt, out, 5, True
            )
        assert torch.all(out_backing[4] == 77.0)

        # Raw lookup_op with wrong shape or wrong dtype must raise.
        with pytest.raises(ValueError, match="out must have shape"):
            engram.lookup_op(
                lookup_plan.handle, weight, scales, hashes, nt, out_backing, 4, True
            )
        with pytest.raises(TypeError, match="weight must have dtype"):
            engram.lookup_op(
                lookup_plan.handle,
                weight.view(torch.uint8),
                scales,
                hashes,
                nt,
                out,
                4,
                True,
            )

        # Raw hash_op with prepared_tokens > max_tokens, bad shape, or aliased buffers must raise.
        with pytest.raises(ValueError, match="token count exceeds capacity"):
            engram.hash_op(
                hash_plan.handle,
                t_ids,
                t_mask,
                starts,
                slots,
                history,
                ns,
                nt,
                hashes,
                hb.compressed,
                hb.request_ids,
                5,
            )
        with pytest.raises(ValueError, match="committed_history must have shape"):
            engram.hash_op(
                hash_plan.handle,
                t_ids,
                t_mask,
                starts,
                slots,
                torch.zeros((3, 3), dtype=torch.int64, device=device),
                ns,
                nt,
                hashes,
                hb.compressed,
                hb.request_ids,
                4,
            )
        with pytest.raises(ValueError, match="must not overlap"):
            engram.hash_op(
                hash_plan.handle,
                t_ids,
                t_mask,
                starts,
                slots,
                history,
                ns,
                nt,
                hashes,
                t_ids,
                hb.request_ids,
                4,
            )
