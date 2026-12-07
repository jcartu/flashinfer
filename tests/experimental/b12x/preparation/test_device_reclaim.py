"""A finished preparation reclaims the device memory its losing candidates used."""

import weakref
from dataclasses import replace

import pytest

from b12x._lib import program_cache
from b12x.preparation import PreparedCall
from ..conftest import require_b12x
from .test_defaults import Config, contract
from .test_session import _deterministic_timer, declaration, request, session


def test_race_releases_factory_results_between_batches(tmp_path, monkeypatch):
    references = {}

    class State:
        def __init__(self, width):
            self.value = width * 3

    @program_cache.program_cache(scope="preparation")
    def factory(width):
        if width == 4:
            assert references[1]() is None
            assert references[2]() is not None
        value = State(width)
        references[width] = weakref.ref(value)
        return value

    plan = replace(
        declaration(tuning=contract(values=(1, 2, 4, 8))),
        _materialize=lambda selection, device: factory(selection.config.width),
    )
    item = plan.request(
        name="bounded",
        prepare_call=lambda state: PreparedCall(run=lambda: state.value),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    with session(tmp_path, race_batch=2) as engine:
        job = engine.begin((item,))

        def check_cleanup_ownership():
            assert not job._temporaries

        _deterministic_timer(monkeypatch, stop=check_cleanup_ownership)
        while not job.advance().done:
            pass
        assert job.result().selections["bounded"].config.width == 2
        assert plan.prepared.state.value == 6
        assert [width for width, ref in references.items() if ref() is not None] == [2]


def test_race_reclaims_device_memory_once_after_every_trial_closes(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    trial_closed, calls, reclaimed = [], [], []

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
            close=lambda: trial_closed.append(state.value),
        )

    def reclaim(keep, *, stack_limit):
        reclaimed.append((frozenset(keep), stack_limit, sorted(trial_closed)))

    monkeypatch.setattr(program_cache, "reclaim_device_memory", reclaim)
    with session(tmp_path) as engine:
        result = engine.prepare(
            (
                request(
                    name="first", tuning=contract(), calls=calls, benchmark=benchmark
                ),
            )
        )
        assert result.benchmarked_candidates == 3
        kept = frozenset(result.plans["first"].prepared.programs)
    # A host device has no stack limit; every trial closed before the reclaim ran.
    assert reclaimed == [(kept, None, [3, 6, 12])]
    with session(tmp_path, autotune=False, cache_only=True) as engine:
        result = engine.prepare(
            (request(name="cached", tuning=contract(), calls=calls),)
        )
        assert result.selections["cached"].source == "cached"
        assert result.benchmarked_candidates == 0
    # A preparation without a race launched no losing candidate.
    assert len(reclaimed) == 1


def test_host_reclaim_collects_cycles_without_touching_a_device():
    class Node:
        pass

    node = Node()
    node.cycle = node
    ref = weakref.ref(node)
    del node
    program_cache.reclaim_device_memory(frozenset(), stack_limit=None)
    assert ref() is None


def test_gpu_reclaim_restores_the_prior_stack_limit_and_keeps_prepared_plans_runnable():
    device = require_b12x()
    import torch
    from cuda.bindings import runtime
    from b12x.norm import hyperconnection as hc
    from b12x.norm.hyperconnection import _impl
    from b12x.preparation import FrozenMapping, PreparationSession

    source = torch.randn((1, 12), device=device, dtype=torch.bfloat16)
    output = torch.empty((1, 6), device=device, dtype=torch.bfloat16)
    declaration = hc.plan(
        hc.Caps(device=device, max_tokens=1, hidden_size=6),
        invocation=FrozenMapping({"operation": "swiglu", "limit": 2.0}),
    )

    def call(state):
        return PreparedCall(
            run=lambda: _impl.run_swiglu_impl(source, limit=2.0, out=output, plan=state)
        )

    with PreparationSession(device=device, autotune=False, compile_workers=0) as engine:
        engine.prepare((declaration.request(name="swiglu", prepare_call=call),))
        before = program_cache.stack_limit_bytes()
        expected = output.clone()
        program_cache.reclaim_device_memory(
            frozenset(declaration.prepared.programs), stack_limit=before
        )
        assert program_cache.stack_limit_bytes() == before
        assert (
            runtime.cudaDeviceSetLimit(
                runtime.cudaLimit.cudaLimitStackSize, before + 512
            )[0]
            == 0
        )
        program_cache.reclaim_device_memory(
            frozenset(declaration.prepared.programs), stack_limit=before
        )
        assert program_cache.stack_limit_bytes() == before
        output.fill_(float("nan"))
        hc.run_swiglu(source, limit=2.0, out=output, plan=declaration)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_reclaim_device_memory_preserves_retained_programs_and_empties_cuda_cache(
    monkeypatch,
):
    import sys
    import types
    import torch
    from b12x._lib.compile_plan import (
        ProgramKey,
        _RESIDENT_PROGRAMS,
    )

    class _FakeExec:
        pass

    key = ProgramKey("cute", "retained-live-trial")
    fake_exec = _FakeExec()
    monkeypatch.setitem(_RESIDENT_PROGRAMS, key, fake_exec)
    monkeypatch.setattr(
        program_cache,
        "_local_memory_bytes",
        lambda executable: 4096 if executable is fake_exec else 0,
    )

    set_limits = []
    fake_runtime = types.SimpleNamespace(
        cudaLimit=types.SimpleNamespace(cudaLimitStackSize=1),
        cudaDeviceSetLimit=lambda limit_kind, value: (set_limits.append(value) or (0,)),
    )
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.runtime = fake_runtime
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bindings = fake_bindings
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)

    emptied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    monkeypatch.setattr(
        program_cache, "retained_program_keys", lambda: frozenset({key})
    )
    program_cache.reclaim_device_memory(frozenset(), stack_limit=1024)

    assert set_limits == [0, 4096]
    assert emptied == [True]


def test_instantiate_reclaims_pressure_and_retries_once_on_cuda_oom(
    tmp_path, monkeypatch
):
    import torch

    attempts = []
    reclaimed = []
    closed = []

    def materialize(selection, device):
        attempts.append(("materialize", len(attempts)))
        if len(attempts) == 1:
            raise torch.OutOfMemoryError(
                "CUDA out of memory. Tried to allocate 192.00 MiB (125.56 MiB free)"
            )
        return selection.config.width * 5

    def prepare_call(state):
        return PreparedCall(run=lambda: state, close=lambda: closed.append(state))

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(name="wo_proj", prepare_call=prepare_call)

    def fake_reclaim(keep, *, stack_limit):
        reclaimed.append((frozenset(keep), stack_limit))

    monkeypatch.setattr(program_cache, "reclaim_device_memory", fake_reclaim)

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        job._race_eviction = lambda: None
        while not job.advance().done:
            pass
        result = job.result()
        expected = result.selections["wo_proj"].config.width * 5
        assert result.plans["wo_proj"].prepared.state == expected
        assert len(attempts) == 2
        assert len(reclaimed) == 1
        assert job._race_eviction is None
        assert closed == []

    # Persistent OOM after the single reclaim retry fails cleanly with request context.
    oom_attempts = []

    def always_oom(selection, device):
        oom_attempts.append(1)
        raise torch.OutOfMemoryError("CUDA out of memory")

    plan_fail = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=always_oom,
    )
    item_fail = plan_fail.request(name="wo_fail", prepare_call=prepare_call)
    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        with pytest.raises(torch.OutOfMemoryError, match="wo_fail failed to prepare"):
            engine.prepare((item_fail,))
        assert len(oom_attempts) == 2


def test_instantiate_oom_during_prime_cleans_partial_guard_before_retry(
    tmp_path, monkeypatch
):
    import torch

    prime_calls = []
    closed = []
    reclaimed = []

    def prepare_call(state):
        def run():
            prime_calls.append(state)
            if len(prime_calls) == 1:
                raise torch.OutOfMemoryError("CUDA out of memory during prime")

        return PreparedCall(run=run, close=lambda: closed.append(state))

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=lambda selection, device: selection.config.width * 7,
    )
    item = plan.request(name="prime_oom", prepare_call=prepare_call)
    monkeypatch.setattr(
        program_cache,
        "reclaim_device_memory",
        lambda keep, *, stack_limit: reclaimed.append(True),
    )

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        result = engine.prepare((item,))
        expected = result.selections["prime_oom"].config.width * 7
        assert result.plans["prime_oom"].prepared.state == expected
        assert len(prime_calls) == 2
        assert reclaimed == [True]
        assert closed == [expected]


def test_race_boundary_proactively_reclaims_when_free_vram_is_low(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    import torch
    from b12x.preparation.device import DetectedDevice

    _deterministic_timer(monkeypatch)
    reclaimed = []
    monkeypatch.setattr(
        program_cache,
        "reclaim_device_memory",
        lambda keep, *, stack_limit: reclaimed.append((frozenset(keep), stack_limit)),
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda ordinal: (512 << 20, 96 << 30)
    )

    with session(tmp_path) as engine:
        job = engine.begin((request(name="tight", tuning=contract()),))
        job._race_eviction = lambda: None
        job._benchmarked = 3
        monkeypatch.setattr(engine, "device", DetectedDevice(0, None))
        monkeypatch.setattr(engine, "_synchronize", lambda: None)
        monkeypatch.setattr(engine, "_gpu_scope", nullcontext)
        assert job._maybe_reclaim_device_pressure() is True
        assert job._race_eviction is None
        assert len(reclaimed) == 1

        # Plenty of free VRAM skips proactive mid-job reclamation.
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda ordinal: (20 << 30, 96 << 30)
        )
        job._race_eviction = lambda: None
        assert job._maybe_reclaim_device_pressure() is False
        assert job._race_eviction is not None
        assert len(reclaimed) == 1
        job.close()


def test_collective_race_evicts_losing_candidates_per_batch_and_reclaims_under_low_vram(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from b12x.preparation import CollectiveRequirement
    from b12x.preparation import _collective as collective_module
    from b12x.preparation.device import DetectedDevice

    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        collective_module,
        "capture_benchmark_call",
        lambda call, *, repetitions=1: call,
    )
    evict_calls = []
    reclaimed = []
    real_evict = program_cache.evict_unretained

    def spy_evict(keep):
        evict_calls.append(frozenset(keep))
        return real_evict(keep)

    monkeypatch.setattr(program_cache, "evict_unretained", spy_evict)
    monkeypatch.setattr(
        program_cache,
        "reclaim_device_memory",
        lambda keep, *, stack_limit: reclaimed.append((frozenset(keep), stack_limit)),
    )
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda ordinal: (512 << 20, 96 << 30)
    )

    coll_contract = replace(
        contract(values=(1, 2, 4)),
        collective_signature=lambda query: {"rows": query.rows},
    )
    plan = replace(
        declaration(tuning=coll_contract),
        _materialize=lambda selection, device: SimpleNamespace(
            value=selection.config.width * 3
        ),
    )
    item = plan.request(
        name="comm_op",
        prepare_call=lambda state: PreparedCall(run=lambda: state.value),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None, capture_safe=False
        ),
        collective=CollectiveRequirement(key="comm-test", ranks=(0,)),
    )

    def coordinator(state):
        if state.ready_collective_tuning is not None:
            return (state.ready_collective_tuning,)
        if state.ready_collectives:
            return state.ready_collectives[0].key
        return None

    from b12x.preparation import _measurement

    monkeypatch.setattr(
        _measurement, "_l2_flush_fn", lambda device, *, enabled: (lambda: None)
    )
    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    with session(tmp_path, compile_workers=0) as engine:
        monkeypatch.setattr(engine, "device", DetectedDevice(0, None))
        monkeypatch.setattr(engine, "_synchronize", lambda: None)
        monkeypatch.setattr(engine, "_gpu_scope", nullcontext)
        result = engine.prepare((item,), coordinator=coordinator)
        assert result.selections["comm_op"].config.width == 2
        # Per-batch eviction ran during the collective race, low-VRAM reclaim ran in finally,
        # and end-of-job reclaim ran after completion.
        assert len(evict_calls) >= 3
        assert len(reclaimed) == 2


def test_instantiate_oom_retry_reenters_no_compilation_when_not_direct(
    tmp_path, monkeypatch
):
    import torch
    from b12x._lib.compile_plan import ProgramKey
    from b12x.preparation.types import Selection

    attempts = []
    reclaimed_keeps = []
    evicted_keeps = []
    clear_calls = []
    no_compile_entries = []
    expected_key = ProgramKey("cute", "wo-proj-candidate")

    def materialize(selection, device):
        attempts.append(selection.config.width)
        if len(attempts) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return selection.config.width * 11

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(
        name="nondirect_oom",
        prepare_call=lambda state: PreparedCall(run=lambda: state),
    )
    from contextlib import contextmanager
    from b12x.preparation import _measurement, session as session_mod

    real_no_compilation = _measurement.no_compilation

    @contextmanager
    def spy_no_compilation():
        no_compile_entries.append(True)
        with real_no_compilation():
            yield

    monkeypatch.setattr(_measurement, "no_compilation", spy_no_compilation)
    real_evict = session_mod.evict_unretained
    monkeypatch.setattr(
        session_mod,
        "evict_unretained",
        lambda keep: (evicted_keeps.append(frozenset(keep)), real_evict(keep))[1],
    )
    monkeypatch.setattr(
        program_cache,
        "reclaim_device_memory",
        lambda keep, *, stack_limit: reclaimed_keeps.append(frozenset(keep)),
    )

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        monkeypatch.setattr(
            job._program_cache, "clear", lambda: clear_calls.append(True)
        )
        selection = Selection(
            plan.component_id,
            plan.contract.encode_query(plan.query),
            Config(width=2),
            "default",
        )
        state, call, guard, _ = job._instantiate(
            item,
            selection,
            item.prepare_call,
            frozenset({expected_key}),
            compile_directly=False,
        )
        assert state == 22
        assert attempts == [2, 2]
        assert len(no_compile_entries) == 2
        assert len(reclaimed_keeps) == 1
        assert len(evicted_keeps) == 1
        assert clear_calls == []
        guard.finish()
        job._temporaries.remove(guard.finish)
        job.close()


def test_instantiate_rejection_cleanup_oom_propagates_without_retrying(
    tmp_path, monkeypatch
):
    import torch
    from b12x.preparation.types import CandidateResourceIneligibleError

    materialize_calls = []

    def materialize(selection, device):
        materialize_calls.append(1)
        return selection.config.width

    def prepare_call(state):
        def prime_reject():
            raise CandidateResourceIneligibleError("too much shared memory")

        def close_oom():
            raise torch.OutOfMemoryError("CUDA out of memory during cleanup")

        return PreparedCall(run=prime_reject, close=close_oom)

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(name="reject_cleanup", prepare_call=prepare_call)

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        from b12x.preparation.types import Selection

        selection = Selection(
            plan.component_id,
            plan.contract.encode_query(plan.query),
            Config(width=2),
            "tuned",
        )
        with pytest.raises(
            torch.OutOfMemoryError,
            match="reject_cleanup failed to prepare.*during cleanup",
        ):
            job._instantiate(
                item,
                selection,
                item.prepare_call,
                frozenset(),
                compile_directly=False,
                reject_unlaunchable=True,
            )
        assert materialize_calls == [1]
        job._temporaries.clear()
        job.close()


def test_instantiate_collective_request_does_not_retry_locally_on_oom(
    tmp_path, monkeypatch
):
    import torch
    from b12x.preparation.types import CollectiveRequirement, Selection

    attempts = []

    def materialize(selection, device):
        attempts.append(selection.config.width)
        raise torch.OutOfMemoryError("CUDA out of memory")

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(
        name="collective_oom",
        prepare_call=lambda state: PreparedCall(run=lambda: state),
        collective=CollectiveRequirement("comm:allreduce", (0, 1)),
    )

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        selection = Selection(
            plan.component_id,
            plan.contract.encode_query(plan.query),
            Config(width=2),
            "default",
        )
        with pytest.raises(torch.OutOfMemoryError, match="CUDA out of memory"):
            job._instantiate(
                item,
                selection,
                item.prepare_call,
                frozenset(),
                compile_directly=False,
            )
        assert attempts == [2]
        job.close()


def test_is_cuda_oom_distinguishes_cuda_from_cpu_oom():
    import torch
    from b12x.preparation._measurement import _is_cuda_oom

    assert _is_cuda_oom(torch.OutOfMemoryError("CUDA out of memory")) is True
    assert _is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate")) is True
    assert (
        _is_cuda_oom(RuntimeError("CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY")) is True
    )
    assert _is_cuda_oom(RuntimeError("cudaErrorMemoryAllocation")) is True
    assert _is_cuda_oom(torch.OutOfMemoryError("CPU out of memory")) is False
    assert _is_cuda_oom(RuntimeError("DefaultCPUAllocator: not enough memory")) is False


def test_instantiate_oom_retry_preserves_live_sibling_trial_programs(
    tmp_path, monkeypatch
):
    import torch
    from b12x._lib.compile_plan import (
        CompiledCuTeProgram,
        ProgramKey,
        record_program,
        retain_compiled_programs,
    )
    from b12x.preparation.types import Selection

    sibling_key = ProgramKey("cute", "live-sibling-trial")
    retry_key = ProgramKey("cute", "retrying-trial")
    stale_key = ProgramKey("cute", "stale-losing-trial")
    sibling_exec = CompiledCuTeProgram(lambda: None, sibling_key)
    stale_exec = CompiledCuTeProgram(lambda: None, stale_key)

    sibling_cache = {"sibling": sibling_exec, "stale": stale_exec}
    program_cache.register_program_cache(sibling_cache)

    attempts = []

    def materialize(selection, device):
        attempts.append(selection.config.width)
        if len(attempts) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return selection.config.width * 7

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(
        name="midbatch_oom",
        prepare_call=lambda state: PreparedCall(run=lambda: state),
    )

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        try:
            # Simulate an already-live trial from the same batch holding sibling_key.
            with retain_compiled_programs() as live_sibling_retained:
                record_program(sibling_key, sibling_exec)
            assert sibling_key in program_cache.retained_program_keys()

            selection = Selection(
                plan.component_id,
                plan.contract.encode_query(plan.query),
                Config(width=2),
                "tuned",
            )
            state, call, guard, _ = job._instantiate(
                item,
                selection,
                item.prepare_call,
                frozenset({retry_key}),
                compile_directly=False,
                reject_unlaunchable=True,
            )
            assert state == 14
            assert attempts == [2, 2]
            # Live sibling trial survived mid-batch OOM reclaim while stale loser was evicted.
            assert "sibling" in sibling_cache
            assert "stale" not in sibling_cache
            assert sibling_key in program_cache.retained_program_keys()
            guard.finish()
            job._temporaries.remove(guard.finish)
            del live_sibling_retained
        finally:
            job.close()
            program_cache._MAPPING_CACHES[:] = [
                entry
                for entry in program_cache._MAPPING_CACHES
                if entry[0] is not sibling_cache
            ]


def test_instantiate_oom_retry_drops_failed_attempt_retained_handle_before_reclaim(
    tmp_path, monkeypatch
):
    import torch
    from b12x._lib.compile_plan import (
        CompiledCuTeProgram,
        ProgramKey,
        record_program,
    )
    from b12x.preparation.types import Selection

    failed_key = ProgramKey("cute", "attempt0-failed-program")
    failed_exec = CompiledCuTeProgram(lambda: None, failed_key)
    cache = {"failed": failed_exec}
    program_cache.register_program_cache(cache)

    attempts = []
    retained_during_reclaim = []

    def materialize(selection, device):
        attempts.append(selection.config.width)
        if len(attempts) == 1:
            record_program(failed_key, failed_exec)
            raise torch.OutOfMemoryError("CUDA out of memory")
        # Attempt 1 simulates reloading failed_key from the on-disk artifact store
        # under no_compilation() after attempt 0's cached copy was evicted.
        reloaded_exec = CompiledCuTeProgram(lambda: None, failed_key)
        record_program(failed_key, reloaded_exec)
        return selection.config.width * 5

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(
        name="drop_failed_retained",
        prepare_call=lambda state: PreparedCall(run=lambda: state),
    )

    real_reclaim = program_cache.reclaim_device_memory

    def spy_reclaim(keep, *, stack_limit):
        retained_during_reclaim.append(program_cache.retained_program_keys())
        return real_reclaim(keep, stack_limit=stack_limit)

    monkeypatch.setattr(program_cache, "reclaim_device_memory", spy_reclaim)

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        try:
            selection = Selection(
                plan.component_id,
                plan.contract.encode_query(plan.query),
                Config(width=2),
                "default",
            )
            state, call, guard, retry_retained = job._instantiate(
                item,
                selection,
                item.prepare_call,
                frozenset({failed_key}),
                compile_directly=False,
            )
            assert state == 10
            assert attempts == [2, 2]
            assert len(retained_during_reclaim) == 1
            # Attempt 0's retained handle was dropped before reclaim, so failed_key was
            # neither pinned in retained_program_keys() nor kept in the cache, and then
            # attempt 1 reloaded and repinned it cleanly under no_compilation().
            assert failed_key not in retained_during_reclaim[0]
            assert "failed" not in cache
            assert failed_key in program_cache.retained_program_keys()
            guard.finish()
            job._temporaries.remove(guard.finish)
            del retry_retained
        finally:
            job.close()
            program_cache._MAPPING_CACHES[:] = [
                entry
                for entry in program_cache._MAPPING_CACHES
                if entry[0] is not cache
            ]


def test_instantiate_compile_directly_oom_retry_evicts_memo_and_repins_program(
    tmp_path,
):
    import torch
    from b12x._lib.compile_plan import (
        CompiledCuTeProgram,
        ProgramKey,
        record_program,
    )
    from b12x.preparation.types import Selection

    first_key = ProgramKey("cute", "direct-attempt0-program")
    first_exec = CompiledCuTeProgram(lambda: None, first_key)
    factory_calls = []

    @program_cache.program_cache(scope="preparation")
    def build_exec(width):
        factory_calls.append(width)
        record_program(first_key, first_exec)
        return first_exec

    attempts = []

    def materialize(selection, device):
        attempts.append(selection.config.width)
        built = build_exec(selection.config.width)
        if len(attempts) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return built

    plan = replace(
        declaration(tuning=contract(values=(2,))),
        _materialize=materialize,
    )
    item = plan.request(
        name="direct_retry_used",
        prepare_call=lambda state: PreparedCall(run=lambda: state),
    )

    with session(tmp_path, autotune=False, compile_workers=0) as engine:
        job = engine.begin((item,))
        try:
            with job._program_cache.activate():
                expected = set()
                selection = Selection(
                    plan.component_id,
                    plan.contract.encode_query(plan.query),
                    Config(width=2),
                    "default",
                )
                state, call, guard, retained = job._instantiate(
                    item,
                    selection,
                    item.prepare_call,
                    expected,
                    compile_directly=True,
                    prime=False,
                )
                assert state is first_exec
                assert attempts == [2, 2]
                # Clearing _program_cache on direct retry ensured attempt 1 re-ran
                # the factory, repinning first_key in both expected and retained.
                assert factory_calls == [2, 2]
                assert first_key in expected
                assert first_key in program_cache.retained_program_keys()
                guard.finish()
                job._temporaries.remove(guard.finish)
                del retained
        finally:
            job.close()
