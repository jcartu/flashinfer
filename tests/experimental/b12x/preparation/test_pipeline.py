"""Preparation pipelines discovery and compilation ahead of candidate races."""

import os
from types import SimpleNamespace

from b12x._lib.compile_plan import ProgramKey
from b12x._lib.compile_pool import CompilationPlan, CompileJob
from b12x.preparation import MemoryRequirements, Plan, PreparedCall
from b12x.preparation import session as session_module
from b12x.preparation._cache import SelectionCache

from .test_defaults import Query, contract
from .test_session import _deterministic_timer, session


class Pool:
    """Optional work stays queued; required work completes immediately."""

    def __init__(self, available):
        self.available = available
        self.submissions = []

    def submit_plans(self, plans, *, required=True):
        for plan in plans:
            self.submissions.append((plan.programs, required))
            if required:
                self.available.update(plan.programs)


def _program(tag, width):
    return ProgramKey("cute", f"{tag}-{width}")


def _request(tag, rows, prepared):
    def benchmark(state):
        prepared.append((tag, state.width))
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    plan = Plan(
        contract=contract(),
        query=Query(rows),
        _compile_jobs=lambda config, device: (
            CompileJob.create("test.pipeline:compile", tag, config.width),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            width=selection.config.width, value=selection.config.width * 3
        ),
    )
    return plan.request(
        name=tag,
        prepare_call=lambda state: PreparedCall(run=lambda: None),
        benchmark_call=benchmark,
    )


def test_lookahead_ready_first_cold_promotion_and_one_selection_write(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    available = {_program("first", 4)}
    pool = Pool(available)
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (_program(*job.args),)),
    )
    monkeypatch.setattr(
        session_module, "compiled_program_available", available.__contains__
    )
    writes = []
    real_replace = os.replace

    def replace(source, target):
        if str(target).endswith(".json"):
            writes.append(target)
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", replace)
    prepared = []
    first, second = _request("first", 3, prepared), _request("second", 5, prepared)
    with session(tmp_path, compile_workers=2) as engine:
        monkeypatch.setattr(engine, "_compiler", lambda: pool)
        result = engine.prepare((first, second))

    # Job start queues both obligations' candidates, in race order, before the
    # first race makes anything required.
    optional = [programs for programs, required in pool.submissions if not required]
    first_required = next(
        index for index, (_, required) in enumerate(pool.submissions) if required
    )
    head = [programs for programs, _ in pool.submissions[:first_required]]
    assert head == [
        (_program("first", 1),),
        (_program("first", 2),),
        (_program("second", 1),),
        (_program("second", 2),),
        (_program("second", 4),),
    ]
    assert (_program("first", 4),) not in optional
    # The precompiled candidate is prepared first; the cold tail is promoted
    # as one block before its candidates are prepared.
    assert [width for tag, width in prepared if tag == "first"] == [4, 1, 2]
    promoted = {programs for programs, required in pool.submissions if required}
    assert {(_program("first", 1),), (_program("first", 2),)} <= promoted
    assert result.selections["first"].source == "tuned"
    assert result.selections["second"].source == "tuned"
    assert result.selections["first"].config.width == 2
    # Selections reach the file in one write per job, and persist.
    assert len(writes) == 1
    reloaded = SelectionCache(tmp_path, engine._cache.identity)
    assert len(reloaded.records) == 2


class _FakeCompilePool:
    """Minimal compile-pool stub with programmable submit and wait hooks."""

    pending = False
    active_compilations = 0

    def __init__(self, *, on_submit=None, on_wait=None):
        self._on_submit = on_submit
        self._on_wait = on_wait
        self.ready_calls = 0

    def cancel_optional(self):
        pass

    def close(self, *, terminate=False):
        pass

    def summary(self):
        return SimpleNamespace(cute_compilations=0, triton_compilations=0)

    def submit_plans(self, plans, *, required=True):
        if self._on_submit is not None:
            self._on_submit(plans, required=required)

    def ready(self, batch):
        self.ready_calls += 1
        return False

    def wait_for_progress(self, timeout=0.05):
        if self._on_wait is not None:
            self._on_wait(timeout)


def test_race_promotes_only_batch_deficit_and_prepares_ready_without_hol_blocking(
    tmp_path, monkeypatch
):
    from b12x.preparation.types import CandidateResourceIneligibleError

    _deterministic_timer(monkeypatch)
    available = {_program("race", 99)}
    events = []
    release_order = [
        (_program("race", 2),),
        (_program("race", 1),),
        (_program("race", 8),),
        (_program("race", 4),),
    ]
    release_cursor = 0

    def on_submit(plans, *, required=True):
        if required:
            for plan in plans:
                events.append(("promote", plan.programs[0].key))

    def on_wait(timeout):
        nonlocal release_cursor
        events.append(("wait", release_cursor))
        if release_cursor < len(release_order):
            available.update(release_order[release_cursor])
            release_cursor += 1

    pool = _FakeCompilePool(on_submit=on_submit, on_wait=on_wait)
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (_program(*job.args),)),
    )
    monkeypatch.setattr(
        session_module, "compiled_program_available", available.__contains__
    )
    prepared = []

    def benchmark(state):
        prepared.append(state.width)
        events.append(("prepare", f"race-{state.width}"))
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    plan = Plan(
        contract=contract(default=99, values=(1, 2, 4, 8)),
        query=Query(3),
        _compile_jobs=lambda config, device: (
            CompileJob.create("test.pipeline:compile", "race", config.width),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            width=selection.config.width, value=selection.config.width * 3
        ),
    )
    req = plan.request(
        name="race",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
        benchmark_call=benchmark,
    )

    with session(tmp_path, compile_workers=2, race_batch=2) as engine:
        monkeypatch.setattr(engine, "_compiler", lambda: pool)
        engine._pool = pool
        result = engine.prepare((req,))

    # Before the first wait, ONLY batch 1's deficit (race-1 and race-2) was
    # promoted, NOT race-4 or race-8.
    first_wait_idx = events.index(("wait", 0))
    promoted_before_first_wait = [
        key for kind, key in events[:first_wait_idx] if kind == "promote"
    ]
    assert promoted_before_first_wait == ["race-1", "race-2"]
    # Width 2 finished before width 1, so width 2 was prepared first without
    # head-of-line blocking behind width 1; likewise width 8 before width 4.
    assert prepared == [2, 1, 8, 4]
    assert result.selections["race"].config.width == 2

    # Rejection case: verify race-4 is promoted strictly AFTER rej-1 is rejected.
    available2 = {_program("rej", 99)}
    rej_events = []

    def on_submit_rej(plans, *, required=True):
        if required:
            for plan in plans:
                rej_events.append(("promote", plan.programs[0].key))
                available2.update(plan.programs)

    pool2 = _FakeCompilePool(on_submit=on_submit_rej)
    monkeypatch.setattr(
        session_module, "compiled_program_available", available2.__contains__
    )

    def materialize_rejecting_first(selection, device):
        if selection.config.width == 1:
            rej_events.append(("reject", "rej-1"))
            raise CandidateResourceIneligibleError("too much smem")
        rej_events.append(("prepare", f"rej-{selection.config.width}"))
        return SimpleNamespace(
            width=selection.config.width, value=selection.config.width * 3
        )

    plan2 = Plan(
        contract=contract(default=99, values=(1, 2, 4)),
        query=Query(3),
        _compile_jobs=lambda config, device: (
            CompileJob.create("test.pipeline:compile", "rej", config.width),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize_rejecting_first,
    )
    req2 = plan2.request(
        name="rej",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    with session(tmp_path / "rej", compile_workers=2, race_batch=2) as engine2:
        monkeypatch.setattr(engine2, "_compiler", lambda: pool2)
        engine2._pool = pool2
        result2 = engine2.prepare((req2,))
    assert rej_events.index(("reject", "rej-1")) < rej_events.index(
        ("promote", "rej-4")
    )
    assert [key for kind, key in rej_events if kind == "promote"] == [
        "rej-1",
        "rej-2",
        "rej-4",
    ]
    assert result2.selections["rej"].config.width == 2


def test_prefetched_ready_peer_is_consumed_before_measure_when_earlier_candidate_finishes(
    tmp_path, monkeypatch
):
    from b12x.preparation.session import PreparationJob

    _deterministic_timer(monkeypatch)
    available = {_program("pref", 99)}
    pending_loads = set()
    prepared_order = []
    waits = 0
    original_prefetch = PreparationJob._prefetch
    original_trial = PreparationJob._trial
    original_measure = PreparationJob._measure

    def on_wait(timeout):
        nonlocal waits
        waits += 1
        if waits == 1:
            # B (width=2) and C (width=4) finish while A (width=1) is still compiling.
            available.update({_program("pref", 2), _program("pref", 4)})

    def prefetch(job, obligation, items):
        pending_loads.update(index for index, _ in items)
        return original_prefetch(job, obligation, items)

    def trial(job, obligation, index, assignment, config):
        # While preparing B (width=2), A (width=1) finishes compiling.
        if config.width == 2:
            available.add(_program("pref", 1))
        result = yield from original_trial(job, obligation, index, assignment, config)
        pending_loads.discard(index)
        prepared_order.append(config.width)
        return result

    def measure(job, trials, **kwargs):
        assert not pending_loads
        return (yield from original_measure(job, trials, **kwargs))

    pool = _FakeCompilePool(on_wait=on_wait)
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (_program(*job.args),)),
    )
    monkeypatch.setattr(
        session_module, "compiled_program_available", available.__contains__
    )
    monkeypatch.setattr(PreparationJob, "_prefetch", prefetch)
    monkeypatch.setattr(PreparationJob, "_trial", trial)
    monkeypatch.setattr(PreparationJob, "_measure", measure)

    plan = Plan(
        contract=contract(default=99, values=(1, 2, 4)),
        query=Query(3),
        _compile_jobs=lambda config, device: (
            CompileJob.create("test.pipeline:compile", "pref", config.width),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            width=selection.config.width, value=selection.config.width * 3
        ),
    )
    req = plan.request(
        name="pref",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    with session(tmp_path, compile_workers=2, race_batch=2) as engine:
        monkeypatch.setattr(engine, "_compiler", lambda: pool)
        engine._pool = pool
        result = engine.prepare((req,))

    # B was prepared first, C was prefetched for slot 2, and even though A
    # published during B's trial, C was selected next so pending_loads was empty
    # at entry to measure(), and A ran in batch 2.
    assert prepared_order == [2, 4, 1]
    assert result.selections["pref"].config.width == 2


def test_carried_champion_stop_and_publish_on_same_resume_skips_trial(
    tmp_path, monkeypatch
):
    from b12x.preparation._race_cache import RaceCheckpoint
    from b12x.preparation.session import PreparationJob

    _deterministic_timer(monkeypatch)
    available = {_program("champ", 99)}
    trial_calls = []
    promoted_required = []
    wait_calls = 0
    original_trial = PreparationJob._trial

    def spy_trial(job, obligation, index, assignment, config):
        trial_calls.append(config.width)
        return (yield from original_trial(job, obligation, index, assignment, config))

    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (_program(*job.args),)),
    )
    monkeypatch.setattr(
        session_module, "compiled_program_available", available.__contains__
    )
    monkeypatch.setattr(PreparationJob, "_trial", spy_trial)

    plan = Plan(
        contract=contract(default=99, values=(1, 2, 4)),
        query=Query(3),
        _compile_jobs=lambda config, device: (
            CompileJob.create("test.pipeline:compile", "champ", config.width),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            width=selection.config.width, value=selection.config.width * 3
        ),
    )
    req = plan.request(
        name="champ",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )

    with session(tmp_path, compile_workers=2, race_batch=2) as engine:

        def on_submit(plans, *, required=True):
            if required:
                for comp_plan in plans:
                    promoted_required.append(comp_plan.programs[0].key)

        def on_wait(timeout):
            nonlocal wait_calls
            wait_calls += 1
            # Publish the carried champion AND request stop before resuming.
            available.add(_program("champ", 2))
            engine._stop.set()

        pool = _FakeCompilePool(on_submit=on_submit, on_wait=on_wait)
        monkeypatch.setattr(engine, "_compiler", lambda: pool)
        engine._pool = pool
        checkpoint = RaceCheckpoint(measurements={0: 10.0, 1: 5.0}, champion=1)
        monkeypatch.setattr(
            engine._race_progress_cache(), "load", lambda key: checkpoint
        )
        result = engine.prepare((req,))

    # Only the carried champion (width=2) was promoted before the wait fired,
    # proving we stopped in the carried-champion wait branch rather than the
    # batch loop, and _trial was never called despite champ-2 publishing.
    assert wait_calls == 1
    assert promoted_required == ["champ-2"]
    assert trial_calls == []
    assert result.selections["champ"].source == "default"


def test_race_avoids_compile_yield_when_pump_pipeline_sees_ready_artifact(
    tmp_path, monkeypatch
):
    from b12x.preparation.session import PreparationJob

    _deterministic_timer(monkeypatch)
    available = {_program("pump", 99)}
    waits = []
    batch_promoted = False
    published = 0
    ready_calls_at_publish = 0

    def on_submit(plans, *, required=True):
        nonlocal batch_promoted
        if required and any(
            program.key in {"pump-1", "pump-2"}
            for comp_plan in plans
            for program in comp_plan.programs
        ):
            batch_promoted = True

    pool = _FakeCompilePool(on_submit=on_submit, on_wait=waits.append)

    def pump_publishing(job, current):
        nonlocal published, ready_calls_at_publish
        # Publish only inside the batch wait loop after required promotion AND
        # pool.ready() has been polled, never during pre-race setup calls.
        if (
            current is not None
            and batch_promoted
            and pool.ready_calls > 0
            and published == 0
        ):
            ready_calls_at_publish = pool.ready_calls
            available.update({_program("pump", 1), _program("pump", 2)})
            published += 1
        if False:
            yield

    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (_program(*job.args),)),
    )
    monkeypatch.setattr(
        session_module, "compiled_program_available", available.__contains__
    )
    monkeypatch.setattr(PreparationJob, "_pump_pipeline", pump_publishing)

    plan = Plan(
        contract=contract(default=99, values=(1, 2)),
        query=Query(3),
        _compile_jobs=lambda config, device: (
            CompileJob.create("test.pipeline:compile", "pump", config.width),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            width=selection.config.width, value=selection.config.width * 3
        ),
    )
    req = plan.request(
        name="pump",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    with session(tmp_path, compile_workers=2, race_batch=2) as engine:
        monkeypatch.setattr(engine, "_compiler", lambda: pool)
        engine._pool = pool
        result = engine.prepare((req,))

    assert batch_promoted is True
    assert ready_calls_at_publish >= 1
    assert published == 1
    assert waits == []
    assert result.selections["pump"].config.width == 2
