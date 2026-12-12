"""Host state-machine boundaries, without substituting a serving kernel."""

import gc
from dataclasses import replace
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    CandidateResourceIneligibleError,
    CollectiveBarrierTimeout,
    CollectiveRequirement,
    DetectedDevice,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    PreparationSession,
    PreparedCall,
    current_plan,
    current_prepared_state,
    plan_from_handle,
    require_prepared,
)
from b12x.preparation.session import PreparationJob
from b12x.preparation._cache import SelectionCache
from b12x.preparation.types import DeviceIdentity, _CompositePlan
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from .test_defaults import Config, Query, contract


def test_collective_barrier_dispatch_contract(tmp_path):
    """The barrier fires on authorization match only, with uniform error surfaces."""
    calls = []

    def barrier(key, ranks):
        """Record each collective barrier invocation."""
        calls.append((key, ranks))

    barrier_session = session(tmp_path, collective_barrier=barrier)
    job = PreparationJob.__new__(PreparationJob)
    job.session = barrier_session
    job._error = None
    job._result = None
    job._closed = False
    requirement = CollectiveRequirement(key="comm.roce:7", ranks=(0, 1))
    job._blocked = requirement
    job._phase = "priming"
    job._active_request = None
    job._completed_requests = 0

    def _gen():
        """Provide an exhausted synthetic job iterator."""
        return
        yield

    job._steps = _gen()
    job._progress = lambda *args, **kwargs: SimpleNamespace()
    job._timing = SimpleNamespace(add=lambda *a: None, record=lambda *a, **k: None)
    job._total_requests = 1

    job._advance(collective_key="other")
    assert calls == [] and job._blocked is requirement

    job._advance(collective_key="comm.roce:7")
    assert calls == [("comm.roce:7", (0, 1))]
    assert job._blocked is None

    def barrier_job():
        """Create a job shell for direct barrier callback checks."""
        job = PreparationJob.__new__(PreparationJob)
        job.session = barrier_session
        return job

    def refusing(key, ranks):
        """Report a barrier timeout for the authorized collective."""
        raise CollectiveBarrierTimeout(key, ranks, ())

    barrier_session.collective_barrier = refusing
    with pytest.raises(CollectiveBarrierTimeout) as info:
        barrier_job()._collective_barrier(requirement)
    assert info.value.key == "comm.roce:7"

    def broken(key, ranks):
        """Simulate a barrier backend store failure."""
        raise OSError("store down")

    barrier_session.collective_barrier = broken
    with pytest.raises(RuntimeError, match="collective barrier.*store down"):
        barrier_job()._collective_barrier(requirement)


def session(tmp_path, **kwargs):
    """Build a CPU preparation session with an isolated selection cache."""
    value = PreparationSession(device=DetectedDevice(None, None), **kwargs)
    value._cache = SelectionCache(
        tmp_path, {"schema_version": 23, "tuning_cache_version": 1}
    )
    return value


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_compiler_process_budget_can_be_limited_without_disabling_tuning(
    tmp_path, monkeypatch, workers
):
    monkeypatch.setenv("B12X_COMPILE_WORKERS", str(workers))
    with session(tmp_path) as engine:
        assert engine.compile_workers == workers
        assert engine.autotune
    with session(tmp_path, compile_workers=2) as engine:
        assert engine.compile_workers == 2


@pytest.mark.parametrize("override", [None, True, False])
def test_off_effort_prepares_heuristic_without_racing_or_cache(
    tmp_path, monkeypatch, override
):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    item = request(name="heuristic", tuning=contract(default=2, values=(1, 2, 4)))
    with session(tmp_path, compile_workers=0) as engine:
        assert not engine.autotune
        monkeypatch.setattr(
            engine,
            "_selection_cache",
            lambda: pytest.fail("off effort must not consult tuned selections"),
        )
        engine.prepare((item,), autotune=override)
        assert item.plan.selection.config.width == 2
        assert item.plan.selection.source == "default"


@pytest.mark.parametrize(
    "identity, workers",
    [
        (DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"), 4),
        (DeviceIdentity("nvidia", (12, 1), 48, "GB10"), 4),
        (DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090"), 8),
        (None, 8),
    ],
)
def test_compiler_default_limits_spark_memory_across_stages(
    monkeypatch, identity, workers
):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: 16)
    monkeypatch.setattr(session_mod, "_available_host_memory_bytes", lambda: 64 << 30)
    with PreparationSession(device=DetectedDevice(None, identity)) as engine:
        assert engine.compile_workers == workers
        engine.configure_compile_workers(2)
        engine.configure_compile_workers()
        assert engine.compile_workers == workers


@pytest.mark.parametrize(
    "cpus, ram_gib, expected",
    [
        (128, 500, 16),
        (64, 256, 16),
        (48, 128, 12),
        (32, 128, 8),
        (16, 64, 8),
        (4, 64, 4),
        (128, 16, 4),
        (128, 6, 1),
        (128, None, 16),
    ],
)
def test_discrete_compiler_default_scales_with_host_cpu_and_memory(
    monkeypatch, cpus, ram_gib, expected
):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: cpus)
    monkeypatch.setattr(
        session_mod,
        "_available_host_memory_bytes",
        lambda: None if ram_gib is None else ram_gib << 30,
    )
    discrete = DetectedDevice(
        None, DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
    )
    with PreparationSession(device=discrete) as engine:
        assert engine.compile_workers == expected


def test_spark_and_integrated_defaults_stay_conservative_on_large_hosts(monkeypatch):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: 128)
    monkeypatch.setattr(session_mod, "_available_host_memory_bytes", lambda: 500 << 30)
    spark = DetectedDevice(None, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))
    with PreparationSession(device=spark) as engine:
        assert engine.compile_workers == 4

    monkeypatch.setattr(session_mod, "_is_integrated_device", lambda device: True)
    integrated = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA Integrated Test")
    )
    assert session_mod._default_compile_workers(integrated) == 4
    # Synthetic devices (identity=None) keep the 8-worker baseline even on integrated hosts.
    synthetic = DetectedDevice(0, None)
    assert session_mod._default_compile_workers(synthetic) == 8


@pytest.mark.parametrize(
    "local_world_size, cpus, ram_gib, expected",
    [
        ("8", 64, 256, 8),
        ("8", 128, 500, 8),
        ("4", 128, 64, 7),
        ("2", 128, 500, 16),
        ("invalid", 128, 500, 16),
    ],
)
def test_discrete_compiler_default_divides_budget_across_local_world_size(
    monkeypatch, local_world_size, cpus, ram_gib, expected
):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world_size)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: cpus)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpu_quota", lambda: None)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: cpus)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cpus)))
    monkeypatch.setattr(
        session_mod, "_available_host_memory_bytes", lambda: ram_gib << 30
    )
    discrete = DetectedDevice(
        None, DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
    )
    assert session_mod._default_compile_workers(discrete) == expected


def test_discrete_compiler_default_does_not_double_divide_pinned_affinity(monkeypatch):
    from b12x.preparation import session as session_mod

    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("sched_getaffinity unavailable on this platform")
    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    # 128-core host where launcher pinned each of 8 ranks to 16 disjoint cores.
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(16)))
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpu_quota", lambda: None)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: 128)
    monkeypatch.setattr(session_mod, "_available_host_memory_bytes", lambda: 500 << 30)
    discrete = DetectedDevice(
        None, DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
    )
    # Keeps per-rank 16-core slice -> 8 workers instead of double-dividing to 2.
    assert session_mod._default_compile_workers(discrete) == 8

    # Shared 16-CPU container cpuset (cpuset.cpus.effective = 0-15) with 8 ranks
    # still divides the shared cpuset (16 // 8 = 2 workers/rank).
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: 16)
    assert session_mod._default_compile_workers(discrete) == 2

    # Disjoint 16-core affinity under a shared 16-CPU cgroup cpu.max quota still
    # divides the shared quota across 8 ranks (16 // 8 = 2 workers/rank).
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: 128)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpu_quota", lambda: 16)
    assert session_mod._default_compile_workers(discrete) == 2


def test_available_host_memory_clamps_to_cgroup_v2_ancestor_limit(
    tmp_path, monkeypatch
):
    from b12x.preparation import session as session_mod

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       524288000 kB\nMemAvailable:   400000000 kB\n")
    cg_root = tmp_path / "cgroup"
    leaf = cg_root / "kubepods" / "pod1"
    leaf.mkdir(parents=True)
    (cg_root / "kubepods" / "memory.max").write_text(str(20 << 30))
    (cg_root / "kubepods" / "memory.current").write_text(str(4 << 30))
    (leaf / "memory.max").write_text("max")
    (leaf / "memory.current").write_text(str(2 << 30))
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/kubepods/pod1\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(f"29 24 0:26 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n")
    real_cgroup = session_mod._cgroup_v2_available_bytes
    assert real_cgroup(cgroups, mounts) == 16 << 30
    monkeypatch.setattr(
        session_mod,
        "_cgroup_v2_available_bytes",
        lambda: real_cgroup(cgroups, mounts),
    )
    assert session_mod._available_host_memory_bytes(meminfo) == 16 << 30


def test_cgroup_v2_maps_subtree_mount_root_and_tolerates_non_utf8_mounts(tmp_path):
    from b12x.preparation import session as session_mod

    # Mount with an escaped space (\040) and reclaimable inactive_file page cache.
    full_root = tmp_path / "full cg"
    tenant_dir = full_root / "tenant"
    (tenant_dir / "job").mkdir(parents=True)
    (tenant_dir / "memory.max").write_text(str(24 << 30))
    (tenant_dir / "memory.current").write_text(str(14 << 30))
    (tenant_dir / "memory.stat").write_text(
        f"anon {4 << 30}\ninactive_file {10 << 30}\n"
    )
    (tenant_dir / "job" / "memory.max").write_text("max")

    sub_root = tmp_path / "sub cg"
    job_dir = sub_root / "job"
    job_dir.mkdir(parents=True)
    (sub_root / "memory.max").write_text("max")
    (job_dir / "memory.max").write_text(str(16 << 30))
    (job_dir / "memory.current").write_text(str(10 << 30))
    (job_dir / "memory.stat").write_text(f"inactive_file {4 << 30}\n")

    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/tenant/job\n")
    full_esc = str(full_root).replace(" ", r"\040")
    sub_esc = str(sub_root).replace(" ", r"\040")
    mounts = tmp_path / "mountinfo"
    mounts.write_bytes(
        b"20 1 0:19 / /mnt/bad\xffname rw - tmpfs tmpfs rw\n"
        + f"28 24 0:26 / {full_esc} rw,nosuid - cgroup2 cgroup2 rw\n".encode()
        + f"29 24 0:26 /tenant {sub_esc} rw,nosuid - cgroup2 cgroup2 rw\n".encode()
    )
    # Full mount ancestor has 24 - (14 - 10) = 20 GiB; subtree leaf has 16 - (10 - 4) = 10 GiB.
    assert session_mod._cgroup_v2_available_bytes(cgroups, mounts) == 10 << 30
    # If leaf becomes unlimited, full mount ancestor's 20 GiB limit is still observed.
    (job_dir / "memory.max").write_text("max")
    assert session_mod._cgroup_v2_available_bytes(cgroups, mounts) == 20 << 30


def test_effective_cpu_count_clamps_to_cgroup_v2_cpu_max_quota(tmp_path, monkeypatch):
    from b12x.preparation import session as session_mod

    cg_root = tmp_path / "cgroup"
    leaf = cg_root / "kubepods" / "pod1"
    leaf.mkdir(parents=True)
    (cg_root / "kubepods" / "cpu.max").write_text("400000 100000\n")
    (leaf / "cpu.max").write_text("200000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/kubepods/pod1\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(f"29 24 0:26 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n")
    real_quota = session_mod._cgroup_v2_cpu_quota
    assert real_quota(cgroups, mounts) == 2
    monkeypatch.setattr(
        session_mod,
        "_cgroup_v2_cpu_quota",
        lambda: real_quota(cgroups, mounts),
    )
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)))
    else:
        monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert session_mod._effective_cpu_count() == 2
    # Fractional quota rounds up to at least 1 CPU.
    (leaf / "cpu.max").write_text("50000 100000\n")
    assert session_mod._effective_cpu_count() == 1
    # Unlimited leaf still respects the 4-CPU ancestor quota.
    (leaf / "cpu.max").write_text("max 100000\n")
    assert session_mod._effective_cpu_count() == 4


def test_cgroup_v2_private_namespace_root_uses_mount_point_quotas(tmp_path):
    from b12x.preparation import session as session_mod

    mount_root = tmp_path / "sys_fs_cgroup"
    mount_root.mkdir()
    (mount_root / "memory.max").write_text(str(12 << 30))
    (mount_root / "memory.current").write_text(str(2 << 30))
    (mount_root / "cpu.max").write_text("300000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/\n")
    mounts = tmp_path / "mountinfo"
    # Host-side subtree root (/kubepods/pod1) does not match namespace-relative 0::/.
    mounts.write_text(
        f"29 24 0:26 /kubepods/pod1 {mount_root} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert (
        session_mod._cgroup_v2_available_bytes(
            cgroups, mounts, private_ns_mount=mount_root
        )
        == 10 << 30
    )
    assert (
        session_mod._cgroup_v2_cpu_quota(cgroups, mounts, private_ns_mount=mount_root)
        == 3
    )


def test_cgroup_v2_ignores_nonexistent_path_on_unrelated_bind_mount(tmp_path):
    from b12x.preparation import session as session_mod

    unrelated = tmp_path / "mnt_kubepods"
    # Even a coincident relative directory on an unrelated bind mount is ignored.
    (unrelated / "user.slice" / "session-1").mkdir(parents=True)
    (unrelated / "memory.max").write_text(str(8 << 30))
    (unrelated / "memory.current").write_text(str(2 << 30))
    (unrelated / "cpu.max").write_text("100000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/user.slice/session-1\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(
        f"31 24 0:26 /kubepods {unrelated} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert session_mod._cgroup_v2_available_bytes(cgroups, mounts) is None
    assert session_mod._cgroup_v2_cpu_quota(cgroups, mounts) is None


def test_cgroup_v2_private_namespace_reads_container_mount_alongside_host_root(
    tmp_path,
):
    from b12x.preparation import session as session_mod

    host_root = tmp_path / "host_cgroup"
    host_root.mkdir()
    container_mount = tmp_path / "sys_fs_cgroup"
    container_mount.mkdir()
    (container_mount / "memory.max").write_text(str(16 << 30))
    (container_mount / "memory.current").write_text(str(4 << 30))
    (container_mount / "cpu.max").write_text("400000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(
        f"28 24 0:26 / {host_root} rw,nosuid - cgroup2 cgroup2 rw\n"
        f"29 24 0:26 /kubepods/pod1 {container_mount} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert (
        session_mod._cgroup_v2_available_bytes(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 12 << 30
    )
    assert (
        session_mod._cgroup_v2_cpu_quota(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 4
    )

    # Private-namespace child cgroup (/worker) still observes the container mount's
    # limits even when an extra host-root mount has a colliding /worker directory.
    (host_root / "worker").mkdir()
    # Give the unrelated host /worker stricter limits to prove it is excluded.
    (host_root / "worker" / "memory.max").write_text(str(1 << 30))
    (host_root / "worker" / "memory.current").write_text("0")
    (host_root / "worker" / "cpu.max").write_text("100000 100000\n")
    (host_root / "worker" / "cpuset.cpus.effective").write_text("0\n")
    (container_mount / "worker").mkdir()
    (container_mount / "worker" / "cpuset.cpus.effective").write_text("0-3,8-11\n")
    cgroups.write_text("0::/worker\n")
    assert (
        session_mod._cgroup_v2_available_bytes(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 12 << 30
    )
    assert (
        session_mod._cgroup_v2_cpu_quota(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 4
    )
    assert (
        session_mod._cgroup_v2_cpuset_count(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 8
    )


def test_spark_compiler_budget_preserves_explicit_overrides(monkeypatch):
    monkeypatch.setenv("B12X_COMPILE_WORKERS", "6")
    device = DetectedDevice(None, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))
    with PreparationSession(device=device, compile_workers=1) as engine:
        assert engine.compile_workers == 1
        engine.configure_compile_workers()
        assert engine.compile_workers == 6
        engine.configure_compile_workers(0)
        assert engine.compile_workers == 0
    with PreparationSession(device=device) as engine:
        assert engine.compile_workers == 6


@pytest.mark.parametrize("autotune", [False, True])
def test_selected_configs_replace_shared_scratch_and_preserve_handles(
    tmp_path, autotune
):
    closed = []
    tuning = contract(values=(2,))

    def item(name):
        plan = replace(
            declaration(tuning=tuning, shared=True),
            _memory_requirements=lambda config, device: MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="workspace",
                        shape=(config.width,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            ),
        )
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.value, close=lambda: closed.append(state.value)
            ),
        )

    first, alias, private = item("first"), item("alias"), request(name="private")
    private = replace(private, plan=replace(private.plan, query=Query(4)))
    handles = first.plan.handle, alias.plan.handle, private.plan.handle
    with session(tmp_path) as engine:
        engine.prepare((first, alias, private))
        private_payload = private.plan.prepared
        assert first.plan.prepared is alias.plan.prepared
        assert first.plan.scratch_specs()[0].shape == (2,)
        shared_payload = first.plan.prepared
        engine.prepare(
            (first, alias, private),
            autotune=autotune,
            selected_configs={first.plan: Config(2)},
        )
        assert first.plan.prepared is shared_payload
        assert first.plan.selection.source == "fixed"
        result = engine.prepare(
            (first, alias, private),
            autotune=autotune,
            selected_configs={alias.plan: Config(3)},
        )
        assert first.plan.prepared is alias.plan.prepared
        assert first.plan.scratch_specs()[0].shape == (3,)
        assert require_prepared(first.plan, "test.arithmetic").value == 9
        assert first.plan.selection.source == "override"
        assert first.plan.override is alias.plan.override is None
        assert private.plan.prepared is private_payload
        assert (first.plan.handle, alias.plan.handle, private.plan.handle) == handles
        assert result.benchmarked_candidates == 0
        assert closed == [6]
    assert closed == [6, 9]


def test_selected_child_config_rebuilds_composite_state(tmp_path):
    children = {count: replace(declaration(), query=Query(count)) for count in (1, 2)}
    composite = _CompositePlan(
        component_id="test.arithmetic",
        capacity_metadata={},
        variants=children,
        _assemble=lambda states, device: dict(states),
    )
    req = composite.request(
        name="composite",
        prepare_calls={
            count: lambda state: PreparedCall(run=lambda: state.value)
            for count in children
        },
    )
    handle = composite.handle
    with session(tmp_path) as engine:
        engine.prepare((req,))
        original = composite.prepared
        unchanged = children[2].prepared
        engine.prepare((req,), selected_configs={children[1]: Config(3)})
        assert composite.handle == handle
        assert composite.prepared is not original and original.closed
        assert composite.prepared.state[1].value == 9
        assert composite.prepared.state[2] is unchanged.state
        assert children[2].prepared is unchanged
        assert composite.prepared.variants[1] is children[1]


@pytest.mark.parametrize("invalid", ["invalid", "pinned", "unknown", "conflicting"])
def test_selected_configs_reject_invalid_choices_before_replacing_payloads(
    tmp_path, invalid
):
    first = request(name="first", pin=Config(2) if invalid == "pinned" else None)
    second = replace(first, name="second", plan=replace(first.plan))
    with session(tmp_path) as engine:
        engine.prepare((first, second))
        original = first.plan.prepared, second.plan.prepared
        choices = {first.plan: Config(-1 if invalid == "invalid" else 3)}
        if invalid == "unknown":
            choices = {declaration(): Config(3)}
        elif invalid == "conflicting":
            choices[second.plan] = Config(4)
        with pytest.raises(ValueError):
            engine.begin((first, second), selected_configs=choices)
        assert (first.plan.prepared, second.plan.prepared) == original
        assert not any(payload.closed for payload in original)
        assert engine._job is None


def declaration(*, tuning=None, pin=None, shared=False):
    """Build a minimal arithmetic plan for preparation state-machine tests."""
    tuning = contract(values=(2,)) if tuning is None else tuning
    return Plan(
        contract=tuning,
        query=Query(3),
        override=pin,
        shared=shared,
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            value=selection.config.width * 3
        ),
    )


def test_compiler_budget_changes_between_jobs_preserve_prepared_plans(tmp_path):
    with session(tmp_path) as engine:
        first = request(name="weights")
        engine.configure_compile_workers(16)
        engine.prepare((first,))
        prepared = first.plan.prepared
        engine.configure_compile_workers(4)
        job = engine.begin((request(name="state"),))
        with pytest.raises(RuntimeError, match="between jobs"):
            engine.configure_compile_workers(2)
        job.close()
        assert engine.compile_workers == 4
        assert first.plan.prepared is prepared
        assert require_prepared(first.plan, "test.arithmetic").value == 6


def request(
    *,
    name,
    tuning=None,
    pin=None,
    calls=None,
    close=None,
    benchmark=None,
    dependencies=(),
    collective=None,
    shared=False,
):
    calls = [] if calls is None else calls
    return declaration(tuning=tuning, pin=pin, shared=shared).request(
        name=name,
        prepare_call=lambda state: PreparedCall(
            run=lambda: calls.append(state.value), close=close
        ),
        benchmark_call=benchmark,
        dependencies=dependencies,
        collective=collective,
    )


def test_prepare_fills_plans_in_place_and_release_runs_closers(tmp_path):
    calls, closed = [], []
    a = request(name="a", calls=calls, close=lambda: closed.append("a"))
    b = request(name="b", calls=calls, close=lambda: closed.append("b"))
    engine = session(tmp_path)
    result = engine.prepare((a, b))
    assert calls == [6, 6]
    assert result.plans["a"] is a.plan
    assert require_prepared(a.plan, "test.arithmetic").value == 6
    assert a.plan.selection.source == "fixed"
    engine.freeze()
    engine.prepare((a, b))
    assert calls == [6, 6]
    engine.release(a.plan)
    assert closed == ["a"]
    assert a.plan.prepared is None
    with pytest.raises(RuntimeError, match="frozen"):
        require_prepared(a.plan, "test.arithmetic")
    engine.close()
    assert sorted(closed) == ["a", "b"]
    assert b.plan.prepared is None


def test_reprepared_plan_closes_in_reverse_acquisition_order(tmp_path):
    closed = []
    requests = tuple(
        request(name=name, close=lambda name=name: closed.append(name))
        for name in ("a", "b", "c")
    )
    with session(tmp_path) as engine:
        engine.prepare(requests)
        engine.release(requests[1].plan)
        assert closed == ["b"]
        engine.prepare(requests[:2])
        engine.prepare(requests)
    assert closed == ["b", "b", "c", "a"]
    assert all(item.plan.prepared is None for item in requests)


def test_job_bundle_memo_ends_at_completion_but_plan_programs_survive(tmp_path):
    import weakref
    from b12x._lib import compile_plan, program_cache

    built = []
    key = compile_plan.ProgramKey("cute", "7" * 64, "job-owned")

    @program_cache.program_cache
    def executable():
        return compile_plan.CompiledCuTeProgram(lambda: 23, key)

    @program_cache.program_cache(scope="preparation")
    def factory():
        built.append(1)
        return executable()

    def make(name):
        plan = replace(
            declaration(), _materialize=lambda *_: compile_plan.load_programs(factory())
        )
        return plan.request(
            name=name, prepare_call=lambda state: PreparedCall(run=state)
        )

    with session(tmp_path, autotune=False) as engine:
        requests = (make("a"), make("b"))
        job = engine.begin(requests)
        while not job.advance().done:
            pass
        assert not job._program_cache._caches
        assert built == [1]
        owner = weakref.ref(requests[0].plan.prepared.state)
        assert owner() is requests[1].plan.prepared.state
        engine.release_many((requests[0].plan,))
        assert requests[1].plan.prepared.state() == 23
        assert executable.cache_info().currsize == 1
        engine.release_many((requests[1].plan,))
        assert executable.cache_info().currsize == 0
        assert owner() is None
        engine.prepare((make("later"),))
        assert built == [1, 1]


def test_bulk_release_attempts_all_closers_and_reclaims_once(tmp_path, monkeypatch):
    closed, reclaimed = [], []

    def close(name):
        closed.append(name)
        if name == "a":
            raise RuntimeError("closer failed")

    with session(tmp_path) as engine:
        requests = tuple(
            request(name=name, close=lambda name=name: close(name))
            for name in ("a", "b")
        )
        engine.prepare(requests)
        reclaim = engine._reclaim_programs
        monkeypatch.setattr(
            engine, "_reclaim_programs", lambda: (reclaimed.append(1), reclaim())
        )
        with pytest.raises(RuntimeError, match="closer failed"):
            engine.release_many(item.plan for item in requests)
        assert closed == ["a", "b"]
        assert reclaimed == [1]
        assert all(item.plan.prepared is None for item in requests)
        engine.release_many(item.plan for item in requests)
        assert reclaimed == [1]


def test_closing_one_session_preserves_another_sessions_executable(tmp_path):
    from b12x._lib import compile_plan, program_cache

    @program_cache.program_cache
    def executable():
        return compile_plan.CompiledCuTeProgram(
            lambda: 41, compile_plan.ProgramKey("cute", "6" * 64)
        )

    def make(name):
        plan = replace(
            declaration(),
            _materialize=lambda *_: compile_plan.load_programs(executable()),
        )
        return plan.request(
            name=name, prepare_call=lambda state: PreparedCall(run=state)
        )

    with (
        session(tmp_path, autotune=False) as first,
        session(tmp_path, autotune=False) as second,
    ):
        a, b = make("a"), make("b")
        first.prepare((a,))
        second.prepare((b,))
        first.close()
        assert b.plan.prepared.state() == 41
        assert executable.cache_info().currsize == 1
        second.close()
        assert executable.cache_info().currsize == 0


@pytest.mark.parametrize("cancel", [False, True])
def test_job_factory_scope_clears_on_failure_or_early_close(tmp_path, cancel):
    from b12x._lib.program_cache import PreparationProgramCache, program_cache

    @program_cache(scope="preparation")
    def factory():
        return SimpleNamespace(value=3)

    def fail(state):
        raise RuntimeError("binding failed")

    plan = replace(declaration(), _materialize=lambda *_: factory())
    with session(tmp_path, autotune=False) as engine:
        job = engine.begin((plan.request(name="a", prepare_call=fail),))
        if cancel:
            with job._program_cache.activate():
                factory()
            job.close()
        else:
            with pytest.raises(RuntimeError, match="binding failed"):
                while not job.advance().done:
                    pass
        assert not job._program_cache._caches
        with PreparationProgramCache().activate():
            assert factory().value == 3


def test_plan_scoped_persistent_owners_reserve_independent_buffers(tmp_path):
    """Persistent allocations remain separate when their owner includes the plan."""
    buffers = {}

    def memory(config, device):
        return MemoryRequirements(
            persistent=(
                PersistentMemory(("scratch-owner", current_plan()), 16),
                PersistentMemory("shared-readonly", 8, 8),
            )
        )

    def materialize(selection, device):
        buffers[current_plan()] = bytearray(16)
        return SimpleNamespace(buffer=buffers[current_plan()])

    def make(name):
        plan = Plan(
            contract=contract(values=(2,)),
            query=Query(3),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=memory,
            _materialize=materialize,
        )
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.buffer.__setitem__(0, 1)
            ),
        )

    requests = (make("target"), make("draft"))
    with session(tmp_path) as engine:
        assert (
            engine.candidate_memory_envelope(requests).pending_persistent_nbytes == 32
        )
        job = engine.begin(requests)
        while True:
            progress = job.advance()
            with pytest.raises(RuntimeError):
                current_plan()
            if progress.done:
                break
        job.result()
        target = require_prepared(requests[0].plan, "test.arithmetic").buffer
        draft = require_prepared(requests[1].plan, "test.arithmetic").buffer
        target[0] = 9
        assert draft[0] == 1


def test_sticky_stop_before_enumeration_prepares_default_without_winner(tmp_path):
    """Stopped tuning installs defaults without enumerating optional candidates."""

    def no_optional(query, device, assignment):
        """Reject materialization if stopped tuning enumerates an optional choice."""
        raise AssertionError("stopped session enumerated an optional candidate")

    tuning = replace(contract(), materialize=no_optional)
    calls = []
    with session(tmp_path) as engine:
        engine.cancel_tuning()
        result = engine.prepare((request(name="a", tuning=tuning, calls=calls),))
        assert result.selections["a"].source == "default"
        result = engine.prepare((request(name="b", tuning=tuning, calls=calls),))
        assert result.selections["b"].source == "default"
        assert engine._cache.records == {}
    assert calls == [21, 21]


def test_cache_only_effective_singleton_and_explicit_pin_need_no_selection_record(
    tmp_path,
):
    """Cache-only mode permits fixed and explicit selections without cache records."""
    tuning = replace(
        contract(), equivalence_key=lambda query, device, config: {"same": True}
    )
    calls = []
    with session(tmp_path, cache_only=True) as engine:
        result = engine.prepare(
            (request(name="singleton", tuning=tuning, calls=calls),)
        )
        assert result.selections["singleton"].source == "fixed"
        result = engine.prepare(
            (request(name="pinned", tuning=contract(), pin=Config(9), calls=calls),)
        )
        assert result.selections["pinned"].source == "override"
        with pytest.raises(LookupError):
            engine.prepare((request(name="missing", tuning=contract()),))
    assert calls == [3, 27]


def test_collective_requires_explicit_matching_authorization(tmp_path):
    """Collective preparation resumes only after its exact key is authorized."""
    calls = []
    requirement = CollectiveRequirement("group/prime", (0, 1))
    req = request(name="collective", calls=calls, collective=requirement)
    with session(tmp_path) as engine:
        with pytest.raises(ValueError):
            engine.prepare((req,))
        job = engine.begin((req,))
        progress = job.advance()
        assert progress.ready_collectives == (requirement,)
        assert calls == []
        progress = job.advance(collective_key="wrong/group")
        assert progress.ready_collectives == (requirement,)
        assert calls == []
        progress = job.advance(collective_key=requirement.key)
        while not progress.done:
            progress = job.advance()
        assert calls == [6]
        job.result()


def test_collective_barrier_failure_closes_active_job(tmp_path):
    """Barrier callback failure clears the active job before propagation."""
    requirement = CollectiveRequirement("group/prime", (0, 1))

    def broken(key, ranks):
        """Simulate a collective backend failure after authorization."""
        raise OSError("store down")

    with session(tmp_path, collective_barrier=broken) as engine:
        job = engine.begin((request(name="collective", collective=requirement),))
        assert job.advance().ready_collectives == (requirement,)
        with pytest.raises(RuntimeError, match="collective barrier.*store down"):
            job.advance(collective_key=requirement.key)
        assert job._closed
        assert engine._job is None
        engine.begin(())


def test_collective_barrier_timeout_blocks_new_job_until_callback_returns(
    tmp_path,
    monkeypatch,
):
    """A timed-out callback holds the collective gate until it returns."""
    started, release = threading.Event(), threading.Event()
    requirement = CollectiveRequirement("group/prime", (0, 1))

    def stalled(key, ranks):
        """Block the embedder barrier until the test permits completion."""
        started.set()
        release.wait()

    monkeypatch.setenv("B12X_COLLECTIVE_BARRIER_TIMEOUT", "0.01")
    with session(tmp_path, collective_barrier=stalled) as engine:
        monkeypatch.setenv("B12X_COLLECTIVE_BARRIER_TIMEOUT", "120")
        job = engine.begin((request(name="collective", collective=requirement),))
        assert job.advance().ready_collectives == (requirement,)
        with pytest.raises(CollectiveBarrierTimeout) as error:
            job.advance(collective_key=requirement.key)
        assert "callback timed out" in str(error.value)
        assert "never entered" not in str(error.value)
        assert error.value.arrived is None
        assert error.value.timeout == 0.01
        assert "after 0.01s" in str(error.value)
        assert started.is_set() and job._closed and engine._job is None
        pending = engine._pending_collective_barrier
        with pytest.raises(RuntimeError, match="previous collective barrier"):
            engine.begin(())
        release.set()
        assert pending.wait(1)
        engine.begin(()).close()


def test_collective_barrier_start_failure_clears_pending_marker(tmp_path, monkeypatch):
    """Thread-start failure does not leave the session's collective gate set."""
    from b12x.preparation import session as session_module

    requirement = CollectiveRequirement("group/prime", (0, 1))

    def broken_start(self):
        """Fail the barrier thread before it can run its cleanup."""
        raise OSError("thread start failed")

    monkeypatch.setattr(session_module.threading.Thread, "start", broken_start)
    with session(tmp_path, collective_barrier=lambda key, ranks: None) as engine:
        job = engine.begin((request(name="collective", collective=requirement),))
        assert job.advance().ready_collectives == (requirement,)
        with pytest.raises(
            RuntimeError, match="collective barrier.*thread start failed"
        ):
            job.advance(collective_key=requirement.key)
        assert job._closed and engine._job is None
        assert engine._pending_collective_barrier is None
        engine.begin(())


@pytest.mark.parametrize("value", ("0", "-1", "inf", "nan", "abc"))
def test_collective_barrier_timeout_rejects_nonpositive_or_nonfinite_values(
    tmp_path,
    monkeypatch,
    value,
):
    """Only sessions enabling a barrier must validate its environment setting."""
    monkeypatch.setenv("B12X_COLLECTIVE_BARRIER_TIMEOUT", value)
    with session(tmp_path) as engine:
        engine.prepare((request(name="no-barrier"),))
    with pytest.raises(ValueError, match="finite positive"):
        session(tmp_path, collective_barrier=lambda key, ranks: None)


def test_preparation_import_ignores_unused_barrier_timeout():
    """An optional barrier setting cannot prevent unrelated library imports."""
    result = subprocess.run(
        [sys.executable, "-c", "import b12x.preparation"],
        env={**os.environ, "B12X_COLLECTIVE_BARRIER_TIMEOUT": "abc"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_new_obligation_fails_after_freeze(tmp_path):
    """Frozen sessions reject declarations that were not prepared beforehand."""
    with session(tmp_path) as engine:
        engine.prepare((request(name="ready"),))
        engine.freeze()
        with pytest.raises(KernelResolutionFrozenError):
            engine.prepare((request(name="not-ready"),))


def test_second_prepare_is_incremental_for_prepared_plans(tmp_path):
    calls = []
    a, b = request(name="a", calls=calls), request(name="b", calls=calls)
    with session(tmp_path) as engine:
        engine.prepare((a, b))
        first = a.plan.prepared
        c = request(name="c", calls=calls)
        engine.prepare((a, b, c))
        assert calls == [6, 6, 6]
        assert a.plan.prepared is first
        assert c.plan.prepared is not None


def test_failure_restores_and_closes_all_while_preserving_primary_error(tmp_path):
    restored = []

    def factory(state):
        def fail():
            raise ValueError("primary failure")

        def restore():
            restored.append("restore")
            raise RuntimeError("cleanup failure")

        return PreparedCall(
            run=fail, restore=restore, close=lambda: restored.append("close")
        )

    req = request(name="failed")
    req = replace(req, prepare_call=factory)
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match="primary failure"):
            engine.prepare((req,))
    assert restored == ["restore", "close"]
    assert req.plan.prepared is None


def test_persistent_memory_counts_shared_keys_once_and_rejects_conflicts():
    requirements = MemoryRequirements(
        persistent=(
            PersistentMemory("weights-side-state", 40, 10),
            PersistentMemory("weights-side-state", 40, 10),
        )
    )
    assert requirements.pending_persistent_nbytes == 30
    assert (
        MemoryRequirements(
            persistent=(PersistentMemory("state", 40, 40),)
        ).pending_persistent_nbytes
        == 0
    )
    with pytest.raises(ValueError):
        MemoryRequirements.sequential(
            (
                requirements,
                MemoryRequirements(
                    persistent=(PersistentMemory("weights-side-state", 40, 20),)
                ),
            )
        )


@pytest.mark.parametrize("sizes", [(257, 321), (321, 257)])
def test_sequential_scratch_covers_variants_with_equal_aligned_sizes(sizes):
    requirements = tuple(
        MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="workspace",
                    shape=(size,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            )
        )
        for size in sizes
    )
    combined = MemoryRequirements.sequential(requirements)
    assert combined.scratch_nbytes == 512
    assert sum(spec.nbytes for spec in combined.scratch) >= max(sizes)


def _deterministic_timer(monkeypatch, *, stop=None, batches=None):
    from b12x.preparation import _measurement

    def prepare(calls, **kwargs):
        if batches is not None:
            batches.append(tuple(call.output for call in calls))
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def measure(race, **kwargs):
        if stop is not None:
            stop()
        yield
        return _measurement.RaceMeasurements(
            tuple(abs(call.output - 6) + 1 for call in race.calls),
            0,
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", measure)


def test_complete_race_cached_restart_and_disabled_precedence(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    trial_closed, calls = [], []

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
            close=lambda: trial_closed.append(state.value),
        )

    with session(tmp_path) as engine:
        result = engine.prepare(
            (
                request(
                    name="first", tuning=contract(), calls=calls, benchmark=benchmark
                ),
            )
        )
        assert result.selections["first"].source == "tuned"
        assert result.selections["first"].config.width == 2
        assert result.benchmarked_candidates == 3
        assert sorted(trial_closed) == [3, 6, 12]
    with session(tmp_path) as engine:
        result = engine.prepare(
            (request(name="different-owner", tuning=contract(), calls=calls),)
        )
        assert result.selections["different-owner"].source == "cached"
    with session(tmp_path, autotune=False) as engine:
        result = engine.prepare(
            (request(name="heuristic", tuning=contract(), calls=calls),)
        )
        assert result.selections["heuristic"].source == "default"
        assert result.selections["heuristic"].config == Config(7)
        result = engine.prepare(
            (request(name="pin", tuning=contract(), pin=Config(9), calls=calls),)
        )
        assert result.selections["pin"].source == "override"
    assert calls == [6, 6, 21, 27]


@pytest.mark.parametrize("changed", ("rounds", "samples"))
def test_completed_choices_preserve_measurement_settings(
    tmp_path, monkeypatch, changed
):
    _deterministic_timer(monkeypatch)

    def req():
        return request(
            name="race",
            tuning=contract(),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

    settings = {"rounds": 3, "samples": 2}
    with session(tmp_path, **settings) as engine:
        assert engine.prepare((req(),)).selections["race"].source == "tuned"
    with session(tmp_path, **settings) as engine:
        assert engine.prepare((req(),)).selections["race"].source == "cached"
    settings[changed] += 1
    with session(tmp_path, **settings) as engine:
        result = engine.prepare((req(),))
        assert result.selections["race"].source == "tuned"
        assert result.benchmarked_candidates == 3
        assert result.restored_candidates == 0
    with session(tmp_path, **settings) as engine:
        assert engine.prepare((req(),)).selections["race"].source == "cached"


def test_race_batches_bound_residency_and_carry_the_champion(tmp_path, monkeypatch):
    batches, trial_closed = [], []
    _deterministic_timer(monkeypatch, batches=batches)

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
            close=lambda: trial_closed.append(state.value),
        )

    tuning = contract(values=(1, 2, 4, 8))
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(
            (request(name="batched", tuning=tuning, benchmark=benchmark),)
        )
        assert result.selections["batched"].config.width == 2
        assert result.benchmarked_candidates == 4
        assert result.coverage["batched"]["measured_count"] == 4
    assert batches == [(3, 6), (6, 12, 24)]
    assert sorted(trial_closed) == [3, 6, 12, 24]


def test_prefetched_candidates_are_materialized_before_race_timing(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    pending_loads = set()
    prefetched = []
    original_prefetch = PreparationJob._prefetch
    original_trial = PreparationJob._trial
    original_measure = PreparationJob._measure

    def prefetch(job, obligation, items):
        indices = [index for index, _ in items[: job.session.race_batch]]
        prefetched.extend(indices)
        pending_loads.update(indices)
        return original_prefetch(job, obligation, items)

    def trial(job, obligation, index, assignment, config):
        result = yield from original_trial(job, obligation, index, assignment, config)
        pending_loads.discard(index)
        return result

    def measure(job, trials, **kwargs):
        assert not pending_loads
        return (yield from original_measure(job, trials, **kwargs))

    monkeypatch.setattr(PreparationJob, "_prefetch", prefetch)
    monkeypatch.setattr(PreparationJob, "_trial", trial)
    monkeypatch.setattr(PreparationJob, "_measure", measure)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(
            (
                request(
                    name="batched",
                    tuning=contract(values=(1, 2, 4, 8)),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
            )
        )
    assert prefetched == [0, 1, 2, 3]
    assert result.benchmarked_candidates == 4
    assert result.selections["batched"].config.width == 2


def test_interrupted_race_restores_batches_and_retimes_the_champion(
    tmp_path, monkeypatch
):
    batches, attempted, compiled = [], [], []
    _deterministic_timer(monkeypatch, batches=batches)
    original_measure = PreparationJob._measure
    original_compile = PreparationJob._compile

    def interrupted(job, trials, **kwargs):
        if job._batch_index == 2:
            raise RuntimeError("interrupted batch")
        return (yield from original_measure(job, trials, **kwargs))

    def compile_candidate(job, obligation, config, **kwargs):
        compiled.append(config.width)
        return (yield from original_compile(job, obligation, config, **kwargs))

    def benchmark(state):
        attempted.append(state.value)
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    def requests():
        return (
            request(
                name="race",
                tuning=contract(values=(1, 2, 4, 8, 16)),
                benchmark=benchmark,
            ),
        )

    monkeypatch.setattr(PreparationJob, "_measure", interrupted)
    with session(tmp_path, race_batch=2) as engine:
        with pytest.raises(RuntimeError, match="interrupted batch"):
            engine.prepare(requests())
        assert not engine._cache.records
    assert batches == [(3, 6)]
    attempted.clear()
    batches.clear()
    monkeypatch.setattr(PreparationJob, "_measure", original_measure)
    monkeypatch.setattr(PreparationJob, "_compile", compile_candidate)
    from b12x.preparation import _measurement

    def changed_timings(race, **kwargs):
        yield
        return _measurement.RaceMeasurements(
            tuple(abs(call.output - 12) + 1 for call in race.calls), 0
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", changed_timings)
    snapshots = []
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(requests(), progress=snapshots.append)
        assert result.benchmarked_candidates == 3
        assert result.restored_candidates == 2
        assert result.coverage["race"]["measured_count"] == 5
        assert result.selections["race"].config.width == 4
        assert snapshots[-1].completed_candidates == snapshots[-1].total_candidates == 5
    assert batches == [(6, 12, 24), (12, 48)]
    assert attempted == [6, 12, 24, 48]
    assert 1 not in compiled


def test_completed_shard_restores_before_winner_consolidation(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)

    def requests():
        return tuple(
            replace(
                req := request(
                    name=f"race-{i}",
                    tuning=contract(values=(1, 2, 4, 8)),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
                plan=replace(req.plan, query=Query(i + 3)),
            )
            for i in range(2)
        )

    def advance_to_exchange(engine):
        engine.configure_tuning_shard(0, (0, 1))
        job = engine.begin(requests())
        snapshot = job.advance().ready_cache
        progress = job.advance(cache=(snapshot, snapshot))
        while not progress.ready_tuning:
            progress = job.advance()
        return job, progress

    with session(tmp_path) as engine:
        job, progress = advance_to_exchange(engine)
        contributions = progress.ready_tuning
        assert len(contributions) == 2
        assert not engine._cache.records
        job.close()

    monkeypatch.setattr(
        PreparationJob, "_trial", lambda *args: pytest.fail("completed shard retuned")
    )
    with session(tmp_path) as engine:
        job, progress = advance_to_exchange(engine)
        assert progress.ready_tuning == contributions
        assert progress.measured_candidates == 0
        assert progress.restored_candidates == 4
        progress = job.advance(tuning=contributions)
        while not progress.done:
            progress = job.advance()
        assert len(engine._cache.records) == 2
        assert job.result().restored_candidates == 4


@pytest.mark.parametrize("changed", ("query", "rounds", "samples", "shards"))
def test_race_checkpoint_identity_preserves_workload_and_measurement_contract(
    tmp_path, monkeypatch, changed
):
    _deterministic_timer(monkeypatch)
    measure = PreparationJob._measure

    def crash(job, trials, **kwargs):
        if job._batch_index == 2:
            raise RuntimeError("interrupted batch")
        return (yield from measure(job, trials, **kwargs))

    def req():
        return request(
            name="race",
            tuning=contract(values=(1, 2, 4, 8)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

    monkeypatch.setattr(PreparationJob, "_measure", crash)
    with session(tmp_path, race_batch=1) as engine:
        with pytest.raises(RuntimeError, match="interrupted batch"):
            engine.prepare((req(),))
    monkeypatch.setattr(PreparationJob, "_measure", measure)
    options = (
        {changed: getattr(engine, changed) + 1}
        if changed in ("rounds", "samples")
        else {}
    )
    with session(tmp_path, race_batch=1, **options) as engine:
        request_ = req()
        if changed == "query":
            request_ = replace(request_, plan=replace(request_.plan, query=Query(13)))
        if changed == "shards":
            engine.configure_tuning_shard(0, (0, 1))
            job = engine.begin((request_,))
            snapshot = job.advance().ready_cache
            progress = job.advance(cache=(snapshot, snapshot))
            while not progress.ready_tuning:
                progress = job.advance()
            assert progress.restored_candidates == 0
            job.close()
        else:
            assert engine.prepare((request_,)).restored_candidates == 0


def _cuda_error(monkeypatch, code=720):
    from cutlass.base_dsl import common

    # Construct the actual DSL exception without querying a CUDA context.
    monkeypatch.setattr(
        common,
        "_get_friendly_cuda_error_message",
        lambda code, name: (f"{name} ({code})", "", ""),
    )
    return common.DSLCudaRuntimeError(code, "test CUDA launch error")


def test_rejected_restored_champion_reconsiders_losers_and_retries_after_restart(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    measure = PreparationJob._measure
    error = _cuda_error(monkeypatch)
    attempted, rejected = [], set()

    def interrupt(job, trials, **kwargs):
        if job._batch_index == 2:
            raise RuntimeError("interrupted batch")
        return (yield from measure(job, trials, **kwargs))

    def benchmark(state):
        attempted.append(state.value)

        def run():
            if state.value in rejected:
                raise error
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    def req():
        return request(
            name="race", tuning=contract(values=(1, 2, 4, 8)), benchmark=benchmark
        )

    monkeypatch.setattr(PreparationJob, "_measure", interrupt)
    with session(tmp_path, race_batch=2) as engine:
        with pytest.raises(RuntimeError, match="interrupted batch"):
            engine.prepare((req(),))

    monkeypatch.setattr(PreparationJob, "_measure", measure)
    rejected.add(6)
    attempted.clear()
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((req(),))
        assert result.restored_candidates == 0
        assert result.benchmarked_candidates == 3
        assert result.rejected_candidates == 1
        assert result.coverage["race"]["measured_count"] == 3
        assert result.selections["race"].config.width == 1
        assert not engine._cache.records
    assert attempted == [6, 3, 6, 12, 24]

    rejected.clear()
    attempted.clear()
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((req(),))
        assert result.restored_candidates == 3
        assert result.benchmarked_candidates == 1
        assert result.rejected_candidates == 0
        assert result.coverage["race"]["measured_count"] == 4
        assert result.selections["race"].config.width == 2
        assert engine._cache.records
    assert attempted == [3, 6]


@pytest.mark.parametrize("rejected", ((3,), (12,), (3, 6)))
def test_unlaunchable_trials_release_scratch_and_race_survivors(
    tmp_path,
    monkeypatch,
    caplog,
    rejected,
):
    batches, events = [], []
    _deterministic_timer(monkeypatch, batches=batches)
    error = _cuda_error(monkeypatch)

    def benchmark(state):
        def run():
            events.append(("run", state.value))
            if state.value in rejected:
                raise error
            return state.value

        return PreparedCall(
            run=run,
            produce=lambda: None,
            restore=lambda: events.append(("restore", state.value)),
            close=lambda: events.append(("close", state.value)),
        )

    with session(tmp_path, race_batch=1) as engine:
        monkeypatch.setattr(engine, "_synchronize", lambda: events.append("sync"))
        result = engine.prepare(
            (request(name="race", tuning=contract(), benchmark=benchmark),)
        )
        survivors = {3, 6, 12} - set(rejected)
        assert result.selections["race"].config.width * 3 in survivors
        assert result.benchmarked_candidates == len(survivors)
        assert result.coverage["race"]["measured_count"] == len(survivors)
        assert all(set(batch) <= survivors for batch in batches)
        # The cache accepts only fully measured races.
        assert not engine._cache.records
    for value in rejected:
        start = events.index(("run", value))
        assert events[start + 1 : start + 4] == [
            "sync",
            ("restore", value),
            ("close", value),
        ]
        assert events.count(("close", value)) == 1
    assert caplog.text.count("Skipping race candidate") == len(rejected)


def test_all_trials_rejected_fail_without_installing_a_default(tmp_path, monkeypatch):
    error = _cuda_error(monkeypatch)
    closed, prepared = [], []

    def benchmark(state):
        def run():
            raise error

        return PreparedCall(run=run, close=lambda: closed.append(state.value))

    req = request(name="race", tuning=contract(), calls=prepared, benchmark=benchmark)
    with session(tmp_path) as engine:
        with pytest.raises(
            RuntimeError, match="no launchable candidates for race: all 3"
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None
        assert not engine._cache.records
    assert closed == [3, 6, 12]
    assert not prepared


@pytest.mark.parametrize(
    "failure", ("cuda", "text", "factory", "restore", "sync", "selected")
)
def test_candidate_recovery_keeps_other_failures_fatal(tmp_path, monkeypatch, failure):
    _deterministic_timer(monkeypatch)
    error = (
        _cuda_error(monkeypatch, 700 if failure == "cuda" else 720)
        if failure != "text"
        else RuntimeError("CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720)")
    )
    attempted = []

    def fail():
        raise error

    def cleanup_failure():
        raise RuntimeError("cleanup failed")

    def benchmark(state):
        attempted.append(state.value)
        if failure == "factory":
            fail()
        return PreparedCall(
            run=(lambda: state.value) if failure == "selected" else fail,
            restore=cleanup_failure if failure == "restore" else None,
        )

    req = request(name="race", tuning=contract(), benchmark=benchmark)
    if failure == "selected":
        req = replace(req, prepare_call=lambda state: PreparedCall(run=fail))
    with session(tmp_path) as engine:
        if failure == "sync":
            monkeypatch.setattr(engine, "_synchronize", cleanup_failure)
        with pytest.raises(
            RuntimeError,
            match="cleanup failed"
            if failure in {"restore", "sync"}
            else "failed to prepare",
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None
    assert attempted == ([3, 6, 12] if failure == "selected" else [3])


def test_rejected_shard_accepts_a_peer_winner_without_claiming_full_measurement(
    tmp_path,
    monkeypatch,
):
    from b12x.preparation import TuningRequirement

    error = _cuda_error(monkeypatch)

    def benchmark(state):
        def run():
            raise error

        return PreparedCall(run=run)

    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        req = request(name="race", tuning=contract(values=(1, 2)), benchmark=benchmark)
        job = engine.begin((req,))
        snapshot = job.advance().ready_cache
        progress = job.advance(cache=(snapshot, snapshot))
        while not progress.ready_tuning:
            progress = job.advance()
        (contribution,) = progress.ready_tuning
        assert contribution.assignment is None and contribution.rejected_count == 1
        winner = TuningRequirement(contribution.key, (0, 1), {"width": 2}, 1.0, 1, 1)
        progress = job.advance(tuning=(winner,))
        while not progress.done:
            progress = job.advance()
        result = job.result()
        assert req.plan.selection.config.width == 2
        assert result.coverage["race"]["measured_count"] == 1
        assert result.benchmarked_candidates == 0
        assert not engine._cache.records


@pytest.mark.parametrize("cached_ranks", ((), (0,), (1,), (0, 1)))
def test_two_ranks_agree_on_cached_choices_and_shard_remaining_races(
    tmp_path,
    monkeypatch,
    cached_ranks,
):
    _deterministic_timer(monkeypatch)
    tuning = contract(values=(1, 2, 4, 8))
    for rank in cached_ranks:
        with session(tmp_path / f"rank-{rank}") as engine:
            engine.prepare(
                (
                    request(
                        name="cached",
                        tuning=tuning,
                        benchmark=lambda state: PreparedCall(
                            run=lambda: state.value, produce=lambda: None
                        ),
                    ),
                )
            )
            # Simulate another completed race choosing a different winner.
            if rank == 1 and len(cached_ranks) == 2:
                key, record = next(iter(engine._cache.records.items()))
                engine._cache.save(
                    key,
                    assignment={"width": 4},
                    config={"width": 4},
                    coverage=record["coverage"],
                    programs=(),
                )
    engines = [session(tmp_path / f"rank-{rank}") for rank in range(2)]
    requests = []
    jobs = []
    for rank, engine in enumerate(engines):
        engine.configure_tuning_shard(rank, (0, 1))
        req = request(
            name="shared",
            tuning=tuning,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value,
                produce=lambda: None,
            ),
        )
        fresh = replace(
            req,
            name="fresh",
            dependencies=("shared",),
            plan=replace(req.plan, query=Query(5)),
        )
        requests.append((req, fresh))
        jobs.append(engine.begin((req, fresh)))

    authorizations = [None, None]
    caches = [None, None]
    progress = [None, None]
    for _ in range(100):
        progress = [
            job.advance(tuning=authorization, cache=cache)
            for job, authorization, cache in zip(
                jobs, authorizations, caches, strict=True
            )
        ]
        authorizations = [None, None]
        caches = [None, None]
        if any(state.ready_cache is not None for state in progress):
            snapshots = tuple(state.ready_cache for state in progress)
            assert all(snapshot is not None for snapshot in snapshots)
            caches = [snapshots, snapshots]
        contributions = [item for state in progress for item in state.ready_tuning]
        if contributions:
            assert len(contributions) == 2
            assert {item.candidate_index for item in contributions} == {0, 1}
            winner = min(
                contributions,
                key=lambda item: (item.latency_us, item.candidate_index),
            )
            authorizations = [winner, winner]
        if all(state.done for state in progress):
            break
    else:
        pytest.fail("distributed tuning did not complete")

    results = [job.result() for job in jobs]
    try:
        assert [result.benchmarked_candidates for result in results] == (
            [2, 2] if cached_ranks else [4, 4]
        )
        assert [result.selections["shared"].config.width for result in results] == [
            2,
            2,
        ]
        assert [result.selections["shared"].source for result in results] == (
            ["cached"] * 2 if cached_ranks else ["tuned"] * 2
        )
        assert all(result.selections["fresh"].source == "tuned" for result in results)
        assert [result.coverage["shared"]["measured_count"] for result in results] == [
            4,
            4,
        ]
        assert [req[0].plan.selection.config.width for req in requests] == [2, 2]
        # Saving the fresh choice must not restore a conflicting local winner.
        for engine in engines:
            result = engine.prepare((request(name="again", tuning=tuning),))
            assert result.selections["again"].config.width == 2
    finally:
        for engine in engines:
            engine.close()


def test_job_autotune_override_upgrades_live_default_and_reuses_winner(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    calls = []

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
        )

    with session(tmp_path) as engine:
        early = request(
            name="early",
            tuning=contract(),
            calls=calls,
            benchmark=benchmark,
        )
        result = engine.prepare((early,), autotune=False)
        assert result.selections["early"].source == "default"
        assert early.plan.selection.source == "default"

        result = engine.prepare((early,))
        assert result.selections["early"].source == "tuned"
        assert result.selections["early"].config.width == 2
        assert early.plan.selection.source == "tuned"

        result = engine.prepare((early,))
        assert result.selections["early"].source == "tuned"

    assert calls == [21, 6]


@pytest.mark.parametrize("effort", ["off", "default"])
@pytest.mark.parametrize("autotune", [True, False])
def test_candidate_memory_envelope_covers_eligible_configs(
    tmp_path, monkeypatch, effort, autotune
):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", effort)
    tuning = contract(default=1, values=(256, 512, 1024))
    plan = Plan(
        contract=tuning,
        query=Query(3),
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="candidate",
                    shape=(config.width,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            )
        ),
        _materialize=lambda selection, device: object(),
    )
    candidate = plan.request(
        name="candidate",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
    )

    with session(tmp_path, autotune=autotune) as engine:
        envelope = engine.candidate_memory_envelope((candidate,))

    assert envelope.scratch[0].shape == ((1,) if effort == "off" else (1024,))
    assert plan.scratch_specs()[0].shape == (1,)


def test_prepared_scratch_reuses_selection_and_preserves_live_residency(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        "b12x.preparation.device.detect_device",
        lambda device=None: DetectedDevice(None, None),
    )
    sized = []

    def memory(config, device):
        state = current_prepared_state()
        sized.append((current_plan(), state))
        return MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="workspace",
                    shape=(config.width,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            ),
            persistent=(
                PersistentMemory(
                    current_plan(),
                    16,
                    0 if state is None else state.resident,
                ),
            ),
        )

    plan = Plan(
        contract=contract(),
        query=Query(3),
        _compile_jobs=lambda config, device: (),
        _memory_requirements=memory,
        _materialize=lambda selection, device: SimpleNamespace(
            value=selection.config.width * 3,
            resident=8,
        ),
    )
    req = plan.request(
        name="workspace",
        prepare_call=lambda state: PreparedCall(run=lambda: state.value),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    assert plan.scratch_specs()[0].shape == (7,)
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        default_specs = plan.scratch_specs()
        assert default_specs[0].shape == (7,)
        engine.prepare((req,))
        selected_specs = plan.scratch_specs()
        assert selected_specs[0].shape == (2,)
        assert selected_specs is not default_specs
        assert sized[-1] == (plan, plan.prepared.state)
        assert plan.memory_requirements().pending_persistent_nbytes == 8
        plan.prepared.state.resident = 16
        assert plan.memory_requirements().pending_persistent_nbytes == 0
        count = len(sized)
        engine.freeze()
        with engine.capture():
            for _ in range(10):
                assert plan.scratch_specs() is selected_specs
        assert len(sized) == count
    assert plan.scratch_specs()[0].shape == (7,)
    assert plan.memory_requirements().pending_persistent_nbytes == 16
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        assert plan.scratch_specs()[0].shape == (7,)
        assert plan.scratch_specs() is not selected_specs


def test_composite_scratch_retains_all_exact_variants_without_replanning(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        "b12x.preparation.device.detect_device",
        lambda device=None: DetectedDevice(None, None),
    )
    sized = []
    counts = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 4096)

    def child(rows):
        def memory(config, device):
            sized.append(rows)
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="workspace",
                        shape=(rows * config.width,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            )

        return Plan(
            contract=contract(),
            query=Query(rows),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=memory,
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width * 3
            ),
        )

    children = {rows: child(rows) for rows in counts}
    plan = _CompositePlan(
        component_id="test.arithmetic",
        capacity_metadata={},
        variants=children,
        _assemble=lambda states, device: dict(states),
    )
    req = plan.request(
        name="workspace",
        prepare_calls={
            rows: lambda state: PreparedCall(run=lambda: state.value) for rows in counts
        },
        benchmark_calls={
            rows: lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            )
            for rows in counts
        },
    )
    assert plan.scratch_specs()[0].shape == (4096 * 7,)
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        assert plan.scratch_specs()[0].shape == (4096 * 7,)
        engine.prepare((req,))
        specs = plan.scratch_specs()
        assert specs[0].shape == (4096 * 2,)
        assert tuple(plan.prepared.state) == counts
        assert all(state.value == 6 for state in plan.prepared.state.values())
        count = len(sized)
        engine.freeze()
        with engine.capture():
            for _ in range(80):
                assert plan.scratch_specs() is specs
        assert len(sized) == count
    assert plan.scratch_specs()[0].shape == (4096 * 7,)


def test_failed_prepared_scratch_snapshot_preserves_previous_payload(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    closed = []

    def memory(config, device):
        state = current_prepared_state()
        if state is not None and state.value == 6:
            raise ValueError("selected workspace is invalid")
        return MemoryRequirements()

    plan = replace(declaration(tuning=contract()), _memory_requirements=memory)
    req = plan.request(
        name="workspace",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.value,
            close=lambda: closed.append(state.value),
        ),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        previous = plan.prepared
        with pytest.raises(ValueError, match="selected workspace is invalid"):
            engine.prepare((req,))
        assert plan.prepared is previous
        assert require_prepared(plan, "test.arithmetic").value == 21
        assert plan.scratch_specs() == ()
        assert closed == [6]
    assert closed == [6, 21]


def test_stop_mid_race_discards_partial_winner_and_restores_trials(
    tmp_path, monkeypatch
):
    calls, restored = [], []
    with session(tmp_path) as engine:
        _deterministic_timer(monkeypatch, stop=engine.cancel_tuning)

        def benchmark(state):
            return PreparedCall(
                run=lambda: state.value,
                produce=lambda: None,
                restore=lambda: restored.append(state.value),
            )

        result = engine.prepare(
            (
                request(
                    name="stopped", tuning=contract(), calls=calls, benchmark=benchmark
                ),
            )
        )
        assert result.selections["stopped"].source == "default"
        assert result.benchmarked_candidates == 0
        assert engine._cache.records == {}
    assert calls == [21]
    assert sorted(restored) == [3, 6, 12]


def test_equal_declarations_enumerate_their_candidates_once(tmp_path, monkeypatch):
    from b12x.preparation.tuning import TuningContract

    enumerated = []
    original = TuningContract.iterate

    def counting(self, configuration):
        enumerated.append(configuration.encoded_query)
        return original(self, configuration)

    monkeypatch.setattr(TuningContract, "iterate", counting)
    _deterministic_timer(monkeypatch)
    tuning = contract()

    def benchmark(state):
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    def duplicate(name, rows):
        plan = Plan(
            contract=tuning,
            query=Query(rows),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width
            ),
        )
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: None),
            benchmark_call=benchmark,
        )

    with session(tmp_path) as engine:
        result = engine.prepare(
            (
                duplicate("first", 3),
                duplicate("second", 3),
                duplicate("wider", 5),
            )
        )
    assert [query["rows"] for query in enumerated] == [3, 5]
    assert result.coverage["first"]["effective_count"] == 3
    assert result.coverage["second"]["effective_count"] == 3
    assert result.selections["second"].config == result.selections["first"].config


def test_duplicate_choice_dependency_order_still_prepares_both_plans(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    calls = []
    producer = request(name="producer", tuning=contract(), pin=Config(2))

    def benchmark(state):
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    a = request(
        name="a",
        tuning=contract(),
        calls=calls,
        benchmark=benchmark,
        dependencies=("producer",),
    )
    b = request(
        name="b",
        tuning=contract(),
        calls=calls,
        benchmark=benchmark,
        dependencies=("producer",),
    )
    with session(tmp_path) as engine:
        result = engine.prepare((b, a, producer))
        assert result.benchmarked_candidates == 3
        assert a.plan.prepared is not b.plan.prepared
    assert calls == [6, 6]


def test_shared_declarations_alias_one_prepared_state(tmp_path):
    calls, closed = [], []
    a = request(
        name="a", calls=calls, shared=True, close=lambda: closed.append("closed")
    )
    b = request(
        name="b", calls=calls, shared=True, close=lambda: closed.append("closed")
    )
    c = request(name="c", calls=calls, shared=True)
    with session(tmp_path) as engine:
        engine.prepare((a, b))
        assert calls == [6]
        assert a.plan.prepared is b.plan.prepared
        engine.prepare((c,))
        assert calls == [6]
        assert c.plan.prepared is a.plan.prepared
        engine.release(a.plan)
        assert a.plan.prepared is None
        assert b.plan.prepared is not None
        assert closed == []
        engine.release(b.plan)
        engine.release(c.plan)
        assert closed == ["closed"]
    with pytest.raises(ValueError, match="shared plan"):
        with session(tmp_path) as engine:
            engine.prepare(
                (request(name="d", shared=True, dependencies=("e",)), request(name="e"))
            )


def test_composite_prepares_children_and_assembles_their_states(tmp_path):
    assembled = []

    def child(width):
        return Plan(
            contract=contract(),
            query=Query(3),
            override=Config(width),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width * 3
            ),
        )

    children = {1: child(1), 2: child(2)}
    root = _CompositePlan(
        component_id="test.arithmetic",
        capacity_metadata={},
        variants=children,
        _assemble=lambda states, device: assembled.append(dict(states))
        or SimpleNamespace(states=dict(states)),
    )
    calls = []
    req = root.request(
        name="root",
        prepare_calls={
            count: (lambda state: PreparedCall(run=lambda: calls.append(state.value)))
            for count in (1, 2)
        },
    )
    with session(tmp_path) as engine:
        result = engine.prepare((req,))
        assert result.plans["root"] is root
        assert sorted(calls) == [3, 6]
        state = require_prepared(root, "test.arithmetic")
        assert state.states == {
            1: children[1].prepared.state,
            2: children[2].prepared.state,
        }
        assert root.prepared.variants[2] is children[2]
        assert root.token_counts == (1, 2)
        engine.prepare((req,))
        assert len(assembled) == 1
        engine.release(root)
        assert root.prepared is None and children[1].prepared is None


def test_plan_handles_are_stable_and_resolve_only_live_plans():
    req = request(name="handle")
    handle = req.plan.handle
    assert plan_from_handle(handle) is req.plan
    with pytest.raises(RuntimeError):
        plan_from_handle(handle + 1_000_000)
    del req
    gc.collect()
    with pytest.raises(RuntimeError):
        plan_from_handle(handle)


def test_unprepared_plan_materializes_its_default_with_a_warning_before_freeze_only(
    tmp_path,
    caplog,
):
    from b12x.preparation.session import _warn_unprepared_declaration

    _warn_unprepared_declaration.cache_clear()
    calls = []
    req = request(name="lazy", calls=calls)
    with caplog.at_level("WARNING", logger="b12x"):
        state = require_prepared(req.plan, "test.arithmetic")
    assert state.value == 21
    assert req.plan.selection.source == "default"
    assert calls == []
    messages = [
        r.getMessage()
        for r in caplog.records
        if "not prepared before its first use" in r.getMessage()
    ]
    assert len(messages) == 1 and "test.arithmetic" in messages[0]
    with pytest.raises(ValueError, match="belongs to"):
        require_prepared(req.plan, "test.other")
    other = request(name="later")
    with session(tmp_path) as engine:
        engine.prepare((request(name="ready"),))
        engine.freeze()
        with pytest.raises(RuntimeError, match="frozen"):
            require_prepared(other.plan, "test.arithmetic")


@pytest.mark.parametrize("prime", [True, False])
def test_priming_closures_release_transients_and_restore_before_readiness(
    tmp_path, prime
):
    import weakref

    class Temporary:
        pass

    references, lifetime = [], []

    def factory(state):
        source = Temporary()
        references.append(weakref.ref(source))

        def run():
            assert source is not None
            output = Temporary()
            references.append(weakref.ref(output))
            return output

        return PreparedCall(
            run=run,
            restore=lambda: lifetime.append("restored"),
            close=lambda: lifetime.append("resources closed"),
        )

    req = replace(request(name="temporary"), prepare_call=factory)
    with session(tmp_path, prime=prime) as engine:
        engine.prepare((req,))
        gc.collect()
        assert lifetime == ["restored"]
        assert len(references) == (2 if prime else 1)
        assert all(reference() is None for reference in references)
    assert lifetime == ["restored", "resources closed"]


@pytest.mark.parametrize("autotune", [True, False])
@pytest.mark.parametrize("prime", [True, False])
def test_selected_plan_priming_preserves_binding_and_resource_lifecycle(
    tmp_path, autotune, prime
):
    events = []
    owner = object()

    def materialize(selection, device):
        events.append("materialize")
        return SimpleNamespace(value=selection.config.width)

    def bind(state):
        events.append("bind")
        assert state.value == 2
        if not prime:
            assert engine._job._phase == "materializing"
        return PreparedCall(
            reset=lambda: events.append("reset"),
            produce=lambda: events.append("produce"),
            run=lambda: events.append("run"),
            restore=lambda: events.append("restore"),
            owners=(owner,),
            close=lambda: events.append("close"),
        )

    plan = replace(
        declaration(tuning=contract(default=2, values=(2,))), _materialize=materialize
    )
    req = plan.request(name="resources", prepare_call=bind)
    with session(tmp_path, autotune=autotune, prime=prime) as engine:
        engine.prepare((req,))
        assert events == ["materialize", "bind"] + (
            ["reset", "produce", "run"] if prime else []
        ) + ["restore"]
        assert plan.prepared.owners == (owner,)
        assert require_prepared(plan, "test.arithmetic").value == 2
        engine.prepare((req,))
        assert events.count("bind") == 1
    assert events[-1] == "close" and events.count("close") == 1


def test_skipping_selected_priming_preserves_candidate_execution_and_cached_restart(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    candidates, selected = [], []

    def benchmark(state):
        def run():
            candidates.append(state.value)
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    for cache_only in (False, True):
        req = request(
            name="winner", tuning=contract(), calls=selected, benchmark=benchmark
        )
        with session(tmp_path, prime=False, cache_only=cache_only) as engine:
            result = engine.prepare((req,))
            assert result.selections["winner"].source == (
                "cached" if cache_only else "tuned"
            )
            assert require_prepared(req.plan, "test.arithmetic").value == 6
        assert selected == []
        assert sorted(candidates) == [3, 6, 12]


def test_skipping_priming_preserves_program_checks_and_failure_cleanup(tmp_path):
    from b12x._lib.compile_plan import ProgramKey, record_program

    events = []
    declared = ProgramKey("cute", "0" * 64, "expand")

    def bind_scales(state):
        record_program(declared)
        return PreparedCall(run=lambda: state.value)

    def bind(state):
        record_program(declared)
        record_program(ProgramKey("cute", "b" * 64, "expand"))
        record_program(ProgramKey("cute", "a" * 64, "expand"))
        return PreparedCall(
            run=lambda: pytest.fail("selected call must not prime"),
            restore=lambda: events.append("restore"),
            close=lambda: events.append("close"),
        )

    scales = declaration(pin=Config(2)).request(name="scales", prepare_call=bind_scales)
    req = declaration().request(
        name="experts", prepare_call=bind, dependencies=("scales",)
    )
    with session(tmp_path, prime=False) as engine:
        engine.prepare((scales,), autotune=False)
        with pytest.raises(
            RuntimeError, match="preparation used undeclared programs for experts"
        ) as error:
            engine.prepare((scales, req))
        message = str(error.value)
        assert declared.key not in message
        assert message.index(f"cute:expand ({'a' * 64})") < message.index(
            f"cute:expand ({'b' * 64})"
        )
        assert req.plan.prepared is None
        assert events == ["restore", "close"]
    assert events == ["restore", "close"]


def test_prepared_resources_remain_mutable_after_inference_mode_priming(tmp_path):
    observed = {}

    def materialize(selection, device):
        observed["materialize_inference"] = torch.is_inference_mode_enabled()
        return SimpleNamespace(buffer=torch.zeros(1))

    def factory(state):
        observed["factory_inference"] = torch.is_inference_mode_enabled()
        observed["buffer"] = state.buffer

        def produce():
            observed["prime_inference"] = torch.is_inference_mode_enabled()
            state.buffer.fill_(1)

        return PreparedCall(
            run=lambda: state.buffer.add_(1),
            produce=produce,
            owners=(state.buffer,),
        )

    plan = Plan(
        contract=contract(values=(2,)),
        query=Query(3),
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )
    prepared = plan.request(
        name="inference-profile",
        prepare_call=factory,
    )

    with session(tmp_path) as engine, torch.inference_mode():
        engine.prepare((prepared,))
        assert observed["buffer"].item() == 2

    assert observed == {
        "materialize_inference": False,
        "factory_inference": False,
        "buffer": observed["buffer"],
        "prime_inference": True,
    }
    assert not observed["buffer"].is_inference()
    observed["buffer"].add_(1)
    assert observed["buffer"].item() == 3


@pytest.mark.parametrize("prime", [True, False])
def test_frozen_reuse_primes_independent_benchmark_trial(tmp_path, prime):
    production, trials, closed = [], [], []

    def benchmark(state):
        token = object()
        return PreparedCall(
            run=lambda: trials.append((token, state.value)),
            close=lambda: closed.append(token),
        )

    req = replace(
        request(name="retained", calls=production, benchmark=benchmark),
        retain_benchmark_call=True,
    )
    with session(tmp_path, prime=prime) as engine:
        with engine.prepare((req,)) as first:
            first.benchmark_calls["retained"].invoke()
        assert len(closed) == 1
        engine.freeze()
        with engine.prepare((req,)) as second:
            second.benchmark_calls["retained"].invoke()
            assert production == ([6] if prime else [])
            assert [value for _, value in trials] == [6, 6, 6, 6]
            assert trials[0][0] is not trials[2][0]
            assert len(closed) == 1
        assert len(closed) == 2


def test_frozen_reuse_rejects_changed_declared_device(tmp_path):
    req = request(name="device")
    with session(tmp_path) as engine:
        engine.prepare((req,))
        engine.freeze()
        changed = replace(req, plan=replace(req.plan, _device="cuda:1"))
        with pytest.raises(KernelResolutionFrozenError):
            engine.prepare((changed,))


def test_plan_state_omits_the_prepared_payload(tmp_path):
    """Compiler caches serialize closed-over plans; only the declaration travels."""
    req = request(name="pickled")
    plan = req.plan
    prepared_session = session(tmp_path, autotune=False)
    prepared_session.prepare((req,))
    assert plan.prepared is not None
    state = plan.__getstate__()
    assert state["_prepared"] is None
    copy = object.__new__(type(plan))
    copy.__setstate__(state)
    assert copy.prepared is None
    assert copy.handle == plan.handle
    assert copy.query == plan.query
    assert plan_from_handle(plan.handle) is plan
    assert plan.prepared is not None
    prepared_session.close()


def test_prepare_default_primes_with_the_request_call_and_refuses_after_freeze_or_under_capture(
    tmp_path,
    monkeypatch,
):
    import torch

    from b12x.preparation import prepare_default
    from b12x.preparation import session as session_module

    monkeypatch.setitem(
        session_module._LAZY_SESSIONS, None, session(tmp_path, autotune=False)
    )
    calls = []
    req = request(name="on-demand", tuning=contract(values=(1, 2, 4)), calls=calls)
    prepared = prepare_default(req)
    assert prepared is req.plan.prepared and prepared is not None
    assert calls == [prepared.selection.config.width * 3]
    assert req.plan.selection.source == "default"
    with kernel_resolution_guard("frozen"), pytest.raises(RuntimeError, match="frozen"):
        prepare_default(request(name="late"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="under CUDA graph capture"):
        prepare_default(request(name="captured"))


def test_gpu_steps_share_a_bounded_advance_without_changing_order(
    tmp_path, monkeypatch
):
    from b12x.preparation import session as implementation
    from b12x.preparation.types import PreparationResult

    clock = [implementation.time.monotonic()]
    monkeypatch.setattr(implementation.time, "monotonic", lambda: clock[0])
    seen = []

    def steps():
        for index in range(10):
            seen.append(index)
            clock[0] += 0.03
            yield "gpu"
        return PreparationResult(plans={})

    with session(tmp_path) as engine:
        job = engine.begin(())
        job._steps = steps()
        assert not job.advance().done
        assert seen == list(range(4))
        assert not job.advance().done
        assert seen == list(range(8))
        assert job.advance().done
        assert seen == list(range(10))
        job.result()


def test_tuning_contribution_preserves_rejected_candidate_count():
    from b12x.preparation import TuningRequirement

    winner = TuningRequirement("query", (0, 1), {"width": 2}, 1.0, 0)
    empty = TuningRequirement("query", (0, 1), None, None, None, rejected_count=2)
    consolidated = replace(winner, rejected_count=empty.rejected_count + 1)
    assert winner.rejected_count == 0
    assert consolidated.rejected_count == 3
    assert consolidated.assignment == winner.assignment
    assert consolidated.latency_us == winner.latency_us
    assert consolidated.candidate_index == winner.candidate_index


@pytest.mark.parametrize("count", (-1, True, 1.5, "2"))
def test_tuning_contribution_rejects_invalid_rejection_counts(count):
    from b12x.preparation import TuningRequirement

    with pytest.raises(ValueError, match="rejected candidate count"):
        TuningRequirement("query", (0, 1), None, None, None, rejected_count=count)


@pytest.mark.parametrize("boundary", ("compile", "collective", "tuning", "cache"))
def test_batched_gpu_steps_stop_before_unready_work(tmp_path, boundary):
    from b12x.preparation.types import (
        PreparationResult,
        TuningCacheRequirement,
        TuningRequirement,
    )

    seen = []
    collective = CollectiveRequirement("ready/collective", (0, 1))
    tuning = TuningRequirement("ready/tuning", (0, 1), {"width": 2}, 1.0, 0)
    cache = TuningCacheRequirement((0, 1), {}, {})
    signals = {
        "compile": "compile",
        "collective": collective,
        "tuning": tuning,
        "cache": cache,
    }

    def steps():
        for index in range(2):
            seen.append(index)
            yield "gpu"
        authorization = yield signals[boundary]
        seen.append(authorization)
        yield "gpu"
        return PreparationResult(plans={})

    with session(tmp_path) as engine:
        job = engine.begin(())
        job._steps = steps()
        progress = job.advance()
        assert seen == [0, 1]
        assert not progress.done
        if boundary == "collective":
            assert progress.ready_collectives == (collective,)
            assert job.advance().ready_collectives == (collective,)
            assert seen == [0, 1]
            progress = job.advance(collective_key=collective.key)
        elif boundary == "tuning":
            assert progress.ready_tuning == (tuning,)
            assert job.advance().ready_tuning == (tuning,)
            assert seen == [0, 1]
            progress = job.advance(tuning=tuning)
        elif boundary == "cache":
            assert progress.ready_cache == cache
            assert job.advance().ready_cache == cache
            assert seen == [0, 1]
            progress = job.advance(cache=(cache, cache))
        else:
            assert progress.pending_compilation
            progress = job.advance()
        assert progress.done
        expected = (
            tuning
            if boundary == "tuning"
            else (cache, cache)
            if boundary == "cache"
            else None
        )
        assert seen == [0, 1, expected]
        job.result()


def test_cancelled_cache_agreement_continues_with_required_defaults(tmp_path):
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        req = request(name="cancelled-cache", tuning=contract())
        job = engine.begin((req,))
        assert job.advance().ready_cache is not None
        engine.cancel_tuning()
        progress = job.advance(cache=())
        while not progress.done:
            progress = job.advance()
        assert req.plan.selection.source == "default"
        assert req.plan.selection.config.width == 7
        assert engine._cache.records == {}
        job.result()


def test_closed_trials_release_storage_before_the_next_batch(tmp_path, monkeypatch):
    import weakref
    from b12x.preparation import _measurement

    class TrialStorage:
        pass

    references, alive, allocation_peaks = [], [], []
    _deterministic_timer(monkeypatch)
    prepare = _measurement.prepare_race_steps

    def observe(calls, **kwargs):
        alive.append(sum(reference() is not None for reference in references))
        return (yield from prepare(calls, **kwargs))

    def benchmark(state):
        storage = TrialStorage()
        references.append(weakref.ref(storage))
        allocation_peaks.append(
            sum(reference() is not None for reference in references)
        )

        def run():
            _ = storage
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    monkeypatch.setattr(_measurement, "prepare_race_steps", observe)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(
            (
                request(
                    name="trial-lifetime",
                    tuning=contract(values=(1, 2, 4, 8, 16, 32)),
                    benchmark=benchmark,
                ),
            )
        )
        assert result.benchmarked_candidates == 6
        assert result.selections["trial-lifetime"].config.width == 2
        assert alive == [2, 3, 3]
        assert allocation_peaks == [1, 2, 2, 3, 2, 3]
        assert all(reference() is None for reference in references)


@pytest.mark.parametrize("shared", [False, True])
def test_fifty_layer_bindings_are_one_preparation_request(
    tmp_path, monkeypatch, shared
):
    from b12x.preparation.tuning import TuningContract

    _deterministic_timer(monkeypatch)
    configured, compiled, primed, closed = [], [], [], []
    configure = TuningContract.configure

    def count_configuration(self, query, **kwargs):
        configured.append(query)
        return configure(self, query, **kwargs)

    monkeypatch.setattr(TuningContract, "configure", count_configuration)
    weights = [index + 1 for index in range(50)]

    def make(index):
        def compile_jobs(config, device):
            compiled.append(config.width)
            return ()

        plan = Plan(
            contract=contract(),
            query=Query(3),
            shared=shared,
            _compile_jobs=compile_jobs,
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=3 * selection.config.width
            ),
        )
        return plan.request(
            name=f"layer.{index}",
            prepare_call=lambda state: PreparedCall(
                run=lambda: primed.append((index, state.value * weights[index])),
                close=lambda: closed.append(index),
            ),
            benchmark_call=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

    requests = tuple(make(index) for index in range(50))
    progress = []
    with session(tmp_path) as engine:
        result = engine.prepare(requests, progress=progress.append)
        assert len(configured) == 1
        assert sorted(compiled) == [1, 2, 4, 7]
        assert result.benchmarked_candidates == 3 and result.cache_hits == 0
        assert progress[-1].completed_requests == progress[-1].total_requests == 1
        assert len(result.plans) == 50
        assert len(primed) == (1 if shared else 50)
        assert len({id(item.plan.prepared) for item in requests}) == (
            1 if shared else 50
        )
        for index, item in enumerate(requests):
            assert require_prepared(item.plan, "test.arithmetic").value * weights[
                index
            ] == 6 * (index + 1)
        weights[27] = -3
        assert (
            require_prepared(requests[27].plan, "test.arithmetic").value * weights[27]
            == -18
        )
        engine.release(requests[0].plan)
        extra = make(0)
        if shared:
            engine.prepare((extra,))
            assert extra.plan.prepared is requests[1].plan.prepared
            assert len(primed) == 1 and closed == []
        engine.freeze()
        ready = tuple(item for item in requests if item.plan.prepared is not None)
        engine.prepare(ready, progress=progress.append)
        assert progress[-1].total_requests == progress[-1].completed_requests == 1
    assert len(closed) == (1 if shared else 50)


@pytest.mark.parametrize("prime", [True, False])
def test_coalesced_collectives_authorize_each_resource_binding(tmp_path, prime):
    calls, authorizations, progress = [], [], []
    requests = tuple(
        request(
            name=name,
            calls=calls,
            collective=CollectiveRequirement(name, (0, 1)),
        )
        for name in ("first-channel", "second-channel")
    )

    def coordinate(state):
        if not state.ready_collectives:
            return None
        key = state.ready_collectives[0].key
        authorizations.append(key)
        return key

    with session(tmp_path, prime=prime) as engine:
        engine.prepare(requests, coordinator=coordinate, progress=progress.append)
        assert calls == ([6, 6] if prime else [])
        assert authorizations == ["first-channel", "second-channel"]
        assert progress[-1].completed_requests == progress[-1].total_requests == 1
        assert requests[0].plan.prepared is not requests[1].plan.prepared


@pytest.mark.parametrize("dependent", (False, True))
def test_sharded_races_exchange_after_independent_work_and_release_trials(
    tmp_path,
    monkeypatch,
    dependent,
):
    _deterministic_timer(monkeypatch)
    closed = []
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        requests = []
        for i in range(2):
            req = request(
                name=f"query-{i}",
                tuning=contract(values=(1, 2, 4, 8)),
                dependencies=("query-0",) if dependent and i else (),
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value,
                    produce=lambda: None,
                    close=lambda: closed.append(state.value),
                ),
            )
            req = replace(req, plan=replace(req.plan, query=Query(i + 3)))
            requests.append(req)
        job = engine.begin(requests)
        snapshot = job.advance().ready_cache
        job.advance(cache=(snapshot, snapshot))
        exchanges = []
        tuning = None
        for _ in range(100):
            progress = job.advance(tuning=tuning)
            tuning = None
            if progress.ready_tuning:
                exchanges.append(len(progress.ready_tuning))
                assert len(closed) == sum(exchanges) * 2
                assert requests[1].plan.prepared is None
                tuning = progress.ready_tuning
            if progress.done:
                break
        else:
            pytest.fail("sharded job did not finish")
        assert exchanges == ([1, 1] if dependent else [2])
        assert progress.total_candidates == progress.measured_candidates == 4
        assert progress.global_candidate_count == 4
        assert progress.candidate_count == 2
        assert all(req.plan.selection.source == "tuned" for req in requests)
        job.result()


def test_cancelled_pending_races_prepare_defaults_without_caching(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        requests = tuple(
            replace(
                req := request(
                    name=f"query-{i}",
                    tuning=contract(),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value,
                        produce=lambda: None,
                    ),
                ),
                plan=replace(req.plan, query=Query(i + 3)),
            )
            for i in range(2)
        )
        job = engine.begin(requests)
        snapshot = job.advance().ready_cache
        job.advance(cache=(snapshot, snapshot))
        for _ in range(100):
            progress = job.advance()
            if progress.ready_tuning:
                break
        assert len(progress.ready_tuning) == 2
        keys = [item.key for item in progress.ready_tuning]
        with pytest.raises(ValueError, match="consolidation"):
            job.advance(tuning=(progress.ready_tuning[0],))
        assert all(req.plan.prepared is None for req in requests)
        engine.cancel_tuning()
        progress = job.advance(tuning=())
        while not progress.done:
            progress = job.advance()
        assert all(req.plan.selection.source == "default" for req in requests)
        assert all(engine._cache.get(key) is None for key in keys)
        job.result()


def test_fixed_collective_without_dependents_does_not_split_race_results(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        races = []
        for i in range(2):
            req = request(
                name=f"race-{i}",
                tuning=contract(),
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value,
                    produce=lambda: None,
                ),
            )
            races.append(replace(req, plan=replace(req.plan, query=Query(i + 3))))
        collective = request(
            name="comm", collective=CollectiveRequirement("comm", (0, 1))
        )
        collective = replace(collective, plan=replace(collective.plan, query=Query(99)))
        job = engine.begin((races[0], collective, races[1]))
        snapshot = job.advance().ready_cache
        job.advance(cache=(snapshot, snapshot))
        tuning = key = None
        boundaries = []
        for _ in range(100):
            progress = job.advance(tuning=tuning, collective_key=key)
            tuning = key = None
            if progress.ready_tuning:
                boundaries.append(("tuning", len(progress.ready_tuning)))
                tuning = progress.ready_tuning
            if progress.ready_collectives:
                boundaries.append(("collective", 1))
                key = progress.ready_collectives[0].key
            if progress.done:
                break
        assert progress.done
        assert boundaries == [("tuning", 2), ("collective", 1)]
        job.result()


def test_candidate_progress_counts_races_and_excludes_fixed_or_cached_choices(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)

    def requests():
        return (
            request(
                name="race",
                tuning=contract(values=(1, 2, 4, 8, 16)),
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
            ),
            request(name="fixed", tuning=contract(values=(1,))),
        )

    for expected in (5, 0):
        snapshots = []
        with session(tmp_path, race_batch=2) as engine:
            result = engine.prepare(requests(), progress=snapshots.append)
        assert snapshots[-1].total_candidates == expected
        assert snapshots[-1].measured_candidates == expected
        assert result.benchmarked_candidates == expected
        assert all(
            p.measured_candidates <= p.total_candidates
            for p in snapshots
            if p.total_candidates is not None
        )


def test_first_use_warnings_group_equal_declarations_without_hiding_other_shapes(
    caplog,
):
    from b12x.preparation.session import _LAZY_SESSIONS, _warn_unprepared_declaration

    _warn_unprepared_declaration.cache_clear()
    plans = [declaration(shared=True) for _ in range(20)]
    plans.append(replace(declaration(shared=True), query=Query(5)))
    try:
        with caplog.at_level("DEBUG", logger="b12x.preparation"):
            states = [require_prepared(plan, "test.arithmetic") for plan in plans]
        assert all(state is states[0] for state in states[:20])
        assert states[-1] is not states[0]
        assert all(plan.prepared is not None for plan in plans)
        messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(messages) == 2
        assert "rows=3" in messages[0] and "rows=5" in messages[1]
        details = [
            r.getMessage()
            for r in caplog.records
            if "unprepared plan Query#" in r.getMessage()
        ]
        assert len(details) == 21
    finally:
        # Lazy sessions are keyed by device ordinal: None without CUDA, else the GPU.
        from b12x.preparation.device import detect_device

        session = _LAZY_SESSIONS[detect_device(None).ordinal]
        for plan in plans:
            session.release(plan)
        _warn_unprepared_declaration.cache_clear()


def test_progress_counts_prepared_selection_sources_once_per_shared_group(tmp_path):
    fixed = request(name="fixed", shared=True)
    alias = request(name="alias", shared=True)
    pinned = replace(request(name="pinned"), plan=declaration(pin=Config(9)))

    def finish(engine, requests):
        job = engine.begin(requests)
        try:
            while True:
                progress = job.advance()
                if progress.done:
                    break
            assert (
                sum(dict(progress.selection_counts).values())
                == progress.completed_requests
            )
            job.result().close()
            return dict(progress.selection_counts)
        finally:
            job.close()

    with session(tmp_path) as engine:
        assert finish(engine, (fixed, alias, pinned)) == {"fixed": 1, "override": 1}
        engine.cancel_tuning()
        default = replace(
            request(name="default"), plan=replace(declaration(), query=Query(5))
        )
        assert finish(engine, (fixed, default)) == {"fixed": 1, "default": 1}
        engine.freeze()
        assert finish(engine, (fixed, alias, pinned, default)) == {
            "fixed": 1,
            "override": 1,
            "default": 1,
        }


def test_missing_wo_warning_reports_shape_and_geometry_without_codegen_dump(caplog):
    from b12x.gemm import wo_projection
    from b12x.preparation import FrozenMapping
    from b12x.preparation.session import _prepare_default, _warn_unprepared_declaration
    from unittest.mock import patch

    plan = wo_projection.plan(
        wo_projection.Caps(
            device="cuda:0",
            max_tokens=1797,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
        ),
        invocation=FrozenMapping(
            {
                "operation": "inv_rope",
                "heads_per_group": 8,
                "nope_dim": 448,
                "rope_dim": 64,
                "positions_dtype": "int64",
                "cos_sin_dtype": "bfloat16",
            }
        ),
    )
    _warn_unprepared_declaration.cache_clear()
    try:
        with (
            patch("b12x.preparation.session.prepare_default"),
            caplog.at_level("WARNING"),
        ):
            _prepare_default(plan)
        (message,) = [record.getMessage() for record in caplog.records]
        for detail in (
            "gemm.wo_projection",
            "max_tokens=1797",
            "operation=inv_rope",
            "dtype=bfloat16",
            "groups=2",
            "group_width=4096",
            "rank=1024",
            "hidden=5120",
        ):
            assert detail in message
        assert "codegen" not in message and "positions_dtype" not in message
    finally:
        _warn_unprepared_declaration.cache_clear()


def test_missing_plan_warning_uses_component_query_fields(caplog):
    from dataclasses import dataclass
    from unittest.mock import patch
    from b12x.preparation.session import _prepare_default, _warn_unprepared_declaration

    @dataclass(frozen=True)
    class ShapeQuery:
        image_shape: tuple[int, ...]
        window_width: int
        max_rows: int

    tuning = replace(
        contract(),
        component_id="test.image",
        query_fields=frozenset(ShapeQuery.__dataclass_fields__),
        encode_query=lambda query: vars(query),
    )
    plan = replace(declaration(), contract=tuning, query=ShapeQuery((3, 16, 16), 7, 19))
    _warn_unprepared_declaration.cache_clear()
    try:
        with (
            patch("b12x.preparation.session.prepare_default"),
            caplog.at_level("WARNING"),
        ):
            _prepare_default(plan)
        (message,) = [record.getMessage() for record in caplog.records]
        assert "max_rows=19, image_shape=(3, 16, 16), window_width=7" in message
    finally:
        _warn_unprepared_declaration.cache_clear()


@pytest.mark.parametrize("cache_policy", ["cold", "warm"])
@pytest.mark.parametrize("phase", ["materialize", "prime"])
def test_resource_ineligible_candidate_continues_race(
    tmp_path, monkeypatch, phase, cache_policy
):
    batches, attempted, closed = [], [], []
    _deterministic_timer(monkeypatch, batches=batches)

    def materialize(selection, device):
        value = selection.config.width * 3
        attempted.append(value)
        if phase == "materialize" and value == 6:
            raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")
        return SimpleNamespace(value=value)

    def benchmark(state):
        def run():
            if phase == "prime" and state.value == 6:
                raise CandidateResourceIneligibleError(
                    "measured occupancy cannot fit grid"
                )
            return state.value

        return PreparedCall(run=run, close=lambda: closed.append(state.value))

    req = request(name="resource-race", tuning=contract(), benchmark=benchmark)
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path, race_batch=1, cache_policy=cache_policy) as engine:
        result = engine.prepare((req,))
        assert result.rejected_candidates == 1
        assert result.benchmarked_candidates == 2
        assert result.coverage["resource-race"]["measured_count"] == 2
        assert req.plan.selection.config.width in (1, 4)
        assert all(6 not in batch for batch in batches)
        assert not engine._cache.records
    assert {3, 6, 12} <= set(attempted)
    assert closed.count(6) == (1 if phase == "prime" else 0)


@pytest.mark.parametrize("cache_policy", ["cold", "warm"])
@pytest.mark.parametrize("phase", ["materialize", "prime"])
def test_all_resource_ineligible_candidates_surface_error(
    tmp_path, phase, cache_policy
):
    prepared = []

    def materialize(selection, device):
        if phase == "materialize":
            raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")
        return SimpleNamespace(value=selection.config.width * 3)

    def benchmark(state):
        def run():
            raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")

        return PreparedCall(run=run)

    req = request(
        name="resource-race", tuning=contract(), calls=prepared, benchmark=benchmark
    )
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path, cache_policy=cache_policy) as engine:
        with pytest.raises(
            RuntimeError, match="no launchable candidates for resource-race: all 3"
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None
        assert not engine._cache.records
    assert not prepared


@pytest.mark.parametrize("cache_policy", ["cold", "warm"])
@pytest.mark.parametrize("pinned", [False, True])
def test_resource_ineligible_sole_choice_remains_fatal(tmp_path, pinned, cache_policy):
    def materialize(selection, device):
        raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")

    req = request(
        name="resource-fixed", tuning=contract(), pin=Config(2) if pinned else None
    )
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path, autotune=False, cache_policy=cache_policy) as engine:
        with pytest.raises(
            CandidateResourceIneligibleError, match="measured occupancy"
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None


def test_unrelated_materialization_value_error_remains_fatal(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    attempted = []

    def materialize(selection, device):
        attempted.append(selection.config.width)
        raise ValueError("unrelated materialization failure")

    req = request(
        name="resource-race",
        tuning=contract(),
        benchmark=lambda state: PreparedCall(run=lambda: None),
    )
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match="unrelated materialization failure"):
            engine.prepare((req,))
    assert attempted == [1]
