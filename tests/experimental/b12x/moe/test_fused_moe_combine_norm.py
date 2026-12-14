"""Validation, numerical parity, and replay tests for the fused MoE exit."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from b12x.moe import _fused_moe_combine_norm as moe_exit


@pytest.mark.parametrize("hidden_size", [0, -1, 16385])
def test_rejects_invalid_hidden_size(hidden_size):
    with pytest.raises(ValueError, match="hidden_size"):
        moe_exit.FusedMoeCombineResidualNormKernel(hidden_size, 2)


@pytest.mark.parametrize("top_k", [0, 1, 17, -2])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        moe_exit.FusedMoeCombineResidualNormKernel(128, top_k)


@pytest.mark.parametrize("norm_dtype", ["fp16", "float32", "none", 32])
def test_rejects_unknown_norm_dtype(norm_dtype):
    with pytest.raises(ValueError, match="norm_dtype"):
        moe_exit.FusedMoeCombineResidualNormKernel(128, 2, norm_dtype=norm_dtype)


def test_support_gate_combines_device_and_toolchain(monkeypatch):
    from b12x._lib import gating

    monkeypatch.setattr(gating, "is_b12x", lambda device: device == "target")
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: True)
    assert moe_exit.is_supported("target")
    assert not moe_exit.is_supported("other")
    monkeypatch.setattr(gating, "has_cutlass_dsl", lambda: False)
    assert not moe_exit.is_supported("target")


def test_cpu_inputs_are_rejected_before_device_compilation():
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
    expert_outputs = torch.zeros((4, 8), dtype=torch.bfloat16)
    indices = torch.arange(4, dtype=torch.int32).reshape(2, 2)
    weights = torch.full((2, 2), 0.5)
    output = torch.empty((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="contiguous CUDA"):
        kernel.run(expert_outputs, indices, weights, output)


def test_benchmark_dry_run_needs_no_cuda_and_defaults_to_exact_math():
    repo = Path(__file__).resolve().parents[4]
    completed = subprocess.run(
        [
            sys.executable,
            "benchmarks/experimental/b12x/bench_fused_moe_combine_norm.py",
            "--dry-run",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)
    assert report["dry_run"] is True
    assert report["fast_math"] is False
    assert report["cold_l2"] is True
    assert report["cuda_graph"] is True
    assert report["has_b12x_unfused_baseline"] is True


@pytest.mark.parametrize("bad_hidden", [True, False, 128.0, "128"])
def test_rejects_non_int_hidden_size(bad_hidden):
    with pytest.raises(ValueError, match="hidden_size"):
        moe_exit.FusedMoeCombineResidualNormKernel(bad_hidden, 4)


@pytest.mark.parametrize("bad_top_k", [True, False, 4.0, "4"])
def test_rejects_non_int_top_k(bad_top_k):
    with pytest.raises(ValueError, match="top_k"):
        moe_exit.FusedMoeCombineResidualNormKernel(128, bad_top_k)


def test_pdl_epilogue_sync_before_launch_dependents_cpu():
    import inspect

    src = inspect.getsource(moe_exit._FusedMoeExit.kernel)
    wait_pos = src.index("griddepcontrol_wait()")
    sync_pos = src.rindex("sync_threads()")
    launch_pos = src.rindex("griddepcontrol_launch_dependents()")
    assert wait_pos < sync_pos < launch_pos


def test_program_cache_registration_and_eviction_cpu():
    from b12x._lib.compile_plan import ProgramKey
    from b12x._lib.program_cache import evict_unretained, program_cache_snapshot

    class _DummyCarrier:
        def __init__(self, key: ProgramKey) -> None:
            self.__b12x_programs__ = (key,)

    sentinel_key = (
        "cpu_eviction_test",
        (False, False, None, True, False, torch.float32),
    )
    prog_key = ProgramKey("cute", "0" * 64, "moe.fused_combine_residual_norm")
    carrier = _DummyCarrier(prog_key)
    try:
        with moe_exit._LOCK:
            moe_exit._CACHE[sentinel_key] = carrier
            moe_exit._WARMED[sentinel_key] = True
        snap = program_cache_snapshot()
        assert id(moe_exit._CACHE) in snap
        assert snap[id(moe_exit._CACHE)][0] is moe_exit._CACHE
        assert sentinel_key in snap[id(moe_exit._CACHE)][1]

        evict_unretained(frozenset((prog_key,)))
        with moe_exit._LOCK:
            assert sentinel_key in moe_exit._CACHE
            assert sentinel_key in moe_exit._WARMED

        evict_unretained(frozenset())
        with moe_exit._LOCK:
            assert sentinel_key not in moe_exit._CACHE
            assert sentinel_key not in moe_exit._WARMED
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(sentinel_key, None)
            moe_exit._WARMED.pop(sentinel_key, None)


def _require_device():
    if not moe_exit.is_supported():
        pytest.skip("SM120/SM121 and CuTe DSL required")
    return torch.device("cuda")


def _make_case(
    rows: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    *,
    shared: bool,
    residual: bool,
    norm_weight_dtype: torch.dtype,
):
    generator = torch.Generator(device="cpu").manual_seed(1729 + rows + hidden + top_k)
    expert_outputs = (
        (torch.randn((rows * top_k, hidden), generator=generator) * 0.25)
        .bfloat16()
        .to(device)
    )
    permutation = torch.randperm(rows * top_k, generator=generator, dtype=torch.int32)
    indices = permutation.reshape(rows, top_k).to(device)
    weights = torch.softmax(torch.randn((rows, top_k), generator=generator), dim=-1).to(
        device
    )
    shared_expert = (
        (torch.randn((rows, hidden), generator=generator) * 0.2).bfloat16().to(device)
        if shared
        else None
    )
    residual = (
        (torch.randn((rows, hidden), generator=generator) * 0.2).bfloat16().to(device)
        if residual
        else None
    )
    norm_weight = (
        (0.5 + torch.rand((hidden,), generator=generator))
        .to(norm_weight_dtype)
        .to(device)
    )
    return expert_outputs, indices, weights, shared_expert, residual, norm_weight


def _reference(
    expert_outputs,
    indices,
    weights,
    shared_expert,
    residual,
    norm_weight,
    norm_dtype,
    eps=1.0e-6,
):
    gathered = expert_outputs[indices.long()].float()
    combined = (gathered * weights.unsqueeze(-1)).sum(dim=1)
    if shared_expert is not None:
        combined = combined + shared_expert.float()
    if residual is not None:
        combined = combined + residual.float()
    if norm_dtype is None:
        return combined.bfloat16()
    dtype = torch.float64 if norm_dtype == "fp64" else torch.float32
    values = combined.to(dtype)
    inverse = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (values * inverse * norm_weight.to(dtype)).bfloat16()


@pytest.mark.parametrize(
    "rows,hidden,top_k,norm_dtype,shared,residual,weight_dtype",
    [
        (1, 128, 2, None, False, False, torch.float32),
        (3, 258, 3, None, True, True, torch.float32),
        (2, 512, 4, "fp32", False, False, torch.float32),
        (5, 1024, 8, "fp32", True, False, torch.bfloat16),
        (4, 2048, 16, "fp32", True, True, torch.float32),
        (2, 512, 2, "fp64", False, True, torch.float32),
        (3, 4096, 8, "fp64", True, True, torch.bfloat16),
    ],
)
def test_sm120_reference_parity(
    rows, hidden, top_k, norm_dtype, shared, residual, weight_dtype
):
    device = _require_device()
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=shared,
        residual=residual,
        norm_weight_dtype=weight_dtype,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    output = torch.full(
        (rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(
        hidden, top_k, norm_dtype=norm_dtype
    )
    kernel.run(
        expert_outputs,
        indices,
        weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight if norm_dtype is not None else None,
    )
    expected = _reference(*case, norm_dtype)
    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)


def test_sm120_cuda_graph_replay_uses_updated_inputs_without_allocation():
    device = _require_device()
    rows, hidden, top_k = 3, 512, 4
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=True,
        residual=True,
        norm_weight_dtype=torch.float32,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(hidden, top_k)
    kernel.run(
        expert_outputs,
        indices,
        weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
    )
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            kernel.run(
                expert_outputs,
                indices,
                weights,
                output,
                shared_expert=shared_expert,
                residual=residual,
                norm_weight=norm_weight,
            )
        expert_outputs.mul_(0.5)
        weights.copy_(torch.softmax(weights + 0.25, dim=-1))
        residual.mul_(-0.25)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()["allocation.all.allocated"]
        assert after == before
        expected = _reference(*case, "fp32")
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)
    finally:
        graph.reset()


def test_sm120_graph_replay_masks_inactive_routes_and_rejects_overlap():
    device = _require_device()
    experts = torch.arange(32, device=device, dtype=torch.bfloat16).view(4, 8)
    output = torch.empty_like(experts[:2])
    ids = torch.arange(4, dtype=torch.int32, device=device).view(2, 2)
    weights = torch.ones((2, 2), device=device)
    op = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
    with pytest.raises(ValueError, match="overlap"):
        op.run(experts, ids, weights, experts[1:3])
    op.run(experts, ids, weights, output)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            op.run(experts, ids, weights, output)
        ids.copy_(
            torch.tensor([[-1, 3], [4, 2**31 - 1]], dtype=torch.int32, device=device)
        )
        graph.replay()
        torch.testing.assert_close(output[0], experts[3])
        assert torch.count_nonzero(output[1]) == 0
    finally:
        graph.reset()


def test_sm120_graph_capture_rejects_cold_program():
    device = _require_device()
    rows, hidden, top_k = 1, 256, 2
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=False,
        residual=False,
        norm_weight_dtype=torch.float32,
    )
    expert_outputs, indices, weights, _, _, norm_weight = case
    output = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    kernel = moe_exit.FusedMoeCombineResidualNormKernel(hidden, top_k, use_pdl=False)
    graph = torch.cuda.CUDAGraph()
    try:
        with pytest.raises(RuntimeError, match="warm-run"):
            with torch.cuda.graph(graph):
                kernel.run(
                    expert_outputs,
                    indices,
                    weights,
                    output,
                    norm_weight=norm_weight,
                )
    finally:
        graph.reset()


def test_functional_wrapper_rejects_1d_inputs_with_value_error_cpu():
    bad_1d = torch.zeros((8,), dtype=torch.bfloat16)
    good_2d = torch.zeros((2, 8), dtype=torch.bfloat16)
    indices = torch.zeros((2, 2), dtype=torch.int32)
    weights = torch.ones((2, 2), dtype=torch.float32)
    out = torch.empty((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="expert_outputs must be 2D"):
        moe_exit.fused_moe_combine_residual_norm(bad_1d, indices, weights, out)
    with pytest.raises(ValueError, match="unpermute_indices must be 2D"):
        moe_exit.fused_moe_combine_residual_norm(
            good_2d, torch.zeros((4,), dtype=torch.int32), weights, out
        )


def test_warm_hit_skips_is_supported_cpu(monkeypatch):
    from unittest.mock import Mock

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        @property
        def is_cuda(self) -> bool:
            return True

    def _as_cuda(t: torch.Tensor) -> torch.Tensor:
        return torch.Tensor._make_subclass(_FakeCudaTensor, t)

    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)
    sentinel = object()
    support_calls = 0

    def _spy_supported(_dev=None):
        nonlocal support_calls
        support_calls += 1
        return True

    monkeypatch.setattr(moe_exit, "is_supported", _spy_supported)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(moe_exit, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(moe_exit, "run_compiled", Mock())

    try:
        with moe_exit._LOCK:
            moe_exit._CACHE[cache_key] = sentinel
            moe_exit._WARMED[cache_key] = sentinel
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        kernel.run(
            _as_cuda(torch.zeros((4, 8), dtype=torch.bfloat16)),
            _as_cuda(torch.zeros((2, 2), dtype=torch.int32)),
            _as_cuda(torch.ones((2, 2), dtype=torch.float32)),
            _as_cuda(torch.empty((2, 8), dtype=torch.bfloat16)),
        )
        assert support_calls == 0
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)


def test_compile_only_launches_under_fake_tensor_mode_cpu(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x._lib.compile_plan import (
        ProgramKey,
        compile_only_launches,
        observe_programs,
    )

    class _DummyCarrier:
        def __init__(self, key: ProgramKey) -> None:
            self.__b12x_programs__ = (key,)

    prog_key = ProgramKey("cute", "1" * 64, "moe.fused_combine_residual_norm")
    carrier = _DummyCarrier(prog_key)
    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)

    monkeypatch.setattr(moe_exit, "is_supported", lambda _dev=None: True)
    monkeypatch.setattr(
        moe_exit.FusedMoeCombineResidualNormKernel,
        "_compile",
        lambda self, device, norm_weight_dtype, k: carrier,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        with FakeTensorMode():
            experts = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:0")
            indices = torch.empty((2, 2), dtype=torch.int32, device="cuda:0")
            weights = torch.empty((2, 2), dtype=torch.float32, device="cuda:0")
            output = torch.empty((2, 8), dtype=torch.bfloat16, device="cuda:0")
            # Distinct FakeTensors must NOT false-trigger overlap check!
            with compile_only_launches(), observe_programs() as observed:
                res = kernel.run(experts, indices, weights, output)
            assert res is output
            assert prog_key in set(observed)
            # Overlapping FakeTensor view MUST still raise ValueError!
            with pytest.raises(ValueError, match="overlap"):
                with compile_only_launches():
                    kernel.run(experts, indices, weights, experts.narrow(0, 0, 2))
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)


def test_cold_plan_compilations_does_not_poison_cache_cpu(monkeypatch):
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey, plan_compilations

    prog_key = ProgramKey("cute", "2" * 64, "moe.fused_combine_residual_norm")
    deferred = DeferredCuTeKernel(prog_key, ("cold-plan-test",))
    materialized = object()
    calls = {"n": 0}

    def _fake_compile_cute(*_args, **_kwargs):
        calls["n"] += 1
        return deferred if calls["n"] == 1 else materialized

    key = (False, False, 8, 2, None, str(torch.bfloat16), True, False)
    cache_key = (0, key)
    monkeypatch.setattr(moe_exit, "compile_cute", _fake_compile_cute)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    try:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(8, 2, norm_dtype=None)
        with plan_compilations():
            planned = kernel._compile(torch.device("cuda:0"), torch.bfloat16, key)
        assert planned is deferred
        with moe_exit._LOCK:
            assert cache_key not in moe_exit._CACHE
        live = kernel._compile(torch.device("cuda:0"), torch.bfloat16, key)
        assert live is materialized
        assert not isinstance(live, DeferredCuTeKernel)
        with moe_exit._LOCK:
            assert moe_exit._CACHE[cache_key] is materialized
    finally:
        with moe_exit._LOCK:
            moe_exit._CACHE.pop(cache_key, None)
            moe_exit._WARMED.pop(cache_key, None)


def test_offline_sm120_compile_cpu(monkeypatch):
    from cutlass.cutlass_dsl import CuTeDSL
    from b12x._lib import compiler as b12x_compiler
    from b12x._lib.compile_plan import program_keys

    dsl_envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(dsl_envar, "arch", "sm_120a")
    monkeypatch.setattr(b12x_compiler, "_OFFLINE_CUTE_NO_JIT", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    b12x_compiler.clear_options_cache()

    with moe_exit._LOCK:
        saved_cache = dict(moe_exit._CACHE)
        saved_warmed = dict(moe_exit._WARMED)
        moe_exit._CACHE.clear()
        moe_exit._WARMED.clear()
    try:
        kernel = moe_exit.FusedMoeCombineResidualNormKernel(
            256, 4, norm_dtype="fp32", use_pdl=True
        )
        key = (True, True, 256, 4, "fp32", str(torch.bfloat16), True, False)
        compiled = kernel._compile(torch.device("cuda", 0), torch.bfloat16, key)
        assert len(program_keys(compiled)) == 1
        # Also exercise norm_dtype=None path (Sub #2 zero values rmem allocation).
        kernel_none = moe_exit.FusedMoeCombineResidualNormKernel(
            256, 4, norm_dtype=None, use_pdl=False
        )
        key_none = (False, False, 256, 4, None, str(torch.float32), False, False)
        compiled_none = kernel_none._compile(
            torch.device("cuda", 0), torch.float32, key_none
        )
        assert len(program_keys(compiled_none)) == 1
    finally:
        b12x_compiler.clear_options_cache()
        with moe_exit._LOCK:
            moe_exit._CACHE.clear()
            moe_exit._CACHE.update(saved_cache)
            moe_exit._WARMED.clear()
            moe_exit._WARMED.update(saved_warmed)


def test_sm120_use_pdl_false_matches_reference():
    device = _require_device()
    rows, hidden, top_k = 4, 512, 4
    case = _make_case(
        rows,
        hidden,
        top_k,
        device,
        shared=True,
        residual=True,
        norm_weight_dtype=torch.bfloat16,
    )
    expert_outputs, indices, weights, shared_expert, residual, norm_weight = case
    out_pdl = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    out_no_pdl = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    moe_exit.fused_moe_combine_residual_norm(
        expert_outputs,
        indices,
        weights,
        out_pdl,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        norm_dtype="fp32",
        use_pdl=True,
    )
    moe_exit.fused_moe_combine_residual_norm(
        expert_outputs,
        indices,
        weights,
        out_no_pdl,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        norm_dtype="fp32",
        use_pdl=False,
    )
    expected = _reference(*case, "fp32")
    torch.testing.assert_close(out_pdl, expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(out_no_pdl, expected, rtol=0.02, atol=0.02)
    torch.testing.assert_close(out_pdl, out_no_pdl, rtol=0.0, atol=0.0)
