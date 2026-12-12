# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and parity tests for SM120 FusedSubspaceSteeringKernel."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from b12x._lib import compile_plan, program_cache
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    evict_planning_artifacts,
    observe_programs,
    program_keys,
    retain_compiled_programs,
)
from b12x.norm import _fused_subspace_steering as mod
from b12x.norm._fused_subspace_steering import (
    FusedSubspaceSteeringKernel,
    SubspaceSteeringQuery,
    SubspaceSteeringState,
    clear_caches,
    compile_fused_subspace_steering,
    compile_subspace_steering_program,
    fused_subspace_steering,
    fused_subspace_steering_reference,
    is_supported,
    plan as plan_subspace_steering,
    validate_steering_geometry,
)
from benchmarks.experimental.b12x import bench_fused_subspace_steering as bench_mod

TARGET_HIDDEN_DIMS = (768, 2560, 3072, 3840, 4096, 5120, 7168)


def _make_orthonormal_basis(
    rank: int, hidden_dim: int, *, seed: int, device: torch.device | str = "cpu"
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn((hidden_dim, rank), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.t().to(torch.float32).contiguous().to(device=device)


def _fp64_oracle(
    x: torch.Tensor,
    basis: torch.Tensor,
    scale: torch.Tensor,
    strength_vec: list[float],
) -> torch.Tensor:
    """Independent FP64 mathematical oracle for active rows."""
    hidden_dim = int(x.shape[-1])
    num_rows = int(x.shape[0]) if x.ndim == 2 else int(x.shape[0] * x.shape[1])
    x64 = x.reshape(num_rows, hidden_dim).to(torch.float64)
    b64 = basis.to(torch.float64)
    if scale.ndim == 0 or scale.shape == (1,):
        s64 = scale.reshape(1).expand(num_rows).to(torch.float64)
    elif x.ndim == 3 and scale.shape == (x.shape[0],):
        s64 = scale.repeat_interleave(int(x.shape[1])).to(torch.float64)
    else:
        s64 = scale.reshape(num_rows).to(torch.float64)
    st64 = torch.tensor(strength_vec, dtype=torch.float64, device=x.device)
    proj = x64 @ b64.t()
    coeff = (s64.unsqueeze(-1) * st64.unsqueeze(0)) * proj
    return (x64 - coeff @ b64).to(x.dtype).reshape(x.shape)


def _make_adversarial_bits_row(hidden_dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Build a row containing signed zeros, subnormals, infinities, sNaN and qNaN payloads."""
    if dtype == torch.bfloat16:
        patterns = [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # min +subnormal
            0x8001,  # min -subnormal
            0x7F80,  # +inf
            0xFF80,  # -inf
            0x7F81,  # sNaN payload
            0x7FC1,  # qNaN payload 1
            0xFFAA,  # negative qNaN payload
            0x7FFF,  # max qNaN payload
            0x3F80,  # +1.0
            0xBF80,  # -1.0
        ]
        raw = torch.tensor(
            [patterns[i % len(patterns)] for i in range(hidden_dim)],
            dtype=torch.uint16,
        )
        return raw.view(torch.bfloat16)
    if dtype == torch.float16:
        patterns = [
            0x0000,  # +0.0
            0x8000,  # -0.0
            0x0001,  # min +subnormal
            0x8001,  # min -subnormal
            0x7C00,  # +inf
            0xFC00,  # -inf
            0x7C01,  # sNaN payload
            0x7E55,  # qNaN payload
            0xFEAA,  # negative qNaN payload
            0x7FFF,  # max qNaN payload
            0x3C00,  # +1.0
            0xBC00,  # -1.0
        ]
        raw = torch.tensor(
            [patterns[i % len(patterns)] for i in range(hidden_dim)],
            dtype=torch.uint16,
        )
        return raw.view(torch.float16)
    patterns32 = [
        0x00000000,  # +0.0
        -0x80000000,  # -0.0 (0x80000000 as signed int32)
        0x00000001,  # min +subnormal
        -0x7FFFFFFF,  # min -subnormal (0x80000001)
        0x7F800000,  # +inf
        -0x00800000,  # -inf (0xFF800000)
        0x7F800001,  # sNaN payload
        0x7FC01234,  # qNaN payload
        -0x005A5A5B,  # negative qNaN payload (0xFFA5A5A5)
        0x3F800000,  # +1.0
    ]
    raw32 = torch.tensor(
        [patterns32[i % len(patterns32)] for i in range(hidden_dim)],
        dtype=torch.int32,
    )
    return raw32.view(torch.float32)


# ---------------------------------------------------------------------------
# CPU tests (pass identically on CPU-only hosts and live SM120 GPU hosts)
# ---------------------------------------------------------------------------


def test_is_supported_cpu_isolation_and_device_validation(monkeypatch):
    # Invalid devices must cleanly return False and never raise.
    bad_devices = [
        True,
        False,
        -1,
        128,
        256,
        512,
        10_000,
        1.5,
        object(),
        "",
        "cpu",
        "mps",
        "cuda:",
        "cuda:-1",
        "cuda:abc",
        "cuda:00",
        "cuda:01",
        "cuda:0\n",
        "cuda: 0",
        "CUDA:0",
        "cuda:128",
        "cuda:256",
        "cuda:512",
        "cuda:" + "9" * 200,
        "cuda:\u0660",
        torch.device("cpu"),
    ]
    for bad in bad_devices:
        assert is_supported(bad) is False, f"expected False for {bad!r}"

    # Isolated CPU-unavailable checks that pass on both CPU-only and SM120 hosts.
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda _dev=None: False)
        for valid in (
            None,
            0,
            "cuda",
            "cuda:0",
            torch.device("cuda"),
            torch.device("cuda", 0),
        ):
            assert is_supported(valid) is False, f"expected False for {valid!r}"

    # Simulated 2-GPU SM120 host: verify delegation and non-wrapping bounds.
    seen: list[torch.device] = []

    def fake_default(dev=None):
        seen.append(dev)
        return dev == torch.device("cuda", 0)

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(mod, "default_is_supported", fake_default)
        assert is_supported(None) is True
        assert is_supported(0) is True
        assert is_supported("cuda") is True
        assert is_supported("cuda:0") is True
        assert is_supported(torch.device("cuda", 0)) is True
        assert is_supported(1) is False
        assert is_supported("cuda:1") is False
        # Out-of-range and wrapping strings must fail BEFORE delegating.
        before_bad = len(seen)
        assert is_supported(2) is False
        assert is_supported("cuda:2") is False
        assert is_supported("cuda:256") is False
        assert is_supported(256) is False
        assert is_supported("cuda:0\n") is False
        assert is_supported("cuda:00") is False
        assert is_supported(True) is False
        assert len(seen) == before_bad


def test_geometry_and_strict_int_validation_cpu():
    for bad_dim in (True, False, 0, -8, 65537, 768.0, "768"):
        with pytest.raises(ValueError):
            validate_steering_geometry(hidden_dim=bad_dim, rank=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FusedSubspaceSteeringKernel(hidden_dim=bad_dim, rank=1)  # type: ignore[arg-type]

    for bad_rank in (True, False, 0, 3, 5, 8, -1, "2"):
        with pytest.raises(ValueError):
            validate_steering_geometry(hidden_dim=768, rank=bad_rank)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FusedSubspaceSteeringKernel(hidden_dim=768, rank=bad_rank)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        FusedSubspaceSteeringKernel(hidden_dim=77, rank=2, vec_aligned=True)
    # Tail dim compiles with vec_aligned=False.
    tail_k = FusedSubspaceSteeringKernel(hidden_dim=77, rank=2, vec_aligned=False)
    assert tail_k.vec_elems == 1 and tail_k.hidden_dim == 77

    with pytest.raises(ValueError):
        FusedSubspaceSteeringKernel(hidden_dim=768, rank=1, use_pdl=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compile_fused_subspace_steering(hidden_dim=768, rank=1, device=True)
    with pytest.raises(ValueError):
        compile_fused_subspace_steering(hidden_dim=768, rank=1, device="cuda:256")
    with pytest.raises(ValueError):
        compile_fused_subspace_steering(hidden_dim=768, rank=1, device="cuda:0\n")


@pytest.mark.parametrize("hidden_dim", [*TARGET_HIDDEN_DIMS, 77])
@pytest.mark.parametrize("rank", [1, 2, 4])
def test_reference_math_targets_and_nonuniform_strengths_cpu(hidden_dim, rank):
    gen = torch.Generator(device="cpu").manual_seed(100 + hidden_dim + rank)
    x = torch.randn((3, 2, hidden_dim), generator=gen, dtype=torch.bfloat16)
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=200 + hidden_dim + rank)
    scale = torch.tensor([1.0, 0.0, -0.5], dtype=torch.float32)
    strength_vals = [1.0, 0.35, -0.75, 2.0][:rank]
    strength_t = torch.tensor(strength_vals, dtype=torch.float32)

    out_seq = fused_subspace_steering_reference(
        x, basis, scale, strength=tuple(strength_vals)
    )
    out_tensor = fused_subspace_steering_reference(x, basis, scale, strength=strength_t)
    assert torch.equal(out_seq.view(torch.uint16), out_tensor.view(torch.uint16))

    expected = _fp64_oracle(x, basis, scale, strength_vals)
    # Row 1 has scale == 0.0 -> bitwise exact.
    assert torch.equal(out_seq[1].view(torch.uint16), x[1].view(torch.uint16))
    torch.testing.assert_close(out_seq[0], expected[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_seq[2], expected[2], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
def test_bitwise_exact_identity_mixed_batch_adversarial_cpu(dtype, inplace):
    hidden_dim = 256
    rank = 4
    gen = torch.Generator(device="cpu").manual_seed(777)
    x = torch.randn((6, 2, hidden_dim), generator=gen, dtype=torch.float32).to(dtype)
    adv = _make_adversarial_bits_row(hidden_dim, dtype)
    # Place adversarial bit patterns (sNaN, qNaN payloads, -0.0, subnormals, inf)
    # in every zero-scale (+0.0 and -0.0) batch slot.
    for b in (0, 2, 4):
        x[b, 0] = adv
        x[b, 1] = adv.flip(0)
    x_orig = x.clone()
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=778)
    scale = torch.tensor([0.0, 1.0, -0.0, -0.75, 0.0, 2.0], dtype=torch.float32)
    strength = [1.0, 0.0, 0.5, -1.25]

    out = x if inplace else torch.empty_like(x)
    res = fused_subspace_steering_reference(x, basis, scale, strength=strength, out=out)
    assert res is out

    raw_dtype = torch.int32 if dtype == torch.float32 else torch.uint16
    for b in (0, 2, 4):
        assert torch.equal(res[b].view(raw_dtype), x_orig[b].view(raw_dtype)), (
            f"bitwise identity broken for dtype={dtype}, inplace={inplace}, batch={b}"
        )

    expected = _fp64_oracle(x_orig, basis, scale, strength)
    atol = (
        2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-5)
    )
    for b in (1, 3, 5):
        torch.testing.assert_close(res[b], expected[b], atol=atol, rtol=atol)


def test_orthogonal_idempotence_and_reflection_properties_cpu():
    hidden_dim = 768
    rank = 4
    gen = torch.Generator(device="cpu").manual_seed(42)
    x = torch.randn((4, hidden_dim), generator=gen, dtype=torch.float32)
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=43)

    # Projection (scale * strength == 1.0): basis @ y.T == 0 and P(P(x)) == P(x).
    ones = torch.ones((4,), dtype=torch.float32)
    y1 = fused_subspace_steering_reference(x, basis, ones, strength=1.0)
    assert float((y1 @ basis.t()).abs().max().item()) < 1e-5
    y2 = fused_subspace_steering_reference(y1, basis, ones, strength=1.0)
    torch.testing.assert_close(y2, y1, atol=1e-5, rtol=1e-5)

    # Reflection (scale * strength == 2.0): norm-preserving and involutive R(R(x)) == x.
    r1 = fused_subspace_steering_reference(x, basis, ones, strength=2.0)
    torch.testing.assert_close(r1.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)
    r2 = fused_subspace_steering_reference(r1, basis, ones, strength=2.0)
    torch.testing.assert_close(r2, x, atol=1e-4, rtol=1e-4)

    # Broadcast 0-D scale, [B, S] per-token scale, and empty M=0.
    y_bcast = fused_subspace_steering_reference(
        x, basis, torch.tensor(1.0, dtype=torch.float32), strength=1.0
    )
    torch.testing.assert_close(y_bcast, y1, atol=1e-6, rtol=1e-6)

    x3 = x.view(2, 2, hidden_dim)
    per_tok = torch.tensor([[1.0, 0.0], [-0.0, 1.0]], dtype=torch.float32)
    y3 = fused_subspace_steering_reference(x3, basis, per_tok, strength=1.0)
    assert torch.equal(y3[0, 1].view(torch.int32), x3[0, 1].view(torch.int32))
    assert torch.equal(y3[1, 0].view(torch.int32), x3[1, 0].view(torch.int32))
    torch.testing.assert_close(y3[0, 0], y1[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y3[1, 1], y1[3], atol=1e-6, rtol=1e-6)

    empty_x = torch.empty((0, hidden_dim), dtype=torch.bfloat16)
    empty_s = torch.empty((0,), dtype=torch.float32)
    empty_out = fused_subspace_steering_reference(empty_x, basis, empty_s)
    assert empty_out.shape == (0, hidden_dim)


def test_aliasing_and_scalar_alias_safety_cpu():
    hidden_dim = 64
    rank = 2
    storage = torch.randn((4 * hidden_dim + 8,), dtype=torch.float32)
    x = storage[: 4 * hidden_dim].view(4, hidden_dim)
    shifted = storage[8 : 4 * hidden_dim + 8].view(4, hidden_dim)
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=99)
    scale = torch.ones((4,), dtype=torch.float32)

    # Partial x/out overlap must be rejected.
    with pytest.raises(ValueError, match="partial overlap"):
        fused_subspace_steering_reference(x, basis, scale, out=shifted)

    # out overlapping basis must be rejected.
    basis_alias = x[:rank, :]
    with pytest.raises(ValueError, match="overlap basis"):
        fused_subspace_steering_reference(x, basis_alias, scale, out=x)

    # 0-D scalar scale aliasing out (both out-of-place and in-place) must be rejected.
    out_buf = torch.empty_like(x)
    scalar_scale_in_out = out_buf[0, 0]
    assert scalar_scale_in_out.ndim == 0
    with pytest.raises(ValueError, match="overlap scale"):
        fused_subspace_steering_reference(x, basis, scalar_scale_in_out, out=out_buf)
    with pytest.raises(ValueError, match="overlap scale"):
        fused_subspace_steering_reference(x, basis, x[0, 0], out=x)

    # 0-D scalar and 1-D strength tensors aliasing out must be rejected.
    with pytest.raises(ValueError, match="overlap strength"):
        fused_subspace_steering_reference(
            x, basis, scale, strength=out_buf[0, 0], out=out_buf
        )
    with pytest.raises(ValueError, match="overlap strength"):
        fused_subspace_steering_reference(
            x, basis, scale, strength=out_buf[0, :rank], out=out_buf
        )

    # Read-read scalar alias (scale is a 0-D slice of x, out is disjoint) is safe.
    x_copy = x.clone()
    x_copy[0, 0] = 0.0
    out_safe = fused_subspace_steering_reference(
        x_copy, basis, x_copy[0, 0], out=out_buf
    )
    assert torch.equal(out_safe.view(torch.int32), x_copy.view(torch.int32))


def test_program_cache_dynamic_grid_eviction_and_hit_recording_cpu(monkeypatch):
    prog = ProgramKey("cute", "a" * 64, mod.FUSED_SUBSPACE_STEERING_COMPILE_ID)
    unrelated = ProgramKey("cute", "b" * 64, "other")
    deferred = DeferredCuTeKernel(prog, ("test", "subspace"))
    compiled_1 = CompiledCuTeProgram(lambda *_a, **_k: None, prog)
    compiled_2 = CompiledCuTeProgram(lambda *_a, **_k: None, prog)
    compile_mock = Mock(side_effect=(deferred, compiled_1, compiled_2))

    monkeypatch.setattr(mod, "b12x_compile", compile_mock)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(mod, "make_ptr", lambda *_a, **_k: 0)
    monkeypatch.setattr(
        mod, "raise_if_kernel_resolution_frozen", lambda *_a, **_k: None
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_a, **_k: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    saved = dict(mod._PROGRAM_CACHE)
    mod._PROGRAM_CACHE.clear()
    monkeypatch.setattr(program_cache, "_CACHES", set())
    monkeypatch.setattr(
        program_cache,
        "_MAPPING_CACHES",
        [(mod._PROGRAM_CACHE, (), mod._PROGRAM_CACHE_LOCK)],
    )
    try:
        # 1. Planning stub compiles once and is evicted by evict_planning_artifacts.
        with compile_plan.plan_compilations() as planned_keys:
            c_planned = compile_fused_subspace_steering(
                hidden_dim=4096, rank=4, dtype=torch.bfloat16, device=0
            )
            assert compile_mock.call_count == 1
            assert len(mod._PROGRAM_CACHE) == 1
            assert program_keys(c_planned) == (prog,)
            # Cache hit inside planning/observe MUST record the program key!
            with observe_programs() as hit_observed:
                c_hit = compile_fused_subspace_steering(
                    hidden_dim=4096, rank=4, dtype=torch.bfloat16, device=0
                )
            assert c_hit is c_planned
            assert prog in hit_observed
            assert prog in planned_keys

        assert evict_planning_artifacts((unrelated,)) == 0
        assert len(mod._PROGRAM_CACHE) == 1
        assert evict_planning_artifacts((prog,)) == 1
        assert len(mod._PROGRAM_CACHE) == 0

        # 2. Live compile + cache hit records into observe_programs and retain_compiled_programs.
        c_live = compile_fused_subspace_steering(
            hidden_dim=4096, rank=4, dtype=torch.bfloat16, device=0
        )
        assert compile_mock.call_count == 2
        assert len(mod._PROGRAM_CACHE) == 1

        with observe_programs() as obs, retain_compiled_programs() as retained:
            c_live_hit = compile_fused_subspace_steering(
                hidden_dim=4096, rank=4, dtype=torch.bfloat16, device=0
            )
        assert c_live_hit is c_live
        assert prog in obs
        assert prog in program_keys(tuple(retained.owners.values()))

        # 3. Preparation plan + @program_cache(scope="preparation") reuse same entry.
        q = SubspaceSteeringQuery(hidden_dim=4096, rank=4, dtype_code="bf16")
        p = plan_subspace_steering(q, device="cuda:0")
        scope = program_cache.PreparationProgramCache()
        with scope.activate():
            from_prep = compile_subspace_steering_program(mod.TUNING.encode_query(q), 0)
            assert from_prep is c_live
            state = p._materialize(None, None)
            assert state.carrier is c_live
        scope.clear()
        assert compile_mock.call_count == 2

        # 4. Dynamic grid_x invariance: launching different (B, S, M) keeps cache_size == 1.
        launched_args: list[tuple[int, int]] = []

        def fake_run_compiled(_compiled, args):
            # args = (*5 ptrs, num_rows, rows_per_scale, strength_mode, s0..s3, stream)
            launched_args.append((int(args[5]), int(args[6])))

        monkeypatch.setattr(mod, "run_compiled", fake_run_compiled)
        monkeypatch.setattr(mod, "_can_use_vec16", lambda *_a, **_k: True)
        basis_cpu = _make_orthonormal_basis(4, 4096, seed=123)
        for x_shape, scale_shape, exp_rows, exp_rps in (
            ((1, 4096), (1,), 1, 0),
            ((4, 4096), (4,), 4, 1),
            ((2, 77, 4096), (2,), 154, 77),
            ((3, 64, 4096), (3, 64), 192, 1),
        ):
            x_cpu = torch.zeros(x_shape, dtype=torch.bfloat16)
            s_cpu = torch.ones(scale_shape, dtype=torch.float32)
            out_cpu = torch.empty_like(x_cpu)
            c_again = compile_fused_subspace_steering(
                hidden_dim=4096, rank=4, dtype=torch.bfloat16, device=0
            )
            assert c_again is c_live
            mod._run_compiled_carrier(
                c_again,
                x=x_cpu,
                basis=basis_cpu,
                scale=s_cpu,
                strength_mode=0,
                strength_tensor=None,
                strength_scalars=(1.0, 1.0, 1.0, 1.0),
                out=out_cpu,
                num_rows=exp_rows,
                rows_per_scale=exp_rps,
            )
        assert launched_args == [(1, 0), (4, 1), (154, 77), (192, 1)]
        assert len(mod._PROGRAM_CACHE) == 1
        assert compile_mock.call_count == 2

        # 5. Live retention protects entry; clearing retention allows eviction + fresh compile.
        assert program_cache.evict_unretained(()) == 0
        assert len(mod._PROGRAM_CACHE) == 1
        retained.owners.clear()
        del retained
        assert program_cache.evict_unretained((prog,)) == 0
        assert len(mod._PROGRAM_CACHE) == 1
        assert program_cache.evict_unretained(()) >= 1
        assert len(mod._PROGRAM_CACHE) == 0
        c_rebuilt = compile_fused_subspace_steering(
            hidden_dim=4096, rank=4, dtype=torch.bfloat16, device=0
        )
        assert c_rebuilt is not c_live
        assert compile_mock.call_count == 3
    finally:
        mod._PROGRAM_CACHE.clear()
        mod._PROGRAM_CACHE.update(saved)


@pytest.mark.parametrize("hidden_dim", [768, 2560, 4096, 7168])
@pytest.mark.parametrize("rank", [1, 2, 4])
@pytest.mark.parametrize("inplace", [False, True])
def test_benchmark_unfused_baseline_parity_cpu(hidden_dim, rank, inplace):
    gen = torch.Generator(device="cpu").manual_seed(500 + hidden_dim + rank)
    x = torch.randn((4, 3, hidden_dim), generator=gen, dtype=torch.bfloat16)
    adv = _make_adversarial_bits_row(hidden_dim, torch.bfloat16)
    x[0, 0] = adv
    x[2, 1] = adv.flip(0)
    x_orig = x.clone()
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=600 + hidden_dim + rank)
    scale = torch.tensor([0.0, 1.0, -0.0, -0.5], dtype=torch.float32)
    strength = torch.tensor([1.0, 0.25, -0.75, 1.75][:rank], dtype=torch.float32)

    ref_out = fused_subspace_steering_reference(x_orig, basis, scale, strength=strength)
    unfused_in = x_orig.clone()
    unfused_out_buf = unfused_in if inplace else torch.empty_like(unfused_in)
    unfused_out = bench_mod._unfused_subspace_steering(
        unfused_in, basis, scale, strength=strength, out=unfused_out_buf
    )
    assert unfused_out is unfused_out_buf
    # Bit-identical on zero-scale (+0.0 and -0.0) rows and exact parity with reference.
    assert torch.equal(unfused_out[0].view(torch.uint16), x_orig[0].view(torch.uint16))
    assert torch.equal(unfused_out[2].view(torch.uint16), x_orig[2].view(torch.uint16))
    assert torch.equal(unfused_out.view(torch.uint16), ref_out.view(torch.uint16))


def test_benchmark_dry_run_and_json_out_no_gpu_queries_cpu(monkeypatch, tmp_path):
    def fail_gpu(*_a, **_k):
        raise AssertionError("GPU query must not execute during --dry-run")

    monkeypatch.setattr(torch.cuda, "is_available", fail_gpu)
    monkeypatch.setattr(torch.cuda, "current_device", fail_gpu)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fail_gpu)

    json_path = tmp_path / "absent_parent" / "nested" / "dry_run.json"
    rc = bench_mod.main(
        ["--dry-run", "--filter", "dsv41", "--json-out", str(json_path)]
    )
    assert rc == 0
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry_run"
    assert payload["l2_flush"] is True
    assert payload["l2_flush_bytes"] == 0
    assert len(payload["cases"]) >= 5
    assert all("dsv41" in row["name"] for row in payload["cases"])


# ---------------------------------------------------------------------------
# SM120 GPU parity, dynamic grid reuse, and CUDA Graph tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not is_supported(), reason="requires SM120/SM121 CUDA GPU")
@pytest.mark.parametrize("hidden_dim", [*TARGET_HIDDEN_DIMS, 77])
@pytest.mark.parametrize("rank", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("use_pdl", [False, True])
@torch.no_grad()
def test_fused_subspace_steering_gpu_parity_and_bitwise_identity(
    hidden_dim, rank, dtype, inplace, use_pdl
):
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(900 + hidden_dim + rank)
    x_cpu = torch.randn((6, 2, hidden_dim), generator=gen, dtype=torch.float32).to(
        dtype
    )
    adv = _make_adversarial_bits_row(hidden_dim, dtype)
    for b in (0, 2, 4):
        x_cpu[b, 0] = adv
        x_cpu[b, 1] = adv.flip(0)
    x = x_cpu.to(device=device)
    x_orig = x.clone()
    basis = _make_orthonormal_basis(
        rank, hidden_dim, seed=950 + hidden_dim, device=device
    )
    scale = torch.tensor(
        [0.0, 1.0, -0.0, -0.75, 0.0, 2.0], dtype=torch.float32, device=device
    )
    strength = torch.tensor(
        [1.0, 0.0, 0.5, -1.25][:rank], dtype=torch.float32, device=device
    )

    out = x if inplace else torch.empty_like(x)
    res = fused_subspace_steering(
        x, basis, scale, strength=strength, out=out, use_pdl=use_pdl
    )
    ref = fused_subspace_steering_reference(x_orig, basis, scale, strength=strength)
    torch.cuda.synchronize(device)

    raw_dtype = torch.int32 if dtype == torch.float32 else torch.uint16
    for b in (0, 2, 4):
        assert torch.equal(res[b].view(raw_dtype), x_orig[b].view(raw_dtype)), (
            f"GPU bitwise identity failed for D={hidden_dim}, K={rank}, dtype={dtype}, b={b}"
        )
    atol = (
        2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-4)
    )
    rtol = (
        2e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-4)
    )
    for b in (1, 3, 5):
        torch.testing.assert_close(res[b], ref[b], atol=atol, rtol=rtol)


@pytest.mark.skipif(not is_supported(), reason="requires SM120/SM121 CUDA GPU")
@torch.no_grad()
def test_fused_subspace_steering_gpu_dynamic_grid_cache_size_one():
    device = torch.device("cuda", torch.cuda.current_device())
    clear_caches()
    hidden_dim, rank = 4096, 4
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=314, device=device)
    for shape, scale_shape in (
        ((1, hidden_dim), (1,)),
        ((4, hidden_dim), (4,)),
        ((16, hidden_dim), (16,)),
        ((2, 77, hidden_dim), (2,)),
        ((2, 256, hidden_dim), (2, 256)),
        ((4, 64, hidden_dim), ()),
    ):
        x = torch.randn(shape, device=device, dtype=torch.bfloat16)
        scale = torch.ones(scale_shape, device=device, dtype=torch.float32)
        out = fused_subspace_steering(x, basis, scale, strength=1.0, use_pdl=False)
        ref = fused_subspace_steering_reference(x, basis, scale, strength=1.0)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    assert len(mod._PROGRAM_CACHE) == 1


@pytest.mark.skipif(not is_supported(), reason="requires SM120/SM121 CUDA GPU")
@torch.no_grad()
def test_fused_subspace_steering_gpu_cuda_graph_replay_and_stream_ordering():
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", torch.cuda.current_device())
    hidden_dim, rank = 2560, 4
    x = torch.randn((4, 8, hidden_dim), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    basis = _make_orthonormal_basis(rank, hidden_dim, seed=2718, device=device)
    scale = torch.tensor([0.0, 1.0, -0.0, 0.5], dtype=torch.float32, device=device)
    strength = torch.tensor([1.0, 0.5, -0.25, 1.5], dtype=torch.float32, device=device)

    q = SubspaceSteeringQuery(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype_code="bf16",
        vec_aligned=True,
        use_pdl=True,
    )
    p = plan_subspace_steering(q, device=device)
    with PreparationSession(
        device=device,
        autotune=False,
        compile_workers=0,
        reclaim_programs=False,
    ) as session:
        session.prepare(
            (
                p.request(
                    name="steering_graph",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            x, basis, scale, strength=strength, out=out
                        ),
                        output=out,
                    ),
                ),
            )
        )
        session.freeze()
        state = p.prepared.state

        replay_stream = torch.cuda.Stream(device=device)
        replay_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=replay_stream):
                state.run(x, basis, scale, strength=strength, out=out)
            replay_stream.synchronize()

            # Mutate inputs, adversarial bits, and dynamic scale/strength on current stream,
            # then explicitly order before replay via wait_stream.
            adv = _make_adversarial_bits_row(hidden_dim, torch.bfloat16).to(device)
            new_x = torch.randn_like(x)
            new_x[1, 0] = adv
            new_x[3, 0] = adv.flip(0)
            new_basis = _make_orthonormal_basis(
                rank, hidden_dim, seed=99, device=device
            )
            x.copy_(new_x)
            basis.copy_(new_basis)
            scale.copy_(
                torch.tensor([1.0, -0.0, 0.75, 0.0], dtype=torch.float32, device=device)
            )
            strength.copy_(
                torch.tensor([0.5, 1.0, 1.5, -0.5], dtype=torch.float32, device=device)
            )
            out.fill_(float("nan"))

            allocated_before = torch.cuda.memory_allocated(device)
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()
            assert torch.cuda.memory_allocated(device) == allocated_before

            ref = fused_subspace_steering_reference(
                new_x, new_basis, scale, strength=strength
            )
            torch.cuda.synchronize(device)
            assert torch.equal(out[1].view(torch.uint16), new_x[1].view(torch.uint16))
            assert torch.equal(out[3].view(torch.uint16), new_x[3].view(torch.uint16))
            torch.testing.assert_close(out[0], ref[0], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(out[2], ref[2], atol=2e-2, rtol=2e-2)
        finally:
            graph.reset()


@pytest.mark.skipif(not is_supported(), reason="requires SM120/SM121 CUDA GPU")
@torch.no_grad()
def test_fused_subspace_steering_gpu_capture_miss_fails_closed():
    device = torch.device("cuda", torch.cuda.current_device())
    clear_caches()
    x = torch.randn((2, 768), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    basis = _make_orthonormal_basis(1, 768, seed=11, device=device)
    scale = torch.ones((2,), device=device, dtype=torch.float32)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA Graph"):
        with torch.cuda.graph(graph, stream=stream):
            fused_subspace_steering(x, basis, scale, out=out)
    stream.synchronize()
    graph.reset()


@pytest.mark.parametrize(
    ("hidden_dim", "rank", "dtype_code", "vec_aligned", "use_pdl"),
    [
        (4096, 1, "bf16", True, False),
        (4096, 4, "bf16", True, True),
        (2560, 2, "fp16", True, True),
        (768, 4, "fp32", True, False),
        (768, 4, "fp32", True, True),
        (77, 2, "bf16", False, False),
        (77, 2, "bf16", False, True),
    ],
)
def test_offline_sm120_compile_and_pdl_ptx_coherency_cpu(
    tmp_path: Path,
    hidden_dim: int,
    rank: int,
    dtype_code: str,
    vec_aligned: bool,
    use_pdl: bool,
) -> None:
    """Lower FusedSubspaceSteeringKernel offline for sm_120a and verify PDL basis load coherency in PTX."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Float32, Int32
    import cutlass.cute as cute
    from b12x._lib.utils.pointers import make_ptr

    entry = FusedSubspaceSteeringKernel(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype_code=dtype_code,
        vec_aligned=vec_aligned,
        use_pdl=use_pdl,
    )
    x_align = 16 if vec_aligned else (4 if dtype_code == "fp32" else 2)
    basis_align = 16 if vec_aligned else 4
    fake_ptrs = (
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=x_align),
        make_ptr(
            cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=basis_align
        ),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=x_align),
    )
    dump_dir = (
        tmp_path
        / f"ptx_{hidden_dim}_k{rank}_{dtype_code}_v{int(vec_aligned)}_pdl{int(use_pdl)}"
    )
    dump_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        entry,
        *fake_ptrs,
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        cuda.CUstream(0),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir {dump_dir}",
        no_jit_engine=True,
    )
    assert compiled is not None
    ptx_files = sorted(dump_dir.glob("*.ptx"))
    assert ptx_files, f"Expected dumped PTX in {dump_dir}"
    ptx_text = "\n".join(p.read_text(encoding="utf-8") for p in ptx_files)
    assert ".target sm_120a" in ptx_text
    if use_pdl:
        assert "griddepcontrol.wait" in ptx_text
        assert "griddepcontrol.launch_dependents" in ptx_text
        assert "ld.global.nc" not in ptx_text
    else:
        assert "ld.global.nc" in ptx_text


def test_prepared_state_rejects_mismatched_device_ordinal_cpu(monkeypatch) -> None:
    """SubspaceSteeringState.run rejects tensors whose CUDA ordinal differs from the compiled carrier."""
    q = SubspaceSteeringQuery(
        hidden_dim=768, rank=1, dtype_code="bf16", vec_aligned=True
    )
    key = mod.FusedSubspaceSteeringKey(
        device_ordinal=1,
        hidden_dim=768,
        rank=1,
        dtype_code="bf16",
        vec_aligned=True,
        use_pdl=False,
    )
    state = SubspaceSteeringState(
        query=q, carrier=mod.CompiledSubspaceSteering(key, Mock())
    )

    class _FakeCudaTensor:
        def __init__(self, device_index: int, dtype: torch.dtype):
            self.device = torch.device("cuda", device_index)
            self.dtype = dtype

    fake_x = _FakeCudaTensor(0, torch.bfloat16)
    fake_basis = _FakeCudaTensor(0, torch.float32)
    fake_scale = _FakeCudaTensor(0, torch.float32)
    with monkeypatch.context() as mp:
        mp.setattr(
            mod,
            "_validate_inputs",
            lambda **kwargs: (
                fake_x,
                2,
                768,
                1,
                1,
                0,
                fake_scale,
                (1.0, 1.0, 1.0, 1.0),
            ),
        )
        with pytest.raises(ValueError, match="does not match prepared"):
            state.run(fake_x, fake_basis, fake_scale)  # type: ignore[arg-type]


@pytest.mark.skipif(not is_supported(), reason="requires SM120/SM121 CUDA GPU")
@torch.no_grad()
def test_gpu_pdl_early_release_basis_and_x_producer_chain() -> None:
    """Verify use_pdl=True waits for a delayed early-release producer writing BOTH x and basis."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Float32, Int32
    import cutlass.cute as cute
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass._mlir.dialects import llvm
    from b12x._lib.utils.device import current_cuda_stream

    @dsl_user_op
    def _nanosleep_u32(ns, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [Int32(ns).ir_value(loc=loc, ip=ip)],
            "nanosleep.u32 $0;",
            "r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    class _EarlyReleaseXBasisProducer:
        @cute.jit
        def __call__(
            self,
            src_x,
            dst_x,
            src_basis,
            dst_basis,
            n_x,
            n_b,
            stream,
        ):
            n_max = n_x if n_x >= n_b else n_b
            self.kernel(src_x, dst_x, src_basis, dst_basis, n_x, n_b).launch(
                grid=((n_max + Int32(255)) // Int32(256), 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            src_x,
            dst_x,
            src_basis,
            dst_basis,
            n_x,
            n_b,
        ):
            # Release dependent grid immediately BEFORE sleeping and BEFORE storing x and basis.
            cute.arch.griddepcontrol_launch_dependents()
            for _ in cutlass.range_constexpr(8):
                _nanosleep_u32(Int32(1_000_000))
            idx = Int32(cute.arch.block_idx()[0]) * Int32(256) + Int32(
                cute.arch.thread_idx()[0]
            )
            if idx < n_x:
                dst_x[idx] = src_x[idx]
            if idx < n_b:
                dst_basis[idx] = src_basis[idx]

    device = torch.device("cuda", torch.cuda.current_device())
    clear_caches()
    hidden_dim = 4096
    rank = 4
    rows = 4
    gen = torch.Generator(device="cpu").manual_seed(4242)
    src_x_2d = torch.randn((rows, hidden_dim), generator=gen, dtype=torch.bfloat16).to(
        device
    )
    adv = _make_adversarial_bits_row(hidden_dim, torch.bfloat16).to(device)
    src_x_2d[1] = adv
    src_x_2d[3] = adv.flip(0)
    src_basis_2d = _make_orthonormal_basis(rank, hidden_dim, seed=777, device=device)

    dst_x = torch.zeros_like(src_x_2d)
    dst_basis = torch.zeros_like(src_basis_2d)
    out = torch.empty_like(src_x_2d)
    scale = torch.tensor([1.0, -0.0, 0.75, 0.0], dtype=torch.float32, device=device)
    strength = torch.tensor([1.0, 0.5, 1.25, -0.75], dtype=torch.float32, device=device)

    src_x_flat = src_x_2d.view(-1)
    dst_x_flat = dst_x.view(-1)
    src_b_flat = src_basis_2d.view(-1)
    dst_b_flat = dst_basis.view(-1)

    producer = cute.compile(
        _EarlyReleaseXBasisProducer(),
        cute.runtime.from_dlpack(src_x_flat, assumed_align=16),
        cute.runtime.from_dlpack(dst_x_flat, assumed_align=16),
        cute.runtime.from_dlpack(src_b_flat, assumed_align=16),
        cute.runtime.from_dlpack(dst_b_flat, assumed_align=16),
        Int32(src_x_flat.numel()),
        Int32(src_b_flat.numel()),
        current_cuda_stream(),
    )
    compile_fused_subspace_steering(
        hidden_dim=hidden_dim,
        rank=rank,
        dtype=torch.bfloat16,
        vec_aligned=True,
        use_pdl=True,
        device=device,
    )

    ref = fused_subspace_steering_reference(
        src_x_2d, src_basis_2d, scale, strength=strength
    )

    def _run_chain(stream_cu: cuda.CUstream) -> None:
        producer(
            cute.runtime.from_dlpack(src_x_flat, assumed_align=16),
            cute.runtime.from_dlpack(dst_x_flat, assumed_align=16),
            cute.runtime.from_dlpack(src_b_flat, assumed_align=16),
            cute.runtime.from_dlpack(dst_b_flat, assumed_align=16),
            Int32(src_x_flat.numel()),
            Int32(src_b_flat.numel()),
            stream_cu,
        )
        fused_subspace_steering(
            dst_x, dst_basis, scale, strength=strength, out=out, use_pdl=True
        )

    # Eager execution with zeroed destination buffers before launch.
    dst_x.zero_()
    dst_basis.zero_()
    out.fill_(float("nan"))
    _run_chain(current_cuda_stream())
    torch.cuda.synchronize(device)
    assert torch.equal(out[1].view(torch.uint16), src_x_2d[1].view(torch.uint16))
    assert torch.equal(out[3].view(torch.uint16), src_x_2d[3].view(torch.uint16))
    torch.testing.assert_close(out[0], ref[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out[2], ref[2], atol=2e-2, rtol=2e-2)

    # CUDA Graph replay x3, mutating src_basis & zeroing dst_x/dst_basis between replays.
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=replay_stream):
            _run_chain(current_cuda_stream())
        replay_stream.synchronize()

        for step in range(3):
            fresh_basis = _make_orthonormal_basis(
                rank, hidden_dim, seed=900 + step, device=device
            )
            src_basis_2d.copy_(fresh_basis)
            dst_x.zero_()
            dst_basis.zero_()
            out.fill_(float("nan"))
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()

            step_ref = fused_subspace_steering_reference(
                src_x_2d, fresh_basis, scale, strength=strength
            )
            assert torch.equal(
                out[1].view(torch.uint16), src_x_2d[1].view(torch.uint16)
            )
            assert torch.equal(
                out[3].view(torch.uint16), src_x_2d[3].view(torch.uint16)
            )
            torch.testing.assert_close(out[0], step_ref[0], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(out[2], step_ref[2], atol=2e-2, rtol=2e-2)
    finally:
        graph.reset()
