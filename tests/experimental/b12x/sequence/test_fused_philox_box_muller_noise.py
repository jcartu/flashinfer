# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and SM120 GPU tests for ``b12x.sequence._fused_philox_box_muller_noise``."""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

import b12x.sequence._fused_philox_box_muller_noise as mod
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    ProgramKey,
    evict_planning_artifacts,
    observe_programs,
    plan_compilations,
    retain_compiled_programs,
)
from b12x._lib.program_cache import evict_unretained
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.sequence._fused_philox_box_muller_noise import (
    FusedPhiloxBoxMullerNoiseKernel,
    MAX_GRID_X,
    MAX_GRID_Y,
    MAX_STREAM_ID,
    PHILOX_M4x32_0,
    PHILOX_M4x32_1,
    PHILOX_ROUNDS,
    PHILOX_W32_0,
    PHILOX_W32_1,
    _validate_runtime_tensors,
    clear_caches,
    compile_fused_philox_box_muller_noise,
    compute_launch_grid,
    fused_philox_box_muller_noise,
    fused_philox_box_muller_noise_reference,
    is_supported,
    philox4x32_10_u32_reference,
    u32_to_open_u01_f32_reference,
)
import benchmarks.experimental.b12x.bench_fused_philox_box_muller_noise as bench_mod
import benchmarks.experimental.b12x.common as bench_common

# Independent pure-Python arbitrary-precision oracle (no PyTorch arithmetic).
_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF
_INV_2POW32 = 2.0**-32
_MAX_OPEN_U_F32 = float(torch.tensor(1.0 - 2.0**-24, dtype=torch.float32).item())


def _f32(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).item())


def _oracle_philox4x32_10(
    c0: int, c1: int, c2: int, c3: int, k0: int, k1: int
) -> tuple[int, int, int, int]:
    x0, x1, x2, x3 = c0 & _MASK32, c1 & _MASK32, c2 & _MASK32, c3 & _MASK32
    rk0, rk1 = k0 & _MASK32, k1 & _MASK32
    for _ in range(PHILOX_ROUNDS):
        p0 = PHILOX_M4x32_0 * x0
        p1 = PHILOX_M4x32_1 * x2
        hi0, lo0 = (p0 >> 32) & _MASK32, p0 & _MASK32
        hi1, lo1 = (p1 >> 32) & _MASK32, p1 & _MASK32
        x0, x1, x2, x3 = hi1 ^ x1 ^ rk0, lo1, hi0 ^ x3 ^ rk1, lo0
        rk0 = (rk0 + PHILOX_W32_0) & _MASK32
        rk1 = (rk1 + PHILOX_W32_1) & _MASK32
    return (x0, x1, x2, x3)


def _oracle_open_u01_f32(r: int) -> float:
    u = _f32(((r & _MASK32) + 0.5) * _INV_2POW32)
    return min(u, _MAX_OPEN_U_F32)


def _oracle_noise_batch(
    seeds: list[int], elements_per_batch: int, stream_id: int
) -> torch.Tensor:
    rows: list[list[float]] = []
    quads = (elements_per_batch + 3) // 4
    for seed in seeds:
        s_u64 = seed & _MASK64
        k0 = s_u64 & _MASK32
        k1 = (s_u64 >> 32) & _MASK32
        row: list[float] = []
        for q in range(quads):
            r0, r1, r2, r3 = _oracle_philox4x32_10(q, 0, stream_id, 0, k0, k1)
            u0 = _oracle_open_u01_f32(r0)
            u1 = _oracle_open_u01_f32(r1)
            u2 = _oracle_open_u01_f32(r2)
            u3 = _oracle_open_u01_f32(r3)
            rad0 = math.sqrt(max(-2.0 * math.log(u0), 0.0))
            theta0 = 2.0 * math.pi * u1
            rad2 = math.sqrt(max(-2.0 * math.log(u2), 0.0))
            theta2 = 2.0 * math.pi * u3
            row.extend(
                (
                    rad0 * math.cos(theta0),
                    rad0 * math.sin(theta0),
                    rad2 * math.cos(theta2),
                    rad2 * math.sin(theta2),
                )
            )
        rows.append(row[:elements_per_batch])
    return torch.tensor(rows, dtype=torch.float32)


def _require_sm12x() -> torch.device:
    if not torch.cuda.is_available() or not is_supported():
        pytest.skip("SM120/SM121 CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


# ---------------------------------------------------------------------------
# CPU tests (run under CUDA_VISIBLE_DEVICES="" and on SM120 GPU hosts)
# ---------------------------------------------------------------------------


def test_philox4x32_10_known_answer_vectors_cpu() -> None:
    """Verify exact Random123 Philox4x32-10 Known Answer Test (KAT) vectors."""
    kat_cases = (
        # All zeros
        ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        # All ones (exercises unsigned high-bit multiplies and key carries)
        (
            (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
            (0xFFFFFFFF, 0xFFFFFFFF),
            (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
        ),
        # Pi digits (canonical Random123 KAT)
        (
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xA4093822, 0x299F31D0),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    )
    c0 = torch.tensor([c[0][0] for c in kat_cases], dtype=torch.int64)
    c1 = torch.tensor([c[0][1] for c in kat_cases], dtype=torch.int64)
    c2 = torch.tensor([c[0][2] for c in kat_cases], dtype=torch.int64)
    c3 = torch.tensor([c[0][3] for c in kat_cases], dtype=torch.int64)
    k0 = torch.tensor([c[1][0] for c in kat_cases], dtype=torch.int64)
    k1 = torch.tensor([c[1][1] for c in kat_cases], dtype=torch.int64)

    r0, r1, r2, r3 = philox4x32_10_u32_reference(c0, c1, c2, c3, k0, k1)
    for idx, (ctr, key, expected) in enumerate(kat_cases):
        got_ref = (
            int(r0[idx].item()),
            int(r1[idx].item()),
            int(r2[idx].item()),
            int(r3[idx].item()),
        )
        got_oracle = _oracle_philox4x32_10(*ctr, *key)
        assert got_ref == expected
        assert got_oracle == expected


def test_unsigned_high_halves_seeds_counters_and_streams_cpu() -> None:
    """Negative int64 seeds, high-bit counters, and high-bit streams use unsigned halves."""
    # Exercise bit 31 and bit 63 set in keys, counters, and stream_id.
    high_counters = (0x80000000, 0x9BB5C0AD, 0xC0000001, 0xFFFFFFFF)
    high_keys = (
        (0x80000000, 0x80000000),
        (0x00000000, 0x80000000),
        (0xFFFFFFFF, 0x80000001),
        (0xDEADBEEF, 0xCAFEBABE),
    )
    c0 = torch.tensor(high_counters, dtype=torch.int64)
    c1 = torch.zeros_like(c0)
    c2 = torch.tensor(
        [0x80000000, 0xFFFFFFFF, 0xABCD1234, 0x80000001], dtype=torch.int64
    )
    c3 = torch.zeros_like(c0)
    k0 = torch.tensor([k[0] for k in high_keys], dtype=torch.int64)
    k1 = torch.tensor([k[1] for k in high_keys], dtype=torch.int64)

    r0, r1, r2, r3 = philox4x32_10_u32_reference(c0, c1, c2, c3, k0, k1)
    for i in range(len(high_counters)):
        expected = _oracle_philox4x32_10(
            high_counters[i], 0, int(c2[i].item()), 0, high_keys[i][0], high_keys[i][1]
        )
        assert (
            int(r0[i].item()),
            int(r1[i].item()),
            int(r2[i].item()),
            int(r3[i].item()),
        ) == expected

    # Signed int64 seeds whose high 32-bit half has sign bit set (negative int64).
    seed_vals = [-1, -(1 << 63), -(1 << 32), 0x80000000, (1 << 63) - 1, 0]
    seeds = torch.tensor(seed_vals, dtype=torch.int64)
    for stream_id in (0, 0x80000000, 0xFFFFFFFF):
        got = fused_philox_box_muller_noise_reference(
            seeds=seeds,
            shape=(len(seed_vals), 17),
            dtype=torch.float32,
            stream_id=stream_id,
        )
        expected = _oracle_noise_batch(seed_vals, 17, stream_id)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
        assert bool(torch.isfinite(got).all().item())


def test_open_interval_endpoints_strictly_open_after_fp32_rounding_cpu() -> None:
    """Round midpoints once and keep the upper endpoint strictly below one."""
    critical_r = torch.tensor(
        [
            0,
            1,
            (1 << 23) - 1,
            1 << 23,
            (1 << 24) - 1,
            1 << 24,
            (1 << 24) + 1,
            (1 << 31) + 128,
            0x7FFFFFFF,
            0x80000000,
            0xFFFFFF7E,
            0xFFFFFF7F,
            0xFFFFFF80,
            0xFFFFFFFE,
            0xFFFFFFFF,
        ],
        dtype=torch.int64,
    )
    u = u32_to_open_u01_f32_reference(critical_r)
    assert u.tolist() == [_oracle_open_u01_f32(int(r)) for r in critical_r]
    assert u.dtype == torch.float32
    assert bool((u > 0.0).all().item()), f"closed lower endpoint: {u}"
    assert bool((u < 1.0).all().item()), (
        f"closed upper endpoint after FP32 rounding: {u}"
    )
    assert float(u[0].item()) == 2.0**-33
    assert float(u[-1].item()) == _MAX_OPEN_U_F32
    assert (
        float(u[-3].item()) == _MAX_OPEN_U_F32
    )  # 0xFFFFFF80 would round to 1.0 without clamp

    # Verify Box-Muller stays finite with strictly positive radius on all extreme pairs.
    endpoints = u[torch.tensor([0, len(critical_r) - 1])]
    for i in range(2):
        for j in range(2):
            u0 = endpoints[i]
            u1 = endpoints[j]
            neg2_ln = -2.0 * torch.log(u0)
            assert float(neg2_ln.item()) > 0.0
            rad = torch.sqrt(neg2_ln)
            z0 = rad * torch.cos(2.0 * math.pi * u1)
            z1 = rad * torch.sin(2.0 * math.pi * u1)
            assert math.isfinite(float(z0.item())) and math.isfinite(float(z1.item()))
            assert float(rad.item()) > 0.0


def test_distinct_streams_seeds_batched_odd_tails_and_empty_cpu() -> None:
    """Verify distinct streams, batch independence, cross-dtype consistency, odd tails, and empty shapes."""
    seeds = torch.tensor([11, -22, 33, -(1 << 62)], dtype=torch.int64)
    out_s0 = fused_philox_box_muller_noise_reference(
        seeds=seeds, shape=(4, 19), dtype=torch.float32, stream_id=0
    )
    out_s1 = fused_philox_box_muller_noise_reference(
        seeds=seeds, shape=(4, 19), dtype=torch.float32, stream_id=1
    )
    out_shigh = fused_philox_box_muller_noise_reference(
        seeds=seeds, shape=(4, 19), dtype=torch.float32, stream_id=0xFFFFFFFF
    )
    assert not torch.equal(out_s0, out_s1)
    assert not torch.equal(out_s0, out_shigh)
    assert not torch.equal(out_s1, out_shigh)

    # Batch rows match individual B=1 calls bit-for-bit.
    for b in range(4):
        single = fused_philox_box_muller_noise_reference(
            seeds=seeds[b : b + 1], shape=(1, 19), dtype=torch.float32, stream_id=0
        )
        assert torch.equal(out_s0[b : b + 1], single)

    # Odd and non-multiple-of-4/8 tails across FP32, BF16, FP16.
    for shape in (
        (3, 1),
        (3, 2),
        (3, 3),
        (3, 5),
        (3, 7),
        (3, 9),
        (3, 11),
        (2, 1, 3, 5),
    ):
        b_seeds = torch.tensor(
            [101 + i * 17 for i in range(shape[0])], dtype=torch.int64
        )
        fp32 = fused_philox_box_muller_noise_reference(
            seeds=b_seeds, shape=shape, dtype=torch.float32, stream_id=5
        )
        bf16 = fused_philox_box_muller_noise_reference(
            seeds=b_seeds, shape=shape, dtype=torch.bfloat16, stream_id=5
        )
        fp16 = fused_philox_box_muller_noise_reference(
            seeds=b_seeds, shape=shape, dtype=torch.float16, stream_id=5
        )
        elems = math.prod(shape[1:])
        oracle = _oracle_noise_batch(b_seeds.tolist(), elems, 5).reshape(shape)
        torch.testing.assert_close(fp32, oracle, atol=1e-5, rtol=1e-5)
        assert torch.equal(bf16, fp32.to(torch.bfloat16))
        assert torch.equal(fp16, fp32.to(torch.float16))

        # Prefix invariance: shorter extent matches prefix of longer extent bit-for-bit.
        wider = fused_philox_box_muller_noise_reference(
            seeds=b_seeds,
            shape=(shape[0], elems + 19),
            dtype=torch.float32,
            stream_id=5,
        )
        assert torch.equal(fp32.reshape(shape[0], elems), wider[:, :elems])

    # Empty batch and empty spatial shapes.
    empty_b = fused_philox_box_muller_noise_reference(
        seeds=torch.empty((0,), dtype=torch.int64),
        shape=(0, 16, 128, 128),
        dtype=torch.bfloat16,
    )
    assert empty_b.shape == (0, 16, 128, 128) and empty_b.dtype == torch.bfloat16
    empty_spatial = fused_philox_box_muller_noise_reference(
        seeds=torch.tensor([1, 2], dtype=torch.int64),
        shape=(2, 0, 16, 16),
        dtype=torch.float16,
    )
    assert (
        empty_spatial.shape == (2, 0, 16, 16) and empty_spatial.dtype == torch.float16
    )


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 16, 128, 128), torch.float32),
        ((1, 16, 128, 128), torch.bfloat16),
        ((1, 16, 128, 128), torch.float16),
        ((1, 16, 96, 160), torch.bfloat16),
        ((1, 64, 64, 64), torch.bfloat16),
        ((1, 64, 128, 128), torch.bfloat16),
        ((2, 16, 128, 128), torch.bfloat16),
        ((4, 64, 64, 64), torch.bfloat16),
    ],
)
def test_realistic_target_shapes_reference_and_benchmark_unfused_cpu(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    """Invoke both reference and benchmark _unfused helpers on realistic target diffusion shapes."""
    seeds = torch.tensor(
        [0x13579BDF2468ACE0 - b * 99991 for b in range(shape[0])], dtype=torch.int64
    )
    ref = fused_philox_box_muller_noise_reference(
        seeds=seeds, shape=shape, dtype=dtype, stream_id=3
    )
    unfused_out = torch.empty(shape, dtype=dtype)
    bench_mod._unfused_philox_box_muller_noise(
        seeds=seeds, out=unfused_out, stream_id=3
    )
    assert torch.equal(unfused_out, ref)
    f32 = ref.float()
    assert bool(torch.isfinite(f32).all().item())
    # Standard normal distribution moments on >= 245k samples.
    mean = float(f32.mean().item())
    std = float(f32.std().item())
    assert abs(mean) < 0.02, f"mean out of range for {shape} {dtype}: {mean}"
    assert abs(std - 1.0) < 0.02, f"std out of range for {shape} {dtype}: {std}"


def test_benchmark_unfused_no_cross_row_sentinel_overrun_cpu() -> None:
    """Sliced batch-strided output leaves trailing sentinel columns untouched."""
    for dtype, width in ((torch.float32, 5), (torch.bfloat16, 11), (torch.float16, 7)):
        backing = torch.full((3, width + 5), 777.0, dtype=dtype)
        sliced = backing[:, :width]
        seeds = torch.tensor([-1, 0, 42], dtype=torch.int64)
        bench_mod._unfused_philox_box_muller_noise(
            seeds=seeds, out=sliced, stream_id=0x80000001
        )
        ref = fused_philox_box_muller_noise_reference(
            seeds=seeds, shape=(3, width), dtype=dtype, stream_id=0x80000001
        )
        assert torch.equal(sliced, ref)
        assert bool((backing[:, width:] == 777.0).all().item())


def test_strict_validation_and_scalar_aliases_cpu() -> None:
    """Strict int/bool validation and alias/self-overlap rejection on CPU."""
    with pytest.raises(TypeError, match="fast_math"):
        FusedPhiloxBoxMullerNoiseKernel(out_dtype=torch.float32, fast_math=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="use_pdl"):
        FusedPhiloxBoxMullerNoiseKernel(out_dtype=torch.float32, use_pdl=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="out_dtype"):
        FusedPhiloxBoxMullerNoiseKernel(out_dtype=torch.float64)
    with pytest.raises(TypeError, match="batch_size"):
        compute_launch_grid(
            batch_size=True, elements_per_batch=16, out_dtype=torch.float32
        )  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="elements_per_batch"):
        compute_launch_grid(
            batch_size=1, elements_per_batch=False, out_dtype=torch.float32
        )  # type: ignore[arg-type]

    seeds = torch.tensor([1, 2], dtype=torch.int64)
    out = torch.empty((2, 8), dtype=torch.float32)
    with pytest.raises(TypeError, match="stream_id"):
        fused_philox_box_muller_noise(seeds=seeds, out=out, stream_id=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stream_id"):
        fused_philox_box_muller_noise(seeds=seeds, out=out, stream_id=-1)
    with pytest.raises(ValueError, match="stream_id"):
        fused_philox_box_muller_noise(seeds=seeds, out=out, stream_id=MAX_STREAM_ID + 1)
    with pytest.raises(ValueError, match="CUDA tensor"):
        fused_philox_box_muller_noise(seeds=seeds, out=out)
    with pytest.raises(TypeError, match="shape"):
        fused_philox_box_muller_noise_reference(
            seeds=seeds,
            shape=(True, 8),
            dtype=torch.float32,  # type: ignore[arg-type]
        )

    # Alias detection: seeds and out sharing storage (exact and partial cross-dtype).
    shared = torch.zeros((4,), dtype=torch.int64)
    aliased_out = shared.view(torch.float32).reshape(2, 4)
    with pytest.raises(ValueError, match="overlap"):
        _validate_runtime_tensors(seeds=shared[:2], out=aliased_out, require_cuda=False)
    partial_out = shared[1:].view(torch.bfloat16).reshape(2, 6)
    with pytest.raises(ValueError, match="overlap"):
        _validate_runtime_tensors(seeds=shared[:2], out=partial_out, require_cuda=False)

    # Self-overlapping scalar/row broadcasts on out MUST be rejected.
    with pytest.raises(ValueError, match="batch stride"):
        _validate_runtime_tensors(
            seeds=seeds,
            out=torch.empty((1, 8), dtype=torch.float32).expand(2, 8),
            require_cuda=False,
        )
    with pytest.raises(ValueError, match="batch stride"):
        _validate_runtime_tensors(
            seeds=seeds,
            out=torch.empty((1,), dtype=torch.float32).expand(2),
            require_cuda=False,
        )
    with pytest.raises(ValueError, match="inner dimensions"):
        _validate_runtime_tensors(
            seeds=seeds,
            out=torch.empty((2, 1, 4), dtype=torch.float32).expand(2, 3, 4),
            require_cuda=False,
        )

    # Valid scalar-expanded 1-element out (size-1 dims may have stride 0) and
    # valid read-only 0-stride broadcasted seeds when disjoint from out.
    b1, e1, bs1, ss1 = _validate_runtime_tensors(
        seeds=torch.tensor(42, dtype=torch.int64).expand(1),
        out=torch.empty((), dtype=torch.float32).expand(1, 1, 1, 1),
        require_cuda=False,
    )
    assert (b1, e1, bs1, ss1) == (1, 1, 1, 0)

    b4, e4, bs4, ss4 = _validate_runtime_tensors(
        seeds=torch.tensor(42, dtype=torch.int64).expand(4),
        out=torch.empty((4, 8), dtype=torch.bfloat16),
        require_cuda=False,
    )
    assert (b4, e4, bs4, ss4) == (4, 8, 8, 0)

    # Disjoint 0-stride seeds overlapping out MUST still be rejected.
    scalar_backing = torch.zeros((2,), dtype=torch.int64)
    with pytest.raises(ValueError, match="overlap"):
        _validate_runtime_tensors(
            seeds=scalar_backing[:1].expand(2),
            out=scalar_backing.view(torch.float32).reshape(2, 2),
            require_cuda=False,
        )


def test_is_supported_device_validation_and_delegation_cpu(monkeypatch) -> None:
    """Validate is_supported on both simulated CPU-only and simulated 2-GPU hosts."""
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: False)
        mp.setattr(torch.cuda, "device_count", lambda: 0)
        mp.setattr(mod, "default_is_supported", lambda device=None: False)
        for valid_dev in (
            None,
            0,
            "cuda",
            "cuda:0",
            torch.device("cuda"),
            torch.device("cuda:0"),
        ):
            assert is_supported(valid_dev) is False

    seen: list[object] = []

    def _recording_default(device=None) -> bool:
        seen.append(device)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "device_count", lambda: 2)
        mp.setattr(mod, "default_is_supported", _recording_default)

        for valid_dev in (
            None,
            0,
            1,
            "cuda",
            "cuda:0",
            "cuda:1",
            torch.device("cuda"),
            torch.device("cuda:1"),
        ):
            assert is_supported(valid_dev) is True
        assert len(seen) == 8

        seen.clear()
        invalid_devices = (
            True,
            False,
            -1,
            2,
            128,
            256,
            10**20,
            1.5,
            "cpu",
            "mps",
            "",
            "cuda:",
            "cuda:2",
            "cuda:128",
            "cuda:256",
            "cuda:512",
            "cuda:00",
            "cuda:01",
            "cuda:+0",
            "cuda:-1",
            "cuda:0\n",
            " cuda:0",
            "cuda:0 ",
            "cuda:abc",
            "cuda:" + "9" * 5000,
            "cuda:\u0660",
            torch.device("cpu"),
            torch.device("cuda", 2),
        )
        for bad_dev in invalid_devices:
            assert is_supported(bad_dev) is False, f"should reject {bad_dev!r}"
        assert seen == [], f"invalid devices should never delegate: {seen}"

    # compile_fused_philox_box_muller_noise rejects wraparound/malformed devices pre-torch.device.
    for bad_str in ("cuda:256", "cuda:128", "cuda:00", "cuda:0\n", "cpu"):
        with pytest.raises(ValueError):
            compile_fused_philox_box_muller_noise(device=bad_str)
    for bad_bool in (True, False):
        with pytest.raises(TypeError):
            compile_fused_philox_box_muller_noise(device=bad_bool)  # type: ignore[arg-type]


def test_dynamic_grid_cache_single_entry_record_and_eviction_cpu(monkeypatch) -> None:
    """Verify dynamic grid_x, cache-size == 1, cache-hit recording, eviction, and freeze guard."""
    clear_caches()
    try:
        # Dynamic grid_x / grid_y across target diffusion shapes and extreme sizes.
        expected_grids = {
            (1, 16 * 128 * 128): (256, 1),
            (1, 16 * 96 * 160): (240, 1),
            (1, 64 * 64 * 64): (256, 1),
            (1, 64 * 128 * 128): (1024, 1),
            (2, 16 * 128 * 128): (256, 2),
            (4, 64 * 128 * 128): (1024, 4),
            (3, 7): (1, 3),
        }
        for (b, e), want in expected_grids.items():
            assert (
                compute_launch_grid(
                    batch_size=b, elements_per_batch=e, out_dtype=torch.bfloat16
                )
                == want
            )
        assert compute_launch_grid(
            batch_size=100_000, elements_per_batch=1 << 28, out_dtype=torch.float32
        ) == (MAX_GRID_X, MAX_GRID_Y)

        compile_calls: list[object] = []
        prog_key = ProgramKey("cute", "philox-box-muller-test-key", "philox_noise")

        def _fake_compile(*args, **kwargs):
            compile_calls.append(kwargs.get("compile_spec"))
            return CompiledCuTeProgram(Mock(name="exec"), prog_key)

        with monkeypatch.context() as mp:
            mp.setattr(mod, "b12x_compile", _fake_compile)
            mp.setattr(mod, "load_programs", lambda p: p)
            mp.setattr(mod, "current_cuda_stream", lambda: object())
            mp.setattr(torch.cuda, "device", lambda dev: nullcontext())
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
            mp.setattr(torch.cuda, "is_available", lambda: False)

            # Compile once; subsequent lookups across varying shapes hit the single entry.
            first = compile_fused_philox_box_muller_noise(
                out_dtype=torch.bfloat16, fast_math=False, use_pdl=True, device="cuda:0"
            )
            assert len(compile_calls) == 1
            assert len(mod._PROGRAM_CACHE) == 1

            # Cache HIT inside observe_programs() MUST record the program key.
            with observe_programs() as observed:
                second = compile_fused_philox_box_muller_noise(
                    out_dtype=torch.bfloat16,
                    fast_math=False,
                    use_pdl=True,
                    device="cuda:0",
                )
            assert second is first
            assert len(compile_calls) == 1
            assert prog_key in observed

            # Cache HIT inside plan_compilations() MUST record the program key.
            with plan_compilations() as planned:
                third = compile_fused_philox_box_muller_noise(
                    out_dtype=torch.bfloat16,
                    fast_math=False,
                    use_pdl=True,
                    device="cuda:0",
                )
            assert third is first
            assert prog_key in planned

            # Cache HIT succeeds under kernel_resolution_guard (frozen), while a MISS fails closed.
            with kernel_resolution_guard("test-freeze"):
                assert (
                    compile_fused_philox_box_muller_noise(
                        out_dtype=torch.bfloat16,
                        fast_math=False,
                        use_pdl=True,
                        device="cuda:0",
                    )
                    is first
                )
                with pytest.raises(KernelResolutionFrozenError):
                    compile_fused_philox_box_muller_noise(
                        out_dtype=torch.float32,
                        fast_math=False,
                        use_pdl=False,
                        device="cuda:0",
                    )

            # Capture-time cache MISS fails closed with RuntimeError.
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            with pytest.raises(RuntimeError, match="CUDA Graph capture"):
                compile_fused_philox_box_muller_noise(
                    out_dtype=torch.float16,
                    fast_math=False,
                    use_pdl=False,
                    device="cuda:0",
                )
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

            # Retention protects cached entry; dropping retention allows evict_unretained.
            with retain_compiled_programs():
                compile_fused_philox_box_muller_noise(
                    out_dtype=torch.bfloat16,
                    fast_math=False,
                    use_pdl=True,
                    device="cuda:0",
                )
                assert evict_unretained(frozenset()) == 0
                assert len(mod._PROGRAM_CACHE) == 1
            assert evict_unretained(frozenset()) >= 1
            assert len(mod._PROGRAM_CACHE) == 0

            # Planning artifact eviction drops unresolved DeferredCuTeKernel from _PROGRAM_CACHE.
            def _fake_deferred_compile(*args, **kwargs):
                return DeferredCuTeKernel(prog_key, "test-memory-key")

            mp.setattr(mod, "b12x_compile", _fake_deferred_compile)
            with plan_compilations() as deferred_planned:
                d1 = compile_fused_philox_box_muller_noise(
                    out_dtype=torch.float32,
                    fast_math=False,
                    use_pdl=False,
                    device="cuda:0",
                )
                d2 = compile_fused_philox_box_muller_noise(
                    out_dtype=torch.float32,
                    fast_math=False,
                    use_pdl=False,
                    device="cuda:0",
                )
                assert d2 is d1
            assert prog_key in deferred_planned
            assert len(mod._PROGRAM_CACHE) == 1
            assert evict_planning_artifacts((prog_key,)) >= 1
            assert len(mod._PROGRAM_CACHE) == 0
    finally:
        clear_caches()


@pytest.mark.parametrize(
    ("out_dtype", "fast_math", "use_pdl"),
    [
        (torch.bfloat16, False, False),
        (torch.bfloat16, False, True),
        (torch.bfloat16, True, True),
        (torch.float16, False, False),
        (torch.float32, False, True),
    ],
)
def test_offline_sm120_compile_cpu(
    tmp_path: Path, out_dtype: torch.dtype, fast_math: bool, use_pdl: bool
) -> None:
    """Lower FusedPhiloxBoxMullerNoiseKernel offline for sm_120a without GPU hardware."""
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Int32, Int64, Uint32
    import cutlass.cute as cute
    from b12x._lib.utils.pointers import make_ptr

    entry = FusedPhiloxBoxMullerNoiseKernel(
        out_dtype=out_dtype,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )
    out_cute_dtype = (
        cutlass.Float32
        if out_dtype == torch.float32
        else (cutlass.BFloat16 if out_dtype == torch.bfloat16 else cutlass.Float16)
    )
    elem_align = 4 if out_dtype == torch.float32 else 2
    fake_seeds = make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8)
    fake_out = make_ptr(
        out_cute_dtype, 16, cute.AddressSpace.gmem, assumed_align=elem_align
    )
    dump_dir = (
        tmp_path
        / f"ptx_{str(out_dtype).split('.')[-1]}_fm{int(fast_math)}_pdl{int(use_pdl)}"
    )
    dump_dir.mkdir(parents=True, exist_ok=True)
    compiled = cute.compile(
        entry,
        fake_seeds,
        fake_out,
        Int32(1),
        Int64(16),
        Int64(16),
        Int64(1),
        Uint32(0),
        Int32(1),
        Int32(1),
        cuda.CUstream(0),
        options=f"--gpu-arch=sm_120a --keep-ptx --dump-dir {dump_dir}",
        no_jit_engine=True,
    )
    assert compiled is not None
    ptx_files = sorted(dump_dir.glob("*.ptx"))
    assert ptx_files, f"Expected dumped PTX in {dump_dir}"
    ptx_text = "\n".join(f.read_text(encoding="utf-8") for f in ptx_files)
    assert ".target sm_120a" in ptx_text
    if use_pdl:
        assert "griddepcontrol.wait" in ptx_text
        assert "griddepcontrol.launch_dependents" in ptx_text


def test_benchmark_dry_run_json_out_and_no_gpu_queries_cpu(
    monkeypatch, tmp_path: Path
) -> None:
    """Dry-run creates nested JSON parent dirs and never invokes GPU query helpers."""

    def _forbid_gpu(*args, **kwargs):
        raise AssertionError("GPU helper must not be called during --dry-run")

    json_path = tmp_path / "absent_parent" / "nested" / "dry_report.json"
    assert not json_path.parent.exists()

    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "current_device", _forbid_gpu)
        mp.setattr(torch.cuda, "get_device_properties", _forbid_gpu)
        mp.setattr(bench_common, "resolve_l2_flush_bytes", _forbid_gpu)
        mp.setattr(bench_common, "make_l2_flush_fn", _forbid_gpu)
        mp.setattr(bench_common, "require_sm120", _forbid_gpu)
        mp.setattr(bench_common, "get_hardware_info", _forbid_gpu)

        report = bench_mod.main(
            ["--dry-run", "--warmup", "0", "--json-out", str(json_path)]
        )

    assert json_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed == report
    assert parsed["mode"] == "dry-run"
    assert parsed["fast_math"] is False
    assert parsed["l2_flush_bytes"] is None
    assert parsed["repeats_per_graph"] == 1
    assert bench_mod._resolve_repeats_per_graph("cold", 0) == 1
    assert bench_mod._resolve_repeats_per_graph("warm", 0) == 16
    assert bench_mod._resolve_repeats_per_graph("warm", 8) == 8
    shapes = {tuple(row["shape"]) for row in parsed["cases"]}
    for required_shape in (
        (1, 16, 128, 128),
        (1, 16, 96, 160),
        (1, 64, 64, 64),
        (1, 64, 128, 128),
        (2, 16, 128, 128),
        (4, 16, 128, 128),
    ):
        assert required_shape in shapes


# ---------------------------------------------------------------------------
# SM120 GPU tests (auto-skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_gpu_parity_and_single_cache_entry_across_shapes(
    dtype: torch.dtype, use_pdl: bool
) -> None:
    device = _require_sm12x()
    clear_caches()
    shapes = (
        (1, 16, 128, 128),
        (1, 16, 96, 160),
        (1, 64, 64, 64),
        (1, 64, 128, 128),
        (2, 16, 128, 128),
        (4, 64, 64, 64),
    )
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    for idx, shape in enumerate(shapes):
        seeds = torch.tensor(
            [-1 - idx * 31 - b * 997 for b in range(shape[0])],
            dtype=torch.int64,
            device=device,
        )
        out = torch.empty(shape, dtype=dtype, device=device)
        fused_philox_box_muller_noise(
            seeds=seeds, out=out, stream_id=idx, fast_math=False, use_pdl=use_pdl
        )
        ref = fused_philox_box_muller_noise_reference(
            seeds=seeds, shape=shape, dtype=dtype, stream_id=idx
        )
        torch.cuda.synchronize(device)
        assert bool(torch.isfinite(out.float()).all().item())
        torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)
    assert len(mod._PROGRAM_CACHE) == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_gpu_high_halves_odd_tails_sentinel_no_overrun_and_scalar_aliases(
    dtype: torch.dtype,
) -> None:
    device = _require_sm12x()
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    seed_vals = [-1, -(1 << 63), 0x80000000, 0]
    seeds = torch.tensor(seed_vals, dtype=torch.int64, device=device)

    # Odd contiguous shapes (row 1+ start at non-16-byte-aligned addresses!).
    for width in (1, 2, 3, 5, 7, 9, 11, 13):
        out = torch.empty((4, width), dtype=dtype, device=device)
        fused_philox_box_muller_noise(
            seeds=seeds, out=out, stream_id=0xFFFFFFFF, fast_math=False, use_pdl=True
        )
        ref = fused_philox_box_muller_noise_reference(
            seeds=seeds, shape=(4, width), dtype=dtype, stream_id=0xFFFFFFFF
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out.float(), ref.float(), atol=atol, rtol=rtol)

    # Sentinel guard columns prove zero cross-row vector overrun.
    backing = torch.full((4, 17), 777.0, dtype=dtype, device=device)
    sliced = backing[:, :11]
    fused_philox_box_muller_noise(
        seeds=seeds, out=sliced, stream_id=0x80000000, fast_math=False, use_pdl=True
    )
    ref_sliced = fused_philox_box_muller_noise_reference(
        seeds=seeds, shape=(4, 11), dtype=dtype, stream_id=0x80000000
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(sliced.float(), ref_sliced.float(), atol=atol, rtol=rtol)
    assert bool((backing[:, 11:] == 777.0).all().item())

    # Scalar 0-stride broadcasted seeds and 1-element scalar-expanded out.
    bcast_seeds = torch.tensor(-9876543210, dtype=torch.int64, device=device).expand(4)
    bcast_out = torch.empty((4, 16), dtype=dtype, device=device)
    fused_philox_box_muller_noise(
        seeds=bcast_seeds, out=bcast_out, stream_id=7, fast_math=False, use_pdl=False
    )
    torch.cuda.synchronize(device)
    for b in range(1, 4):
        assert torch.equal(bcast_out[b], bcast_out[0])

    scalar_out = torch.empty((), dtype=dtype, device=device).expand(1, 1, 1, 1)
    fused_philox_box_muller_noise(
        seeds=seeds[:1], out=scalar_out, stream_id=3, fast_math=False, use_pdl=False
    )
    ref_scalar = fused_philox_box_muller_noise_reference(
        seeds=seeds[:1], shape=(1, 1, 1, 1), dtype=dtype, stream_id=3
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(
        scalar_out.float(), ref_scalar.float(), atol=atol, rtol=rtol
    )


def test_gpu_cuda_graph_capture_and_mutated_seed_replay() -> None:
    """Capture into CUDA Graph on a side stream and verify replay after in-place seed update."""
    device = _require_sm12x()
    clear_caches()
    shape = (2, 16, 64, 64)
    seeds = torch.tensor([111, 222], dtype=torch.int64, device=device)
    out = torch.empty(shape, dtype=torch.bfloat16, device=device)

    # Cold capture cache miss MUST fail closed.
    cold_stream = torch.cuda.Stream(device=device)
    cold_stream.wait_stream(torch.cuda.current_stream(device))
    cold_graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        with torch.cuda.graph(cold_graph, stream=cold_stream):
            fused_philox_box_muller_noise(
                seeds=seeds, out=out, stream_id=9, fast_math=False, use_pdl=True
            )
    cold_graph.reset()
    cold_stream.synchronize()

    # Pre-compile before capture, then capture and replay across mutated seeds.
    compile_fused_philox_box_muller_noise(
        out_dtype=torch.bfloat16, fast_math=False, use_pdl=True, device=device
    )
    replay_stream = torch.cuda.Stream(device=device)
    replay_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(replay_stream):
        fused_philox_box_muller_noise(
            seeds=seeds, out=out, stream_id=9, fast_math=False, use_pdl=True
        )
    replay_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        replay_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.graph(graph, stream=replay_stream):
            fused_philox_box_muller_noise(
                seeds=seeds, out=out, stream_id=9, fast_math=False, use_pdl=True
            )

        for next_seed_vals in ([111, 222], [-1, -(1 << 63)], [999999, 1234567890123]):
            # Mutate seeds and poison out on current_stream, then order side stream before replay.
            seeds.copy_(torch.tensor(next_seed_vals, dtype=torch.int64, device=device))
            out.fill_(float("nan"))
            replay_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(replay_stream):
                graph.replay()
            replay_stream.synchronize()

            ref = fused_philox_box_muller_noise_reference(
                seeds=seeds, shape=shape, dtype=torch.bfloat16, stream_id=9
            )
            torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    finally:
        graph.reset()
